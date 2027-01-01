#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fmt/format.h>
#include <iterator>
#include <xxhash.h>

namespace Libs::Graphics {
namespace {

namespace IR = ShaderRecompiler::IR;

// Tables below MinTableBytes leave after SmallTableIdleFrames, larger ones after LargeTableIdleFrames.
// FindMovable only takes over tables that idled a frame, so small ones have to outlive their first.
constexpr uint64_t MinTableBytes        = 64ull * 1024ull;
constexpr uint32_t SmallTableIdleFrames = 2;
constexpr uint32_t LargeTableIdleFrames = 32;
// While device memory exceeds its budget.
constexpr uint32_t PressedSmallTableIdleFrames = 1;
constexpr uint32_t PressedTableIdleFrames      = 8;
constexpr uint32_t ElementMask          = (1u << IR::ImageHeapKindShift) - 1u;
// So many images at most wait for a draw that reads them to go back to the read layout. More go at once.
constexpr size_t   MaxWaiting           = 64;

template <typename Pred, typename Fn>
void ForEachRun(size_t begin, size_t end, Pred&& pred, Fn&& fn) {
	while (begin < end) {
		if (!pred(begin)) {
			++begin;
			continue;
		}
		auto run = begin + 1u;
		while (run < end && pred(run)) ++run;
		fn(begin, run);
		begin = run;
	}
}

// Grows [begin, end) to cover [first, last).
void Widen(size_t& begin, size_t& end, size_t first, size_t last) {
	const bool empty = begin == end;
	begin            = empty ? first : std::min(begin, first);
	end              = empty ? last : std::max(end, last);
}

// Probes at first + k * step whose first dword lies within a table of size bytes.
uint64_t Probes(uint64_t size, uint64_t first, uint64_t step) {
	return size >= first + 4u ? (size - first - 4u) / step + 1u : 0u;
}

uint64_t Hash(const IR::DescriptorValue& value) {
	return XXH3_64bits(value.dwords.data(), sizeof(value.dwords));
}

// Where the texture of a descriptor with these first two words begins.
uint64_t TextureAddress(uint32_t low, uint32_t high) {
	return (uint64_t {high & 0xffu} << 32u | low) << 8u;
}

uint64_t TextureAddress(std::span<const uint32_t> words, size_t offset) {
	return TextureAddress(words[offset], offset + 1u < words.size() ? words[offset + 1u] : 0u);
}

// Which part of the statistics a table of this size counts for.
size_t SizeClass(uint64_t size) {
	return size < MinTableBytes ? 0u : 1u;
}

// Tables grow a little on most frames, so their slot words get room to double.
std::unique_ptr<Buffer> SlotBuffer(RenderContext& context, uint64_t size) {
	return std::make_unique<Buffer>(
	    context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0,
	    vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eStorageBuffer |
	        vk::BufferUsageFlagBits::eShaderDeviceAddress,
	    std::bit_ceil(size + 4u));
}

// Guest bytes of a table that its tracker pages [begin, end) cover.
std::pair<uint64_t, uint64_t> PageRange(uint64_t base, uint64_t size, size_t begin, size_t end) {
	const auto origin = Common::AlignDown(base, TRACKER_PAGE_SIZE);
	return {std::max(base, origin + begin * TRACKER_PAGE_SIZE),
	        std::min(base + size, origin + end * TRACKER_PAGE_SIZE)};
}

} // namespace

size_t ImageHeap::KeyHash::operator()(const Key& key) const noexcept {
	const auto binding = (static_cast<uint32_t>(key.dimension) << 2u) | (uint32_t(key.r128) << 1u) | uint32_t(key.depth_view);
	return XXH3_64bits_withSeed(key.value.dwords.data(), sizeof(key.value.dwords), binding);
}

ImageHeap::ImageHeap(RenderContext& context, PageManager& page_manager)
    : m_context(context), m_page_manager(page_manager) {
	auto& graphics = context.GetGraphics();
	vk::PhysicalDeviceVulkan12Properties limits {};
	vk::PhysicalDeviceProperties2        properties {};
	properties.pNext = &limits;
	graphics.physical_device.getProperties2(&properties);
	EXIT_NOT_IMPLEMENTED(std::min({limits.maxDescriptorSetUpdateAfterBindSampledImages,
	                               limits.maxPerStageDescriptorUpdateAfterBindSampledImages,
	                               limits.maxPerStageUpdateAfterBindResources}) <
	                     IR::ImageHeapCapacity);

	const vk::DescriptorBindingFlags binding_flags =
	    vk::DescriptorBindingFlagBits::ePartiallyBound |
	    vk::DescriptorBindingFlagBits::eUpdateAfterBind |
	    vk::DescriptorBindingFlagBits::eUpdateUnusedWhilePending;
	vk::DescriptorSetLayoutBindingFlagsCreateInfo flags_info {};
	flags_info.bindingCount  = 1;
	flags_info.pBindingFlags = &binding_flags;
	const vk::DescriptorSetLayoutBinding binding {0, vk::DescriptorType::eSampledImage,
	                                              IR::ImageHeapCapacity,
	                                              vk::ShaderStageFlagBits::eAll, nullptr};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.pNext        = &flags_info;
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool;
	layout_info.bindingCount = 1;
	layout_info.pBindings    = &binding;
	EXIT_IF(graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_layout) !=
	        vk::Result::eSuccess);
	const vk::DescriptorPoolSize pool_size {vk::DescriptorType::eSampledImage,
	                                        IR::ImageHeapCapacity};
	vk::DescriptorPoolCreateInfo pool_info {};
	pool_info.flags         = vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind;
	pool_info.maxSets       = 1;
	pool_info.poolSizeCount = 1;
	pool_info.pPoolSizes    = &pool_size;
	EXIT_IF(graphics.device.createDescriptorPool(&pool_info, nullptr, &m_pool) !=
	        vk::Result::eSuccess);
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = m_pool;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &m_layout;
	EXIT_IF(graphics.device.allocateDescriptorSets(&allocate, &m_set) != vk::Result::eSuccess);
	graphics.image_heap_layout = m_layout;
	// Slot word 0 selects element 0, which stays a null image.
	m_elements.emplace_back();
	m_writes.push_back({0u, {nullptr, nullptr, vk::ImageLayout::eShaderReadOnlyOptimal}});
	WriteDescriptors();
	if (const char* value = std::getenv("KYTY_HEAP_SERVES_NULL"); value == nullptr || value[0] != '0') {
		m_null_slot = std::make_unique<Buffer>(graphics, context.GetCommandScheduler(), MemoryUsage::Stream, 0,
		                                       vk::BufferUsageFlagBits::eStorageBuffer |
		                                           vk::BufferUsageFlagBits::eShaderDeviceAddress,
		                                       sizeof(uint32_t) * 4u);
		std::ranges::fill(m_null_slot->Mapped(), uint8_t {0});
		m_null_slot->Flush(0, m_null_slot->Size());
		IR::g_null_heap_slot = m_null_slot->BufferDeviceAddress();
	}
}

ImageHeap::~ImageHeap() {
	IR::g_null_heap_slot = 0;
	for (const auto& memory: m_memories) Unwatch(*memory);
	auto& graphics             = m_context.GetGraphics();
	graphics.image_heap_layout = nullptr;
	graphics.device.destroyDescriptorPool(m_pool, nullptr);
	graphics.device.destroyDescriptorSetLayout(m_layout, nullptr);
}

void ImageHeap::DumpDiagStats(FILE* out) {
	size_t views = 0;
	for (const auto& m: m_memories) {
		views += m->views.size();
	}
	size_t live = 0, stale = 0, buried = 0;
	for (const auto& e: m_elements) {
		if (e.refs == 0) continue;
		if (e.state == State::Live) ++live;
		else if (e.state == State::Stale) ++stale;
		else ++buried;
	}
	std::fprintf(out, "  IMAGE_HEAP: tables=%zu views=%zu elements=%zu (live=%zu stale=%zu buried=%zu retired=%zu)\n",
	             m_memories.size(), views, m_elements.size(), live, stale, buried, m_retired.size());
	for (const size_t size_class: {0u, 1u}) {
		std::fprintf(out, "    tables %s %llu KiB: copied anew %llu, moved from an older one %llu, "
		                  "descriptors looked up %llu\n",
		             size_class == 0u ? "<" : ">=", static_cast<unsigned long long>(MinTableBytes / 1024u),
		             static_cast<unsigned long long>(std::exchange(m_made[size_class], 0)),
		             static_cast<unsigned long long>(std::exchange(m_moved[size_class], 0)),
		             static_cast<unsigned long long>(std::exchange(m_probed[size_class], 0)));
	}
	std::fprintf(out, "    wrong slots %llu | elements with color metadata %zu, held back by another image %zu, not in "
	                  "their read layout %zu\n",
	             static_cast<unsigned long long>(m_wrong), m_dcc.size(), m_held.size(), m_away.size());
	// Without KYTY_HEAP_REVIVE=1 the third number, and those after "all mapped now" and "all levels that MinLod allows",
	// tell of textures that are missing for no reason.
	size_t dead = 0, mapped = 0, used = 0;
	for (const auto& m: m_memories) {
		for (const auto& entry: m->dead) {
			++dead;
			if (!m_context.IsMapped(TextureAddress(m->words, entry.first), 1)) continue;
			++mapped;
			used += m->idle == 0u ? 1u : 0u;
		}
	}
	const auto missing = CountMissing();
	const auto mb      = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };
	std::fprintf(out, "    DEAD_TEXTURES: table words null since an unmap %zu, of them mapped again %zu, of those in tables of "
	                  "the last frame %zu | looked up again since the start %llu\n"
	                  "    PARTLY_MAPPED textures in tables, null as they were not all mapped when first looked up: %zu%s | MB of "
	                  "all levels and of those that MinLod allows: named by a table of the last frame %llu (%.1f, %.1f), of them "
	                  "all mapped now %llu (%.1f, %.1f), all levels that MinLod allows %llu (%.1f, %.1f), the rest %llu (%.1f, "
	                  "%.1f)\n",
	             dead, mapped, used, static_cast<unsigned long long>(m_revived), m_unmapped.size(),
	             g_heap_marks ? ", some of them magenta" : "", static_cast<unsigned long long>(missing[0].count),
	             mb(missing[0].bytes), mb(missing[0].needed), static_cast<unsigned long long>(missing[1].count),
	             mb(missing[1].bytes), mb(missing[1].needed), static_cast<unsigned long long>(missing[2].count),
	             mb(missing[2].bytes), mb(missing[2].needed), static_cast<unsigned long long>(missing[3].count),
	             mb(missing[3].bytes), mb(missing[3].needed));
}

std::array<ImageHeap::Missing, 4> ImageHeap::CountMissing() const {
	std::array<Missing, 4> groups;
	for (const auto& entry: m_unmapped) {
		const auto& element = m_elements[entry.index];
		bool        used    = false;
		for (auto place = element.first; !used && place.view != nullptr; place = place.view->links[place.probe].next) {
			used = place.view->memory.idle == 0u;
		}
		if (!used) continue;
		const auto& words   = element.key.value.dwords;
		const auto  address = TextureAddress(words[0], words[1]);
		const auto  group   = m_context.IsMapped(address, entry.bytes) ? 1u : m_context.IsMapped(address, entry.needed) ? 2u : 3u;
		for (const auto to: {0u, group}) {
			groups[to].count++;
			groups[to].bytes += entry.bytes;
			groups[to].needed += entry.needed;
		}
	}
	return groups;
}

vk::ImageView ImageHeap::MarkFor(const Element& element) {
	using Dimension     = ShaderRecompiler::Decoder::ImageDimension;
	const auto resource = IR::ImageHeapResource({.dimension = element.key.dimension}, element.kind);
	const bool array    = element.key.dimension == Dimension::Dim2DArray;
	if (resource.numeric_class != Prospero::TextureNumericClass::Float || element.key.depth_view ||
	    (!array && element.key.dimension != Dimension::Dim2D)) {
		return nullptr;
	}
	if (m_mark == nullptr) {
		ImageInfo info {};
		info.pixel_format    = vk::Format::eR8G8B8A8Unorm;
		info.guest_format    = Prospero::BufferFormat::k8_8_8_8UNorm;
		info.bytes_per_block = 4;
		m_mark = std::make_unique<Image>(m_context.GetGraphics(), m_context.GetCommandScheduler(), info);
		auto& command = m_context.GetCommandScheduler().Current();
		command.EndRendering();
		const auto native = command.Handle();
		m_mark->Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {}, native);
		vk::ClearColorValue             magenta {};
		magenta.float32[0] = magenta.float32[2] = magenta.float32[3] = 1.0f;
		const vk::ImageSubresourceRange all {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
		native.clearColorImage(m_mark->backing.image, vk::ImageLayout::eTransferDstOptimal, &magenta, 1, &all);
		m_mark->Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead, {}, native);
	}
	return m_mark->FindView({.format = vk::Format::eR8G8B8A8Unorm,
	                         .type   = array ? vk::ImageViewType::e2DArray : vk::ImageViewType::e2D});
}

uint64_t ImageHeap::Stores() const noexcept {
	return m_stores.load(std::memory_order_acquire) + m_context.MapChanges();
}

bool ImageHeap::Revive(Memory& memory, bool only_asks) {
	// Before the map is asked, so that a change meanwhile counts as a new one.
	const auto now = m_context.MapChanges();
	if (!g_heap_revive || memory.map_changes == now) [[likely]] return false;
	const auto mapped = [&](const std::pair<const uint32_t, uint64_t>& word) {
		return m_context.IsMapped(TextureAddress(memory.words, word.first), 1);
	};
	if (only_asks) {
		if (std::ranges::any_of(memory.dead, mapped)) return true;
	} else {
		std::erase_if(memory.dead, [&](const auto& word) {
			if (!mapped(word)) return false;
			// Without those whose descriptor changed, which are looked up anyway.
			m_revived += Hash(ReadDescriptor(*memory.views.front(), word.first)) == word.second ? 1u : 0u;
			m_work++;
			NoteChanged(memory, word.first * size_t {4}, std::min<size_t>(word.first * size_t {4} + 32u, memory.size));
			return true;
		});
	}
	memory.map_changes = now;
	return false;
}

std::pair<uint64_t, uint64_t> ImageHeap::Lattice(const IR::ImageHeapRequest& request) {
	const auto probes = Probes(request.size & ~uint64_t {3}, request.first, request.step);
	const auto limit  = request.count < probes ? request.count : UINT64_MAX;
	// Slots are indexed by table dword, so unbounded requests share the view of their lattice.
	return {limit == UINT64_MAX ? request.first % request.step : request.first, limit};
}

bool ImageHeap::Ask(const IR::ImageHeapRequest& request, IR::ImageHeapView& result, DrawCount::Loud& loud) {
	using Loud = DrawCount::Loud;
	const auto note = [&](Loud cause) {
		if (loud == Loud::No) loud = cause;
	};
	if (request.count == 0u || request.step == 0u) return false;
	const auto size  = request.size & ~uint64_t {3};
	const auto found = std::ranges::find_if(
	    m_memories, [&](const auto& candidate) { return candidate->base == request.base; });
	// As in Acquire: the first stage of a draw gives the size.
	if (found == m_memories.end() || ((*found)->size != size && (*found)->draw != m_draw)) {
		note(Loud::Slots);
		return false;
	}
	auto& memory = **found;
	memory.draw  = m_draw; // The collector goes by it.
	if (m_context.GetBufferCache().HasGpuDirtyBytes(memory.base, memory.size)) note(Loud::CardTable);
	if (Revive(memory, true)) note(Loud::Slots);
	if (const auto stores = m_stores.load(std::memory_order_acquire); memory.clean_at != stores) {
		std::scoped_lock lock {m_mutex};
		if (std::ranges::any_of(memory.dirty_pages, [](uint8_t dirty) { return dirty != 0u; })) {
			note(Loud::Slots);
		} else {
			memory.clean_at = stores;
		}
	}
	const auto lattice = Lattice(request);
	const auto root    = IR::ImageHeapResource(*request.root, 0u);
	const auto view    = std::ranges::find_if(memory.views, [&](const auto& candidate) {
		return candidate->step == request.step && candidate->first == lattice.first &&
		       candidate->limit == lattice.second && candidate->root == root;
	});
	if (view == memory.views.end()) {
		note(Loud::Slots);
		return false;
	}
	const auto& selected = **view;
	if (selected.moved || !selected.changed.empty() || selected.dirty_begin != selected.dirty_end) note(Loud::Slots);
	if (NamesAway(selected)) note(Loud::Away);
	result = {.slots      = selected.buffer->BufferDeviceAddress(),
	          .slot_count = static_cast<uint32_t>(selected.slots.size() - 1u),
	          .kinds      = selected.kinds};
	return true;
}

bool ImageHeap::Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& result) {
	KYTY_PROFILER_FUNCTION();
	const auto size = request.size & ~uint64_t {3};
	if (request.count == 0u || request.step == 0u ||
	    ((request.base | request.first | request.step) & 3u) != 0u) {
		return false;
	}
	auto memory = std::ranges::find_if(
	    m_memories, [&](const auto& candidate) { return candidate->base == request.base; });
	// A table follows its descriptor's size, as the first program of a draw acquires it.
	if (memory == m_memories.end() || ((*memory)->size != size && (*memory)->draw != m_draw)) {
		if (!m_context.IsMapped(request.base, size)) return false;
		if (memory == m_memories.end()) {
			// The guest republishes tables at new bases.
			memory = std::ranges::find(m_memories, FindMovable(size), &std::unique_ptr<Memory>::get);
			m_moved[SizeClass(size)] += memory != m_memories.end() ? 1u : 0u;
		}
		if (memory == m_memories.end()) {
			m_made[SizeClass(size)]++;
			std::scoped_lock lock {m_mutex};
			memory = m_memories.insert(m_memories.end(), std::make_unique<Memory>());
		}
		m_work++;
		Resize(**memory, request.base, size);
	}
	// A draw refreshes a table and a view takes its changes once, so all programs of the draw see
	// one snapshot and one set of kinds.
	if ((*memory)->draw != m_draw) {
		if (!Refresh(**memory)) return false;
		Revive(**memory, false);
		(*memory)->draw = m_draw;
	}
	const auto root   = IR::ImageHeapResource(*request.root, 0u);
	auto&      views  = (*memory)->views;
	const auto bytes  = (*memory)->size;
	const auto lattice = Lattice(request);
	const auto first   = lattice.first, limit = lattice.second;
	auto       view    = std::ranges::find_if(views, [&](const auto& candidate) {
		return candidate->step == request.step && candidate->first == first &&
		       candidate->limit == limit && candidate->root == root;
	});
	if (view != views.end()) {
		const bool check = g_heap_moves == 2 && ((*view)->moved || !(*view)->changed.empty());
		m_work += ((*view)->moved ? 1u : 0u) + (*view)->changed.size();
		// Nothing after the first acquire in a draw, since the table refreshes once per draw.
		for (const auto& [begin, end]: (*view)->changed) UpdateProbes(**view, begin, end);
		(*view)->changed.clear();
		if (std::exchange((*view)->moved, false) && !RenewKinds(**view)) [[unlikely]] {
			DropView(**view);
			views.erase(view);
			view = views.end();
		} else if (check) [[unlikely]] {
			CheckSlots(**view);
		}
	}
	if (view == views.end()) {
		m_work++;
		const auto count   = std::min(limit, Probes(bytes, first, request.step));
		auto       created = std::make_unique<View>(View {.memory  = **memory,
		                                                  .step    = request.step,
		                                                  .first   = first,
		                                                  .count   = count,
		                                                  .limit   = limit,
		                                                  .root    = root});
		created->slots.resize(bytes / 4u + 1u);
		created->links.resize(count);
		created->buffer = SlotBuffer(m_context, bytes);
		UpdateProbes(*created, 0u, bytes);
		// The first upload also clears the slots no probe selects.
		created->dirty_begin = 0;
		created->dirty_end   = created->slots.size();
		view = views.insert(views.end(), std::move(created));
	}
	if (std::ranges::find(m_active, view->get()) == m_active.end()) m_active.push_back(view->get());
	const auto& selected = **view;
	result = {.slots      = selected.buffer->BufferDeviceAddress(),
	          .slot_count = static_cast<uint32_t>(selected.slots.size() - 1u),
	          .kinds      = selected.kinds};
	return true;
}

void ImageHeap::CollectNew(const IR::ImageHeapRequest&                                   request,
                           std::vector<std::pair<IR::ImageResource, IR::DescriptorValue>>& found) {
	const auto size = request.size & ~uint64_t {3};
	if (request.count == 0u || request.step == 0u || request.root->depth_compare ||
	    ((request.base | request.first | request.step) & 3u) != 0u) {
		return;
	}
	const auto    known  = std::ranges::find_if(m_memories, [&](const auto& memory) { return memory->base == request.base; });
	const Memory* memory = known != m_memories.end() ? known->get() : FindMovable(size);
	if (memory == nullptr) {
		return; // All of it is new, which is for the draw.
	}
	if (memory->base == request.base && memory->size == size) {
		const std::scoped_lock lock {m_mutex};
		if (std::ranges::none_of(memory->dirty_pages, [](uint8_t dirty) { return dirty != 0u; })) return;
	}
	m_scratch.resize(size / 4u);
	if (!LibKernel::Memory::TryReadBacking(request.base, m_scratch.data(), size)) {
		return;
	}
	const auto   root         = IR::ImageHeapResource(*request.root, 0u);
	const size_t words        = root.r128 ? 4u : 8u;
	const auto [first, limit] = Lattice(request);
	const auto   count        = std::min(limit, Probes(size, first, request.step));
	for (uint64_t probe = 0; probe < count; ++probe) {
		const auto offset = (first + probe * request.step) / 4u;
		if (offset + words > m_scratch.size()) break;
		const auto* now = m_scratch.data() + offset;
		if (offset + words <= memory->words.size() && std::memcmp(now, &memory->words[offset], words * 4u) == 0) [[likely]] {
			continue;
		}
		IR::DescriptorValue value {.dword_count = 8u};
		std::copy_n(now, words, value.dwords.begin());
		if (const auto kind = IR::ImageHeapKind(root, value); kind != 0u) {
			found.emplace_back(IR::ImageHeapResource({.dimension = root.dimension, .r128 = root.r128}, kind), value);
		}
	}
}

bool ImageHeap::Refresh(Memory& memory) {
	// GPU writes leave no fault; reading the table downloads them.
	const bool gpu_dirty = m_context.GetBufferCache().HasGpuDirtyBytes(memory.base, memory.size);
	const auto pages     = memory.dirty_pages.size();
	m_runs.clear();
	{
		std::scoped_lock lock {m_mutex};
		// Watch before reading, so a write during the read faults the page again.
		ForEachRun(
		    0, pages, [&](size_t page) { return memory.dirty_pages[page] != 0u; },
		    [&](size_t begin, size_t end) {
			    std::fill(memory.dirty_pages.begin() + begin, memory.dirty_pages.begin() + end,
			              uint8_t {0});
			    Watch<true>(memory, begin, end);
			    m_runs.emplace_back(begin, end);
		    });
	}
	if (gpu_dirty) {
		const auto origin = Common::AlignDown(memory.base, TRACKER_PAGE_SIZE);
		m_context.GetBufferCache().ForEachGpuDirtyRange(
		    memory.base, memory.size, [&](uint64_t first, uint64_t last) {
			    const auto begin = static_cast<size_t>((first - origin) / TRACKER_PAGE_SIZE);
			    const auto end   = static_cast<size_t>(
			        (last - origin + TRACKER_PAGE_SIZE - 1u) / TRACKER_PAGE_SIZE);
			    m_runs.emplace_back(begin, std::min(end, pages));
		    });
		if (m_runs.size() > 1u) {
			std::ranges::sort(m_runs);
			size_t out = 0;
			for (size_t i = 1u; i < m_runs.size(); ++i) {
				if (m_runs[i].first <= m_runs[out].second) {
					m_runs[out].second = std::max(m_runs[out].second, m_runs[i].second);
				} else {
					m_runs[++out] = m_runs[i];
				}
			}
			m_runs.resize(out + 1u);
		}
	}
	m_work += m_runs.size();
	for (size_t run = 0; run < m_runs.size(); ++run) {
		const auto [address, end] = PageRange(memory.base, memory.size, m_runs[run].first,
		                                      m_runs[run].second);
		m_scratch.resize((end - address) / 4u);
		{
			PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::ReadbackImageHeap);
			if (!LibKernel::Memory::TryReadBufferBacking(address, m_scratch.data(), end - address)) {
				std::scoped_lock lock {m_mutex};
				for (; run < m_runs.size(); ++run) {
					MarkDirty(memory, m_runs[run].first, m_runs[run].second);
				}
				return false;
			}
		}
		const auto words = std::span(memory.words).subspan((address - memory.base) / 4u,
		                                                   m_scratch.size());
		const auto offset = address - memory.base;
		// The game rewrites large tables to change a few descriptors anywhere in them. Only their
		// blocks are looked up again: each lookup misses the cache several times.
		constexpr size_t Block = 32; // Words.
		for (size_t begin = 0; begin < words.size(); begin += Block) {
			const auto end   = std::min(begin + Block, words.size());
			const auto bytes = (end - begin) * 4u;
			if (std::memcmp(&words[begin], &m_scratch[begin], bytes) == 0) [[likely]] continue;
			NoteChanged(memory, offset + begin * 4u, offset + end * 4u);
			std::memcpy(&words[begin], &m_scratch[begin], bytes);
		}
	}
	return true;
}

void ImageHeap::NoteChanged(Memory& memory, size_t begin, size_t end) {
	constexpr size_t MaxRuns = 1024; // Of a view that nobody acquires.
	for (auto& view: memory.views) {
		auto& changed = view->changed;
		if (!changed.empty() && (changed.back().second == begin || changed.size() == MaxRuns)) {
			changed.back() = {std::min(changed.back().first, begin), std::max(changed.back().second, end)};
		} else {
			changed.emplace_back(begin, end);
		}
	}
}

ImageHeap::Memory* ImageHeap::FindMovable(uint64_t size) const {
	Memory* best = nullptr;
	for (const auto& memory: m_memories) {
		// One that idled a frame, unless it buried words, which a new table resolves.
		if (memory->idle == 0u || memory->draw > m_suspend_draw || !memory->dead.empty()) continue;
		if (memory->size == size) return memory.get();
		// Tables grow a little on most frames. The latest one is the most like the new one.
		const auto larger = std::max(memory->size, size);
		if (g_heap_moves != 0 && size >= MinTableBytes && larger - std::min(memory->size, size) <= larger / 8u &&
		    (best == nullptr || memory->draw > best->draw)) {
			best = memory.get();
		}
	}
	return best;
}

bool ImageHeap::RenewKinds(View& view) const {
	// Shaders are built for the kinds in the order a new view finds them, and for the first
	// descriptor of each.
	size_t found = 0;
	for (uint64_t probe = 0; probe < view.count; ++probe) {
		const auto entry = view.slots[(view.first + probe * view.step) / 4u];
		const auto arm   = entry >> IR::ImageHeapKindShift;
		if ((entry & ElementMask) == 0u || arm < found) [[likely]] continue;
		if (arm != found) return false;
		view.kinds[found++] = m_elements[entry & ElementMask].key.value;
	}
	return found == view.kinds.size();
}

void ImageHeap::CheckSlots(const View& view) {
	uint64_t wrong = 0;
	for (uint64_t probe = 0; probe < view.count; ++probe) {
		const auto offset = static_cast<uint32_t>((view.first + probe * view.step) / 4u);
		const auto entry  = view.slots[offset];
		const auto index  = entry & ElementMask;
		Key        key;
		auto       kind = ReadProbe(view, probe, key);
		// As in UpdateProbe: another view may have buried a descriptor this one no longer has.
		if (const auto dead = view.memory.dead.find(offset);
		    dead != view.memory.dead.end() && dead->second == Hash(ReadDescriptor(view, offset))) {
			kind = 0u;
		}
		wrong += (index != 0u) != (kind != 0u) ||
		                 (index != 0u && (m_elements[index].key != key ||
		                                  view.kind_keys[entry >> IR::ImageHeapKindShift] != kind))
		             ? 1u
		             : 0u;
	}
	if (wrong != 0u && std::exchange(m_wrong, m_wrong + wrong) == 0u) {
		Log::WriteToConsoleAndLog(fmt::format("KYTY_HEAP_MOVES: {} slots of the table at 0x{:x} are wrong\n",
		                                      wrong, view.memory.base));
	}
}

void ImageHeap::DropView(View& view) {
	auto& scheduler = m_context.GetCommandScheduler();
	std::erase(m_active, &view);
	for (uint64_t probe = 0; probe < view.count; ++probe) {
		Assign(view, probe, 0u);
	}
	if (scheduler.Active()) {
		scheduler.DeferOperation([buffer = std::move(view.buffer)] {});
	}
}

void ImageHeap::MarkDirty(Memory& memory, size_t begin, size_t end) {
	ForEachRun(
	    begin, end, [&](size_t page) { return memory.dirty_pages[page] == 0u; },
	    [&](size_t first, size_t last) {
		    std::fill(memory.dirty_pages.begin() + first, memory.dirty_pages.begin() + last,
		              uint8_t {1});
		    m_stores.fetch_add(1, std::memory_order_release);
		    Watch<false>(memory, first, last);
	    });
}

template <bool track>
void ImageHeap::Watch(const Memory& memory, size_t begin, size_t end) {
	if constexpr (track) {
		m_watch_epoch.fetch_add(1, std::memory_order_release);
	}
	const auto [address, limit] = PageRange(memory.base, memory.size, begin, end);
	m_page_manager.UpdatePageWatchers<track>(address, limit - address);
	if constexpr (track) {
		m_watched_pages.Add(address, limit - address); // Before the table is read.
	} else {
		m_watched_pages.Remove(address, limit - address);
	}
}

void ImageHeap::Unwatch(const Memory& memory) {
	ForEachRun(
	    0, memory.dirty_pages.size(), [&](size_t page) { return memory.dirty_pages[page] == 0u; },
	    [&](size_t begin, size_t end) { Watch<false>(memory, begin, end); });
}

bool ImageHeap::HasCleanWatchedTable(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_mutex};
	for (const auto& memory: m_memories) {
		const auto origin = Common::AlignDown(memory->base, TRACKER_PAGE_SIZE);
		const auto begin  = std::max(address, origin);
		const auto end    = std::min(address + size,
		                             origin + memory->dirty_pages.size() * TRACKER_PAGE_SIZE);
		if (begin >= end) continue;
		const auto first_page = (begin - origin) / TRACKER_PAGE_SIZE;
		const auto last_page  = (end - 1u - origin) / TRACKER_PAGE_SIZE + 1u;
		for (size_t page = first_page; page < last_page; ++page) {
			if (memory->dirty_pages[page] == 0u) {
				return true;
			}
		}
	}
	return false;
}

void ImageHeap::InvalidateMemory(uint64_t address, uint64_t size) {
	if (!m_watched_pages.Any(address, size)) {
		g_game_lock_waits.tables_unlocked.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	std::scoped_lock lock {m_mutex};
	for (auto& memory: m_memories) {
		// Watches cover whole pages, so a write next to the table must unwatch its page too.
		const auto origin = Common::AlignDown(memory->base, TRACKER_PAGE_SIZE);
		const auto begin  = std::max(address, origin);
		const auto end    = std::min(address + size,
		                             origin + memory->dirty_pages.size() * TRACKER_PAGE_SIZE);
		if (begin >= end) continue;
		MarkDirty(*memory, (begin - origin) / TRACKER_PAGE_SIZE,
		          (end - 1u - origin) / TRACKER_PAGE_SIZE + 1u);
	}
}

void ImageHeap::UpdateProbes(View& view, uint64_t begin, uint64_t end) {
	// A probe reads its descriptor from first + probe * step.
	const uint64_t bytes = view.root.r128 ? 16u : 32u;
	auto probe = begin < view.first + bytes ? 0u : (begin - view.first - bytes) / view.step + 1u;
	auto& probed = m_probed[SizeClass(view.memory.size)];
	for (; probe < view.count && view.first + probe * view.step < end; ++probe, ++probed) {
		UpdateProbe(view, probe);
	}
}

IR::DescriptorValue ImageHeap::ReadDescriptor(const View& view, uint32_t offset) {
	const auto&         words = view.memory.words;
	IR::DescriptorValue value {.dword_count = 8u};
	std::copy_n(words.begin() + offset, std::min<size_t>(view.root.r128 ? 4u : 8u, words.size() - offset),
	            value.dwords.begin());
	return value;
}

uint32_t ImageHeap::ReadProbe(const View& view, uint64_t probe, Key& key) {
	key = {.value     = ReadDescriptor(view, static_cast<uint32_t>((view.first + probe * view.step) / 4u)),
	       .dimension = view.root.dimension,
	       .r128      = view.root.r128};
	const auto kind = IR::ImageHeapKind(view.root, key.value);
	if (kind != 0u) {
		const auto format = DecodeNativeDescriptor<ShaderTextureResource>(key.value).Format();
		key.depth_view    = SampledDepthCompareFormat(format, view.root.depth_compare).has_value();
	}
	return kind;
}

void ImageHeap::UpdateProbe(View& view, uint64_t probe) {
	Key key;
	// A buried word stays null in every view until its descriptor changes or Revive forgets it.
	if (auto& dead = view.memory.dead; !dead.empty()) [[unlikely]] {
		const auto offset = static_cast<uint32_t>((view.first + probe * view.step) / 4u);
		if (const auto found = dead.find(offset); found != dead.end()) {
			if (found->second == Hash(ReadDescriptor(view, offset))) {
				Assign(view, probe, 0u);
				return;
			}
			dead.erase(found);
		}
	}
	const auto kind = ReadProbe(view, probe, key);
	if (kind == 0u) {
		Assign(view, probe, 0u);
		return;
	}
	Assign(view, probe, Intern(view, kind, key));
}

// Every slot is written here, which keeps the lists of the elements' places complete.
void ImageHeap::Assign(View& view, uint64_t probe, uint32_t entry) {
	const auto slot     = static_cast<size_t>((view.first + probe * view.step) / 4u);
	const auto previous = std::exchange(view.slots[slot], entry);
	if (previous != entry) {
		Widen(view.dirty_begin, view.dirty_end, slot, slot + 1u);
		auto& link = view.links[probe];
		if (const auto index = previous & ElementMask; index != 0u) {
			const auto& before = link.previous;
			(before.view != nullptr ? before.view->links[before.probe].next
			                        : m_elements[index].first) = link.next;
			if (link.next.view != nullptr) {
				link.next.view->links[link.next.probe].previous = link.previous;
			}
		}
		link = {};
		if (const auto index = entry & ElementMask; index != 0u) {
			link.next = std::exchange(m_elements[index].first, Place {&view, probe});
			if (link.next.view != nullptr) {
				link.next.view->links[link.next.probe].previous = {&view, probe};
			}
		}
	}
	Release(previous);
}

uint32_t ImageHeap::Intern(View& view, uint32_t kind, const Key& key) {
	const auto arm = static_cast<uint32_t>(std::ranges::find(view.kind_keys, kind) -
	                                       view.kind_keys.begin());
	if (arm == view.kind_keys.size()) {
		view.kind_keys.push_back(kind);
		view.kinds.push_back(key.value);
	}
	auto [found, inserted] = m_index.try_emplace(key, 0u);
	if (inserted) {
		found->second = Allocate();
		auto& element = m_elements[found->second];
		element.key   = key;
		element.kind  = kind;
		m_pending.push_back(found->second);
	}
	++m_elements[found->second].refs;
	return arm << IR::ImageHeapKindShift | found->second;
}

void ImageHeap::Release(uint32_t entry) {
	const auto index = entry & ElementMask;
	if (index == 0u || --m_elements[index].refs != 0u) return;
	auto& element = m_elements[index];
	Mark(index, State::Stale);
	if (element.image) {
		const auto [first, last] = m_by_serial.equal_range(element.serial);
		m_by_serial.erase(
		    std::find_if(first, last, [&](const auto& entry) { return entry.second == index; }));
	}
	auto& textures = m_context.GetTextureCache();
	if (auto* image = textures.m_slot_images.try_get(element.image);
	    image != nullptr && image->serial == element.serial) {
		if (image->heap_refs.fetch_sub(1u, std::memory_order_relaxed) == 1u) {
			textures.UnparkImage(element.image, *image);
		}
		image->tick_accessed_last = textures.m_gc_tick;
	}
	m_released.push_back(index);
}

// A released element leaves once the tick of the upload that unselects it ends, so no list may
// keep its index.
void ImageHeap::Retire() {
	if (m_released.empty()) return;
	const auto released = [&](uint32_t index) { return m_elements[index].refs == 0u; };
	std::erase_if(m_held, released);
	std::erase_if(m_unmapped, [&](const Unmapped& entry) { return released(entry.index); });
	std::erase_if(m_dcc, released);
	std::erase_if(m_pending, released); // Left by a draw that ended after its discovery.
	const auto tick = m_context.GetCommandScheduler().CurrentTick();
	for (const auto index: m_released) m_retired.emplace_back(tick, index);
	m_released.clear();
}

// Unlists the element, so its descriptor interns a new one.
void ImageHeap::Mark(uint32_t index, State state) {
	auto& element = m_elements[index];
	element.state = state;
	if (element.refs != 0u) m_marked.push_back(index);
	if (const auto found = m_index.find(element.key);
	    found != m_index.end() && found->second == index) {
		m_index.erase(found);
	}
}

// Calls fn with each selected element of an image in m_changes, sorted by serial.
template <typename Fn>
void ImageHeap::ForEachChanged(Fn&& fn) {
	for (const auto& change: m_changes) [[unlikely]] {
		const auto [first, last] = m_by_serial.equal_range(change.serial);
		for (auto entry = first; entry != last; ++entry) fn(entry->second);
	}
}

void ImageHeap::NoteMoved(uint64_t serial) {
	const auto [first, last] = m_by_serial.equal_range(serial);
	for (auto entry = first; entry != last; ++entry) Mark(entry->second, State::Stale);
}

// Moves the slots of every view off marked elements; pending draws keep reading those.
void ImageHeap::Repoint() {
	for (const auto index: m_marked) [[unlikely]] {
		const auto element = m_elements[index]; // Intern may grow m_elements.
		if (element.state == State::Live) continue; // Listed twice, freed and used again.
		while (m_elements[index].first.view != nullptr) {
			const auto [view, probe] = m_elements[index].first;
			if (element.state == State::Buried) {
				view->memory.dead[static_cast<uint32_t>((view->first + probe * view->step) / 4u)] =
				    Hash(element.key.value);
				Assign(*view, probe, 0u);
			} else {
				Assign(*view, probe, Intern(*view, element.kind, element.key));
			}
		}
	}
	m_marked.clear();
}

void ImageHeap::TakeChanges() {
	m_changes.clear();
	if (!Image::heap_has_changes.load(std::memory_order_acquire)) return;
	{
		std::scoped_lock lock {Image::heap_mutex};
		std::swap(m_changes, Image::heap_changes);
		Image::heap_has_changes.store(false, std::memory_order_release);
	}
	std::ranges::sort(m_changes, {}, &Image::HeapChange::serial);
	const auto [first, last] = std::ranges::unique(m_changes, {}, &Image::HeapChange::serial);
	m_changes.erase(first, last);
}

// The registered, unassociated image a change came from, if it still is one.
ImageId ImageHeap::CurrentImage(const Image::HeapChange& change) {
	auto&            textures = m_context.GetTextureCache();
	std::scoped_lock lock {textures.m_lock};
	ImageId          current;
	textures.ForEachImageWithAddress(change.data.address, [&](ImageId id, const Image& image) {
		if (image.serial == change.serial && !image.depth_id) current = id;
	});
	return current;
}

// Frees the elements the GPU is done with. On a full heap waits for it, for those that this draw's
// discovery released as well: their slots are uploaded again before anything reads them.
void ImageHeap::Reclaim(bool wait) {
	auto& scheduler = m_context.GetCommandScheduler();
	if (wait) {
		Retire();
		if (m_retired.empty()) return;
		Log::WriteToConsoleAndLog(fmt::format(
		    "GPU: image heap full, {} images in use, waits for the GPU to free {}\n",
		    m_elements.size() - m_retired.size(), m_retired.size()));
		const PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::ImageHeapFull);
		scheduler.Wait(m_retired.back().first);
	}
	while (!m_retired.empty() && scheduler.IsFree(m_retired.front().first)) {
		m_free.push_back(m_retired.front().second);
		m_retired.pop_front();
	}
}

uint32_t ImageHeap::Allocate() {
	Reclaim(false);
	const bool full = m_elements.size() >= m_capacity;
	if (m_free.empty() && full) [[unlikely]] Reclaim(true);
	if (m_free.empty()) {
		if (full) {
			size_t views = 0, probes = 0;
			for (const auto& memory: m_memories) {
				views += memory->views.size();
				for (const auto& view: memory->views) probes += view->count;
			}
			EXIT("image heaps exceed %u resident images: tables=%zu views=%zu probes=%zu listed=%zu "
			     "released=%zu retired=%zu\n",
			     m_capacity, m_memories.size(), views, probes, m_index.size(), m_released.size(),
			     m_retired.size());
		}
		m_elements.emplace_back();
		return static_cast<uint32_t>(m_elements.size() - 1u);
	}
	const auto index = m_free.back();
	m_free.pop_back();
	m_elements[index] = {};
	return index;
}

void ImageHeap::Resize(Memory& memory, uint64_t base, uint64_t size) {
	if (memory.base != base) {
		for (auto& view: memory.views) view->moved = true;
	}
	{
		std::scoped_lock lock {m_mutex};
		Unwatch(memory);
		memory.base = base;
		memory.size = size;
		// The next refresh rereads the whole table.
		memory.dirty_pages.assign((Common::AlignUp(base + size, TRACKER_PAGE_SIZE) -
		                           Common::AlignDown(base, TRACKER_PAGE_SIZE)) /
		                              TRACKER_PAGE_SIZE,
		                          uint8_t {1});
		memory.clean_at = UINT64_MAX;
	}
	memory.words.resize(size / 4u);
	std::erase_if(memory.dead, [&](const auto& word) { return word.first >= size / 4u; });
	auto& scheduler = m_context.GetCommandScheduler();
	for (auto& view: memory.views) {
		const auto count = std::min(view->limit, Probes(size, view->first, view->step));
		for (auto probe = count; probe < view->count; ++probe) {
			Assign(*view, probe, 0u);
		}
		view->count       = count;
		view->links.resize(count);
		const auto slots  = view->slots.size();
		view->slots.resize(size / 4u + 1u);
		view->dirty_end   = std::min(view->dirty_end, view->slots.size());
		view->dirty_begin = std::min(view->dirty_begin, view->dirty_end);
		if (view->slots.size() * sizeof(uint32_t) > view->buffer->Size()) {
			if (scheduler.Active()) {
				scheduler.DeferOperation([buffer = std::move(view->buffer)] {});
			}
			view->buffer = SlotBuffer(m_context, size);
			Widen(view->dirty_begin, view->dirty_end, 0u, view->slots.size());
		} else if (slots < view->slots.size()) {
			// Device words past the old end may hold stale slots.
			Widen(view->dirty_begin, view->dirty_end, slots, view->slots.size());
		}
	}
}

DrawCount::Loud ImageHeap::WhyLoud() const {
	using Loud = DrawCount::Loud;
	if (std::ranges::any_of(m_active, [](const View* view) { return view->dirty_begin != view->dirty_end; })) {
		return Loud::Slots;
	}
	if (!m_pending.empty() || !m_marked.empty() || !m_released.empty()) return Loud::Elements;
	if (Image::heap_has_changes.load(std::memory_order_acquire)) return Loud::Changes;
	if (std::ranges::any_of(m_active, [&](const View* view) { return NamesAway(*view); })) return Loud::Away;
	if (!m_held.empty() && m_held_serial != Image::serials.load(std::memory_order_relaxed)) return Loud::Held;
	if ((g_heap_revive || g_heap_marks) && !m_unmapped.empty() && m_map_changes != m_context.MapChanges()) return Loud::Elements;
	if (std::ranges::any_of(m_active, [&](const View* view) {
		    return m_context.GetBufferCache().HasGpuDirtyBytes(view->memory.base, view->memory.size);
	    })) {
		return Loud::CardTable;
	}
	return m_dcc.empty() ? Loud::No : Loud::Metadata; // Last, so that without it the draw would be quiet.
}

void ImageHeap::Rebind(RenderExecutor& executor) {
	KYTY_PROFILER_FUNCTION();
	auto& textures = m_context.GetTextureCache();
	m_away_known   = false; // Until Commit.
	// A changed image refreshes; one that changed identity needs new elements.
	TakeChanges();
	m_work += m_changes.size() + m_dcc.size() + m_marked.size() + m_pending.size();
	std::erase_if(m_changes, [&](const Image::HeapChange& change) {
		const auto id = CurrentImage(change);
		if (id) {
			textures.UpdateImage(id);
			const auto& image = textures.m_slot_images[id];
			if (const auto stencil = textures.FindStencilPlane(image, image.info.stencil)) {
				textures.UpdateImage(stencil);
			}
			m_away.emplace_back(change.serial, id);
		}
		return static_cast<bool>(id);
	});
	ForEachChanged([&](uint32_t index) { Mark(index, State::Stale); });
	const auto resolve = [&](const Element& element) {
		const auto& key = element.key;
		const auto resource = IR::ImageHeapResource(
		    {.dimension = key.dimension, .depth_compare = key.depth_view, .r128 = key.r128}, element.kind);
		return executor.ResolveTexture(resource, element.key.value);
	};
	// A listed element whose descriptor resolves to another image is stale; true once it leaves
	// the list. A held element whose texture is unmapped waits for its memory instead.
	const auto retry = [&](uint32_t index) {
		const auto& element = m_elements[index];
		if (element.state != State::Live) return true;
		const auto binding = resolve(element);
		if (binding.image_id == element.image &&
		    (!element.image || textures.m_slot_images[element.image].serial == element.serial)) {
			if (element.image || !binding.desc.info.data.Empty()) return false;
			if (const auto bytes = executor.UnmappedBytes(); bytes.all != 0u) {
				m_unmapped.push_back({index, bytes.all, bytes.needed});
			}
			return true;
		}
		Mark(index, State::Stale);
		return true;
	};
	// Discovery applies the color metadata clears written since the last draw.
	std::erase_if(m_dcc, retry);
	// Held elements retry once an image is created, such as a render target of their extent.
	if (const auto serial = Image::serials.load(std::memory_order_relaxed);
	    m_held_serial != serial) {
		m_held_serial = serial;
		m_work += m_held.size();
		std::erase_if(m_held, retry);
	}
	// The same for a texture that was looked up before its memory was mapped.
	if (const auto now = m_context.MapChanges(); (g_heap_revive || g_heap_marks) && m_map_changes != now) [[unlikely]] {
		m_map_changes = now;
		std::erase_if(m_unmapped, [&](const Unmapped& entry) {
			const auto& element = m_elements[entry.index];
			if (element.state != State::Live) return true;
			const auto address = TextureAddress(element.key.value.dwords[0], element.key.value.dwords[1]);
			if (!g_heap_revive && entry.marked) return false;
			if (!m_context.IsMapped(address, g_heap_revive ? 1u : entry.needed)) return false;
			Mark(entry.index, State::Stale);
			m_revived++;
			m_work++;
			return true;
		});
	}
	Repoint();
	for (const auto index: m_pending) {
		if (m_elements[index].refs == 0u) continue;
		auto binding = resolve(m_elements[index]);
		if (const auto& refusal = executor.RefusedBy()) [[unlikely]] {
			ReportBadTexture(m_elements[index], refusal->check, refusal->unsupported);
		}
		if (executor.IsHuge() && m_elements[index].first.view != nullptr) [[unlikely]] {
			executor.ReportHugeTexture(PlaceName(m_elements[index].first), "the GPU thread for the image heap",
			                           m_elements[index].key.value, binding);
		}
		if (binding.image_id) {
			auto& image   = textures.GetImage(binding.image_id);
			auto& element = m_elements[index];
			// Pinned before the refresh, so a CPU write after it reports a change.
			image.heap_refs.fetch_add(1u, std::memory_order_relaxed);
			element.image      = binding.image_id;
			element.serial     = image.serial;
			m_by_serial.emplace(image.serial, index);
			binding.layout     = image.ReadLayout();
			binding.image_view = textures.FindTexture(binding.image_id, binding.desc);
			if (binding.desc.info.metadata.kind == ImageMetadataKind::Dcc) m_dcc.push_back(index);
			m_away.emplace_back(image.serial, binding.image_id);
		} else if (!binding.desc.info.data.Empty()) {
			m_held.push_back(index);
		} else if (const auto bytes = executor.UnmappedBytes(); bytes.all != 0u) {
			const auto& words = m_elements[index].key.value.dwords;
			const bool  marks = g_heap_marks && m_context.IsMapped(TextureAddress(words[0], words[1]), bytes.needed);
			m_unmapped.push_back({index, bytes.all, bytes.needed, marks});
			if (marks) [[unlikely]] {
				binding.image_view = MarkFor(m_elements[index]);
				if (binding.image_view) binding.layout = vk::ImageLayout::eShaderReadOnlyOptimal;
			}
		}
		m_writes.push_back({index, {nullptr, binding.image_view, binding.layout}});
	}
	m_pending.clear();
	WriteDescriptors();
}

std::string ImageHeap::PlaceName(const Place& place) {
	const auto& view = *place.view;
	return fmt::format("table=0x{:x} size=0x{:x} offset=0x{:x}", view.memory.base, view.memory.size,
	                   view.first + place.probe * view.step);
}

void ImageHeap::ReportBadTexture(const Element& element, const Common::CheckFailed& check,
                                 bool unsupported) const {
	const auto shader = PerfDiag::g_image_shader;
	if (element.first.view == nullptr || !IR::FirstBadDescriptor(shader, UINT32_MAX, check.file, check.line)) {
		return;
	}
	const auto& view   = *element.first.view;
	const auto  offset = view.first + element.first.probe * view.step;
	const auto  bytes  = element.key.r128 ? 16u : 32u;
	auto        now    = element.key.value;
	now.dwords.fill(0u);
	const bool read = LibKernel::Memory::TryReadBacking(
	    view.memory.base + offset, now.dwords.data(), std::min<uint64_t>(bytes, view.memory.size - offset));
	Graphics::ReportBadTexture(shader, PlaceName(element.first), "the GPU thread for the image heap",
	                           element.key.value, check, unsupported, read ? &now : nullptr);
}

void ImageHeap::WriteDescriptors() {
	if (m_writes.empty()) return;
	m_vk_writes.resize(m_writes.size());
	for (size_t write = 0; write < m_writes.size(); ++write) {
		m_vk_writes[write]                 = vk::WriteDescriptorSet {};
		m_vk_writes[write].dstSet          = m_set;
		m_vk_writes[write].dstArrayElement = m_writes[write].first;
		m_vk_writes[write].descriptorCount = 1;
		m_vk_writes[write].descriptorType  = vk::DescriptorType::eSampledImage;
		m_vk_writes[write].pImageInfo      = &m_writes[write].second;
	}
	m_context.GetGraphics().device.updateDescriptorSets(static_cast<uint32_t>(m_vk_writes.size()),
	                                                    m_vk_writes.data(), 0, nullptr);
	m_writes.clear();
}

void ImageHeap::Commit(CommandBuffer& buffer, vk::PipelineBindPoint bind_point,
                       vk::PipelineLayout layout) {
	KYTY_PROFILER_FUNCTION();
	m_slot_copies.clear();
	StreamBuffer* stream_buffer = nullptr;
	for (auto* view: m_active) {
		if (view->dirty_begin == view->dirty_end) continue;
		const auto slots = std::span(view->slots).subspan(view->dirty_begin,
		                                                  view->dirty_end - view->dirty_begin);
		if (stream_buffer == nullptr) {
			stream_buffer = &m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		}
		const auto offset = stream_buffer->Copy(slots.data(), slots.size_bytes(), sizeof(uint32_t));
		m_slot_copies.push_back({view->buffer->Handle(), offset,
		                         view->dirty_begin * sizeof(uint32_t), slots.size_bytes()});
		view->dirty_begin = view->dirty_end = 0;
		view->upload_tick = m_context.GetCommandScheduler().CurrentTick();
	}
	m_committed.swap(m_active);
	m_active.clear();
	if (!m_slot_copies.empty()) {
		buffer.EndRendering();
		const auto native = g_one_barrier ? buffer.SyncAll(PerfDiag::ComputeBarrier::Command)
		                                  : buffer.Handle();
		if (!g_one_barrier) [[unlikely]] {
			const vk::MemoryBarrier2 before {
			    .srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
			    .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
			    .dstStageMask  = vk::PipelineStageFlagBits2::eTransfer,
			    .dstAccessMask = vk::AccessFlagBits2::eTransferWrite};
			native.pipelineBarrier2(
			    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &before});
		}
		GpuTimer::Note(GpuTimer::BufferCopy);
		for (const auto& copy: m_slot_copies) {
			const vk::BufferCopy region {copy.src_offset, copy.dst_offset, copy.size};
			native.copyBuffer(stream_buffer->Handle(), copy.dst, 1, &region);
		}
		const vk::MemoryBarrier2 after {
		    .srcStageMask  = vk::PipelineStageFlagBits2::eTransfer,
		    .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
		    .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader |
		                     vk::PipelineStageFlagBits2::eAllGraphics,
		    .dstAccessMask = vk::AccessFlagBits2::eShaderRead};
		native.pipelineBarrier2(
		    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &after});
	}
	Retire();
	// Images that left the read layout since discovery, such as by its own uploads, return to it
	// now, freed ones too; the next discovery still takes their changes.
	if (Image::heap_has_changes.load(std::memory_order_acquire)) {
		{
			std::scoped_lock lock {Image::heap_mutex};
			m_changes.assign(Image::heap_changes.begin(), Image::heap_changes.end());
		}
		std::ranges::sort(m_changes, {}, &Image::HeapChange::serial);
		std::erase_if(m_changes, [&](const Image::HeapChange& change) {
			const auto id = CurrentImage(change);
			if (id) m_away.emplace_back(change.serial, id);
			return static_cast<bool>(id);
		});
	} else {
		m_changes.clear();
	}
	ForEachChanged([&](uint32_t index) {
		m_away.emplace_back(m_elements[index].serial, m_elements[index].image);
	});
	std::ranges::sort(m_away);
	m_away.erase(std::ranges::unique(m_away).begin(), m_away.end());
	m_work += m_slot_copies.size();
	if (!ImageStamps::s_on) {
		m_work += m_away.size();
	} else if (g_parallel_draws == 2) [[unlikely]] {
		m_work += CountAwaySlots();
	}
	// With gpuBackend.parallelDraws an image that no table of this draw names stays as it is, so that draws of other
	// tables have nothing to do for it. It waits in the list for the first draw or dispatch that could read it.
	const bool waits = ImageStamps::s_on && m_away.size() <= MaxWaiting;
	// This draw's own bindings own the layouts of its attachments and storage images. An image
	// this draw's discovery freed lives until the tick ends, and its slots still select it.
	auto& textures = m_context.GetTextureCache();
	auto& scheduler = m_context.GetCommandScheduler();
	m_away_barriers.clear();
	std::erase_if(m_away, [&](const std::pair<uint64_t, ImageId>& away) {
		auto* image = textures.m_slot_images.try_get(away.second);
		if (image == nullptr || image->serial != away.first ||
		    image->heap_refs.load(std::memory_order_relaxed) == 0u) {
			return true;
		}
		if (image->binding.is_target || image->binding.shader_write ||
		    image->binding.force_general) {
			return false;
		}
		if (waits && (image->backing.state.layout != image->ReadLayout() || !image->backing.subresource_states.empty())) {
			bool named = false;
			ForEachSharing(*image, [&](View& view) { named |= std::ranges::find(m_committed, &view) != m_committed.end(); });
			if (!named) return false;
		}
		auto barriers = image->GetBarriers(
		    image->ReadLayout(), vk::AccessFlagBits2::eShaderRead,
		    vk::PipelineStageFlagBits2::eAllGraphics | vk::PipelineStageFlagBits2::eComputeShader,
		    std::nullopt);
		if (!barriers.empty()) {
			if (std::ranges::all_of(barriers, [](const auto& b) {
				    return b.oldLayout == vk::ImageLayout::eUndefined;
			    })) {
				buffer.EndRendering();
				for (const auto& b: barriers) {
					scheduler.BarrierFirst(b);
				}
			} else {
				m_away_barriers.insert(m_away_barriers.end(), barriers.begin(), barriers.end());
			}
		}
		return true;
	});
	if (!m_away_barriers.empty()) {
		buffer.EndRendering();
		buffer.Handle().pipelineBarrier2(vk::DependencyInfo {
		    .imageMemoryBarrierCount = static_cast<uint32_t>(m_away_barriers.size()),
		    .pImageMemoryBarriers    = m_away_barriers.data()});
		if (buffer.ComputePending()) {
			PerfDiag::GetStats().compute_image_barriers.fetch_add(1, std::memory_order_relaxed);
		}
	}
	if (ImageStamps::s_on && !m_away.empty()) {
		++m_away_number;
		for (const auto& away: m_away) {
			ForEachSharing(textures.m_slot_images[away.second], [&](View& view) { view.away = m_away_number; });
		}
	}
	m_away_known = ImageStamps::s_on;
	buffer.Native().bindDescriptorSets(bind_point, layout, IR::ImageHeapSet, 1, &m_set, 0,
	                                   nullptr);
}

template <typename Fn>
void ImageHeap::ForEachSharing(const Image& image, Fn&& fn) {
	const auto visit = [&](uint64_t serial) {
		const auto [first, last] = m_by_serial.equal_range(serial);
		for (auto entry = first; entry != last; ++entry) {
			for (auto place = m_elements[entry->second].first; place.view != nullptr;
			     place      = place.view->links[place.probe].next) {
				fn(*place.view);
			}
		}
	};
	visit(image.serial); // Also if it is freed and no longer found by its address.
	auto&            textures = m_context.GetTextureCache();
	std::scoped_lock lock {textures.m_lock};
	// Whoever names a stencil plane is bound to its depth image.
	const auto visit_depth = [&](const Image& plane) {
		if (const auto* depth = plane.depth_id ? textures.m_slot_images.try_get(plane.depth_id) : nullptr; depth != nullptr) {
			visit(depth->serial);
		}
	};
	visit_depth(image);
	for (const auto& range: {image.info.data, image.info.stencil}) {
		if (range.Empty()) continue;
		textures.ForEachImageInRegion(range.address, range.size, [&](ImageId, Image& other) {
			if (other.serial != image.serial && other.heap_refs.load(std::memory_order_relaxed) != 0u) visit(other.serial);
			visit_depth(other);
		});
	}
}

uint64_t ImageHeap::CountAwaySlots() {
	auto&                     textures = m_context.GetTextureCache();
	std::vector<const Image*> images;
	for (const auto& [serial, id]: m_away) {
		if (const auto* image = textures.m_slot_images.try_get(id); image != nullptr && image->serial == serial) {
			images.push_back(image);
		}
	}
	if (images.empty()) return 0;
	const auto overlaps = [](const GuestRange& a, const GuestRange& b) {
		return !a.Empty() && !b.Empty() && a.address < b.End() && b.address < a.End();
	};
	uint64_t slots = 0;
	for (const auto* view: m_committed) {
		uint32_t last = 0; // Tables have many entries of one texture in a row.
		for (uint64_t probe = 0; probe < view->count; ++probe) {
			const auto index = view->slots[(view->first + probe * view->step) / 4u] & ElementMask;
			if (index == std::exchange(last, index) || index == 0u) continue;
			const auto* image = textures.m_slot_images.try_get(m_elements[index].image);
			if (image == nullptr || image->serial != m_elements[index].serial) continue;
			slots += std::ranges::any_of(images, [&](const Image* away) {
				return away == image || overlaps(away->info.data, image->info.data) ||
				       overlaps(away->info.stencil, image->info.data) || overlaps(away->info.data, image->info.stencil);
			})
			             ? 1u
			             : 0u;
		}
	}
	return slots;
}

bool ImageHeap::IsSettled() {
	auto& textures  = m_context.GetTextureCache();
	auto& scheduler = m_context.GetCommandScheduler();
	return std::ranges::all_of(m_committed, [&](const View* view) {
		if (!scheduler.IsGraphicsDone(view->upload_tick)) {
			return false;
		}
		uint32_t last = 0; // Tables have many entries of one texture in a row.
		for (uint64_t probe = 0; probe < view->count; ++probe) {
			const auto index = view->slots[(view->first + probe * view->step) / 4u] & ElementMask;
			if (index == std::exchange(last, index) || index == 0u || !m_elements[index].image) continue;
			const auto* image = textures.m_slot_images.try_get(m_elements[index].image);
			if (image == nullptr || image->serial != m_elements[index].serial || !image->IsSettled()) {
				if (static uint32_t refused = 0; g_early_results == 2 && (refused++ < 16 || refused % 211 == 0)) [[unlikely]] {
					std::fprintf(stderr, "EARLY_RESULTS unsettled: heap entry %u at 0x%llx %ux%u format %s size %llu:%s\n", index,
					             image == nullptr ? 0ull : static_cast<unsigned long long>(image->info.data.address),
					             image == nullptr ? 0u : image->info.extent.width, image == nullptr ? 0u : image->info.extent.height,
					             image == nullptr ? "-" : vk::to_string(image->info.pixel_format).c_str(),
					             image == nullptr ? 0ull : static_cast<unsigned long long>(image->info.data.size),
					             image == nullptr ? " gone" : image->WhyUnsettled().c_str());
				}
				return false;
			}
		}
		return true;
	});
}

void ImageHeap::Bind(vk::CommandBuffer buffer, vk::PipelineLayout layout) const {
	buffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout, IR::ImageHeapSet, 1, &m_set, 0, nullptr);
}

void ImageHeap::UnmapMemory(uint64_t address, uint64_t size) {
	// The range's images are freed. Their words stay null until their descriptors change, or until a draw or
	// dispatch finds the start of the texture mapped, see Revive. That is the next one if the game gave back only
	// the fine levels, which come last. Other changes wait for discovery.
	TakeChanges();
	const auto other = [&](const Image::HeapChange& change) {
		return !ImageRangeOverlaps(change.data, {address, size});
	};
	{
		std::scoped_lock lock {Image::heap_mutex};
		std::ranges::copy_if(m_changes, std::back_inserter(Image::heap_changes), other);
		Image::heap_has_changes.store(!Image::heap_changes.empty(), std::memory_order_release);
	}
	std::erase_if(m_changes, other);
	std::scoped_lock lock {m_mutex};
	std::erase_if(m_memories, [&](const std::unique_ptr<Memory>& memory) {
		if (address >= memory->base + memory->size || memory->base >= address + size) {
			return false;
		}
		Drop(*memory);
		return true;
	});
	ForEachChanged([&](uint32_t index) { Mark(index, State::Buried); });
	Repoint();
}

void ImageHeap::RunGarbageCollector() {
	const auto& graphics     = m_context.GetGraphics();
	const bool  pressed      = graphics.CanReportMemoryUsage() &&
	                     graphics.GetCacheMemoryUsage() > graphics.GetTotalMemoryBudget();
	const auto  small_frames = pressed ? PressedSmallTableIdleFrames : SmallTableIdleFrames;
	const auto  large_frames = pressed ? PressedTableIdleFrames : LargeTableIdleFrames;
	std::scoped_lock lock {m_mutex};
	std::erase_if(m_memories, [&](const std::unique_ptr<Memory>& memory) {
		memory->idle = memory->draw > m_suspend_draw ? 0u : memory->idle + 1u;
		if (memory->idle < (memory->size < MinTableBytes ? small_frames : large_frames)) {
			return false;
		}
		Drop(*memory);
		return true;
	});
	// No draw may follow for a while, as on a loading screen, and the next one needs the elements.
	Retire();
	m_suspend_draw = m_draw;
}

void ImageHeap::Drop(Memory& memory) {
	Unwatch(memory);
	for (auto& view: memory.views) DropView(*view);
}

} // namespace Libs::Graphics
