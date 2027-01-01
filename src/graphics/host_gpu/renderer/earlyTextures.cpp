#include "graphics/host_gpu/renderer/earlyTextures.h"

#include "common/longFrames.h"
#include "graphics/host_gpu/renderer/earlyLook.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>
#include <optional>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MaxFrameBytes = uint64_t {32} << 20u;
constexpr uint64_t MaxBytes      = uint64_t {32} << 20u; // Of one.
constexpr size_t   MaxWaiting    = 2048;

} // namespace

bool EarlyTextures::IsNew(uint64_t hash, uint32_t age_bits) noexcept {
	hash ^= (Common::LongFrames::Detail::Ticks() >> age_bits) * 0x9e3779b97f4a7c15ull;
	auto& place = m_seen[hash % m_seen.size()];
	return place.load(std::memory_order_relaxed) != hash && place.exchange(hash, std::memory_order_relaxed) != hash;
}

void EarlyTextures::OnStage(const ShaderRecompiler::IR::ResourcePlan&     plan,
                            const ShaderRecompiler::IR::ResourceSnapshot& resources,
                            std::span<const TableReadAhead::ExpectedHeap> heaps) {
	if (!m_room.load(std::memory_order_relaxed)) {
		return;
	}
	const auto& images = plan.info.images;
	for (size_t i = 0; i < std::min(images.size(), resources.images.size()); ++i) {
		if (!images[i].written && !images[i].heap) {
			AddTexture(images[i], resources.images[i]);
		}
	}
	for (const auto& heap: heaps) {
		const auto&                   request = heap.request;
		const std::array<uint64_t, 4> key {request.base, request.size, request.step, request.first};
		// Some 10 ms: once in a frame is enough.
		if (!IsNew(EarlyLook::HashWords({reinterpret_cast<const uint32_t*>(key.data()), 8u}, 1), 25)) {
			continue;
		}
		const std::lock_guard lock {m_mutex};
		if (m_tables.size() < MaxWaiting) {
			auto& table = m_tables.emplace_back(request);
			table.root  = &images[heap.image]; // The plan stays.
			m_waiting.fetch_add(1, std::memory_order_release);
		}
	}
}

void EarlyTextures::AddTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                               const ShaderRecompiler::IR::DescriptorValue& value) {
	// Some 90 ms, as one that is there now can leave.
	if (!IsNew(EarlyLook::HashWords(value.dwords, static_cast<uint64_t>(resource.dimension)), 28)) {
		return;
	}
	TextureCache::ImageDesc desc;
	if (!DescribeForGuess(m_context, resource, value, desc)) {
		return;
	}
	const auto& data = desc.info.data;
	if (data.Empty() || data.size > MaxBytes || desc.info.IsDepth() ||
	    desc.info.metadata.kind != ImageMetadataKind::None || !m_context.IsMapped(data.address, data.size) ||
	    m_context.GetTextureCache().MayConcern(data.address, data.size)) {
		return;
	}
	m_noted.fetch_add(1, std::memory_order_relaxed);
	const std::lock_guard lock {m_mutex};
	if (m_textures.size() < MaxWaiting) {
		m_textures.push_back(std::move(desc));
		m_waiting.fetch_add(1, std::memory_order_release);
	}
}

void EarlyTextures::EndFrame() noexcept {
	m_frame_bytes = 0;
	m_room.store(!m_context.GetGraphics().IsCardFull(), std::memory_order_relaxed);
}

void EarlyTextures::DoOne() {
	std::optional<TextureCache::ImageDesc> desc;
	std::optional<Table>                   table;
	{
		const std::lock_guard lock {m_mutex};
		if (!m_textures.empty()) {
			desc = std::move(m_textures.front());
			m_textures.pop_front();
		} else if (!m_tables.empty()) {
			table = m_tables.front();
			m_tables.pop_front();
		} else {
			return;
		}
		m_waiting.fetch_sub(1, std::memory_order_relaxed);
	}
	if (table.has_value()) {
		m_tables_read++;
		m_found.clear();
		m_context.GetImageHeap().CollectNew(*table, m_found);
		for (const auto& [resource, value]: m_found) AddTexture(resource, value);
		return;
	}
	auto&      textures = m_context.GetTextureCache();
	const auto bytes    = desc->info.data.size;
	if (m_frame_bytes + bytes > MaxFrameBytes || m_context.GetGraphics().IsCardFull()) {
		m_no_room++;
		return;
	}
	// The look was some time ago.
	const auto id = m_context.IsMapped(desc->info.data.address, bytes) ? textures.MakeAhead(*desc) : ImageId {};
	if (!id) {
		m_refused++;
		return;
	}
	m_frame_bytes += bytes;
	m_bytes += bytes;
	if (PerfDiag::g_enabled) {
		const auto& image = textures.GetUntouched(id);
		m_made.push_back({id, image.serial, image.tick_accessed_last});
	}
}

void EarlyTextures::Print(std::FILE* out, double frames) {
	const auto& textures = m_context.GetTextureCache();
	size_t      used     = 0;
	for (const auto& made: m_made) used += textures.WasUsedSince(made.id, made.serial, made.tick) ? 1u : 0u;
	const auto per_frame = [&](uint64_t& sum) { return static_cast<double>(std::exchange(sum, 0)) / frames; };
	std::fprintf(out,
	             "    textures ahead, per frame: tables looked at %.1f, not in the cache %.1f, made %.2f with %.2f MB (used "
	             "since by a draw %.0f %%), refused %.2f, no room %.2f%s\n",
	             per_frame(m_tables_read), static_cast<double>(m_noted.exchange(0, std::memory_order_relaxed)) / frames,
	             static_cast<double>(m_made.size()) / frames, per_frame(m_bytes) / 1048576.0,
	             100.0 * static_cast<double>(used) / static_cast<double>(std::max<size_t>(m_made.size(), 1)),
	             per_frame(m_refused), per_frame(m_no_room), m_room.load(std::memory_order_relaxed) ? "" : " | the card is full");
	m_made.clear();
}

} // namespace Libs::Graphics
