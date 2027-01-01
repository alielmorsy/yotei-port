#include "graphics/host_gpu/renderer/drawCount.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/drawRuns.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fmt/format.h>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace Libs::Graphics {

static constexpr std::array<const char*, DrawCount::Doubts> DoubtNames {
    "nothing to do",        "not noted",         "not prepared",         "not looked at in time",
    "store to come",        "memory or shader map", "buffer not known",  "buffer came or went",
    "new write of the card", "image not known",  "no stream block",      "recipe not made",
    "words of the card",    "newer texels in an image",
    "image changed",        "image not settled", "color metadata",       "other targets",
    "pass ended",           "target changed",    "page open again",      "image heap not quiet", "range to upload",      "range moved",
    "pipeline not ready",   "table words"};
static constexpr std::array<const char*, DrawCount::Wrongs> WrongNames {
    "a new buffer", "another image bound", "an image changed", "a submission", "another pass", "another recipe",
    "other targets", "a table word of the card", "a store that later uploads do not know of",
    "work for the image heap"};
static constexpr std::array<const char*, DrawLook::Ranges> RangeNames {
    "clean", "first use in the frame", "small copy", "upload", "no buffer"};
static constexpr std::array<const char*, DrawLook::Refusals> RefusalNames {
    "other", "mode", "indices", "nothing to draw", "shape", "shaders", "too much for a recipe", "place of a range"};
static constexpr std::array<const char*, DrawCount::Shapes> ShapeNames {
    "none", "an open query", "instances that the card counts", "indices of one byte", "too many vertex buffers",
    "too many descriptors"};
static constexpr std::array<const char*, DrawCount::Stays> StayNames {
    "", "ended before", "samples its target", "patch or mesh", "shape", "pipeline not ready", "reads by address",
    "words of the card", "writes", "measuring option"};
static constexpr std::array<const char*, DrawCount::Louds> LoudNames {
    "quiet", "table changed", "table begins with other textures", "images to find or let go", "images changed", "image not readable yet", "image made",
    "table written by the card", "quiet but for color metadata"};
static constexpr std::array<const char*, DrawLook::Unknowns> UnknownNames {
    "other", "no lookup kept", "others came or went there", "clear keys of another window", "view for each level",
    "no view yet", "sampler"};
static constexpr std::array<const char*, static_cast<size_t>(TextureCache::Unsettled::Count)> UnsettledNames {
    "changed since", "gone", "stored to by the game", "written by the card", "not watched whole", "parts in several states",
    "other layout or access", "levels to load", "stencil plane", "pending clear"};

void DrawCount::Print(std::FILE* out, double frames, const ThreadTimes& times) {
	EndRow();
	const auto moved = static_cast<double>(std::max<uint64_t>(sums.movable, 1));
	const auto of    = [&](Doubt why) { return static_cast<double>(sums.doubts[static_cast<size_t>(why)]); };
	const auto pass  = of(Doubt::None), ranges = pass + of(Doubt::DirtyRange);
	std::fprintf(out,
	             "  SHORT_TEST per frame: %.1f draws could move, %.1f stay | nothing to do for %.1f (%.1f %%), with single "
	             "ranges to upload %.1f (%.1f %%) | in rows of 8 or more %.1f, 16 %.1f, 32 %.1f\n    first doubt:",
	             static_cast<double>(sums.movable) / frames, static_cast<double>(sums.stay) / frames, pass / frames,
	             100.0 * pass / moved, ranges / frames, 100.0 * ranges / moved,
	             static_cast<double>(sums.in_rows[0]) / frames, static_cast<double>(sums.in_rows[1]) / frames,
	             static_cast<double>(sums.in_rows[2]) / frames);
	for (size_t i = 1; i < Doubts; ++i) {
		std::fprintf(out, " %s %.1f |", DoubtNames[i], static_cast<double>(sums.doubts[i]) / frames);
	}
	std::fprintf(out, " stored to after the look %.1f, of them with own stores %.1f\n    wrong since the start:",
	             static_cast<double>(sums.stored) / frames, static_cast<double>(sums.own_stored) / frames);
	for (size_t i = 0; i < Wrongs; ++i) {
		std::fprintf(out, " %s %llu |", WrongNames[i], static_cast<unsigned long long>(wrong[i]));
	}
	std::fprintf(out, " not counted there: a buffer that came or went after another thread changed the memory map %llu, or an "
	                  "image %llu",
	             static_cast<unsigned long long>(excused[static_cast<size_t>(Excuse::Map)]),
	             static_cast<unsigned long long>(excused[static_cast<size_t>(Excuse::Image)]));
	const auto list = [&](const char* title, const auto& names, const auto& counts) {
		std::fprintf(out, "\n    %s:", title);
		for (size_t i = 0; i < counts.size(); ++i) {
			std::fprintf(out, " %s %.1f |", names[i], static_cast<double>(counts[i]) / frames);
		}
	};
	list("RANGES of the draws looked at, per frame", RangeNames, sums.ranges);
	list("IMAGES_UNKNOWN, draws by the first cause", UnknownNames, sums.unknown);
	list("IMAGES_UNSETTLED, draws by the first cause", UnsettledNames, sums.unsettled);
	list("NO_RECIPE, draws by the cause", RefusalNames, sums.refusals);
	std::fprintf(out, "\n    CARD_WORDS in the tables of %.1f draws per frame", static_cast<double>(sums.card_words) / frames);
	std::fprintf(out, "\n    TARGETS looked up again for nothing by %.1f draws per frame",
	             static_cast<double>(sums.targets_again) / frames);
	std::fprintf(out, "\n    STAY, draws per frame by the cause (ns each):");
	for (size_t i = 1; i < Stays; ++i) {
		const auto& time = sums.stay_times[i];
		std::fprintf(out, " %s %.1f (%.0f) |", StayNames[i], static_cast<double>(sums.stays[i]) / frames,
		             static_cast<double>(time.ns) / static_cast<double>(std::max<uint64_t>(time.draws, 1)));
	}
	if (PerfDiag::g_enabled) {
		constexpr size_t MaxShaders = 8;
		std::fprintf(out, "\n    SHAPE, draws per frame by the cause, at most %u descriptors in a draw and %u in a recipe:",
		             sums.most_descriptors, DrawRecipe::MaxInfos);
		for (size_t i = 1; i < Shapes; ++i) {
			std::fprintf(out, " %s %.1f |", ShapeNames[i], static_cast<double>(sums.shapes[i]) / frames);
		}
		std::vector<std::pair<std::array<uint64_t, 2>, Sums::Shaped>> leading(sums.shape_shaders.begin(),
		                                                                     sums.shape_shaders.end());
		std::ranges::sort(leading, std::ranges::greater {}, [](const auto& entry) { return entry.second.draws; });
		for (const auto& [shaders, shaped]: std::span {leading}.first(std::min(leading.size(), MaxShaders))) {
			std::fprintf(out, " [%016llx %016llx x%.1f, %s, descriptors %u]", static_cast<unsigned long long>(shaders[0]),
			             static_cast<unsigned long long>(shaders[1]), static_cast<double>(shaped.draws) / frames,
			             ShapeNames[static_cast<size_t>(shaped.shape)], shaped.descriptors);
		}
	}
	list("HEAP_LOUD, draws with an image heap by the first cause", LoudNames, sums.loud);
	std::fprintf(out, "\n    HEAP_DRAWS that could move, by the first doubt:");
	for (size_t i = 0; i < Doubts; ++i) {
		if (sums.heap_doubts[i] == 0) continue;
		std::fprintf(out, " %s %.1f |", DoubtNames[i], static_cast<double>(sums.heap_doubts[i]) / frames);
	}
	std::fprintf(out, "\n    USUAL_WAY of draws that could move, ns each by the first doubt (timed):");
	for (size_t i = 0; i < Doubts; ++i) {
		const auto& time = sums.doubt_times[i];
		if (time.draws == 0) continue;
		std::fprintf(out, " %s %.0f (%llu) |", DoubtNames[i], static_cast<double>(time.ns) / static_cast<double>(time.draws),
		             static_cast<unsigned long long>(time.draws));
	}
	const auto each = [&](Way way) {
		const auto& time = sums.times[static_cast<size_t>(way)];
		return static_cast<double>(time.ns) / static_cast<double>(std::max<uint64_t>(time.draws, 1));
	};
	std::fprintf(out,
	             "\n    SHORT_WAY per frame: %.1f draws from a recipe made ahead | ns each, of one in %u: short %.0f, usual %.0f, "
	             "those that stay %.0f",
	             static_cast<double>(sums.shorts) / frames, TimedDraws, each(Way::Short), each(Way::Usual), each(Way::Stays));
	const auto ms = [&](uint64_t ns) { return static_cast<double>(ns) / 1e6 / frames; };
	std::fprintf(out,
	             "\n    DRAW_THREADS, %zu together, ms per frame: working %.2f, waiting awake %.2f, asleep %.2f | stream KB per "
	             "frame %.1f, blocks in use %u of %u, they lie in %s memory, the stream ring in %s\n",
	             times.threads, ms(times.working), ms(times.awake), ms(times.asleep),
	             static_cast<double>(times.bytes) / 1024.0 / frames, times.blocks, times.all_blocks,
	             times.blocks_on_card ? "video" : "system", times.ring_on_card ? "video" : "system");
	sums = {};
}

// The stages of a noted draw that a draw thread looked up. A stage without images may still hold those of another
// draw.
template <typename Func>
static void ForEachLookedUp(const DrawRenderState& state, Func&& func) {
	for (const auto* stage: {&state.vertex_info[0].stage, state.ps_active ? &state.ps_input_info.stage : nullptr}) {
		if (stage != nullptr && stage->ahead != nullptr && !stage->module->info.info.images.empty()) {
			func(static_cast<const PreparedBindings&>(*stage->ahead));
		}
	}
}

DrawCount::Loud RenderExecutor::AskHeap(NotedDraw& noted) {
	using Loud = DrawCount::Loud;
	auto& heap = m_context.GetImageHeap();
	heap.BeginDraw();
	ImageHeap::Quiet tables {heap};
	if (!PipelineCache::AskHeaps(noted.tables, noted.state.ps_active, tables)) {
		return tables.loud != Loud::No ? tables.loud : Loud::Kinds;
	}
	auto loud = tables.loud != Loud::No ? tables.loud : heap.WhyLoud();
	if (DrawCount::s_plants_blind) [[unlikely]] loud = Loud::No;
	if (loud != Loud::No) {
		return loud;
	}
	// The draw thread could not know where the slots are.
	auto&      stream = *m_context.GetDrawRuns()->Stream();
	const auto place  = [&](const PipelineCache::DrawTables::Stage& stage, const PreparedBindings& found) {
		using Kind         = ShaderRecompiler::IR::DescriptorBindingKind;
		const auto& counts = stage.module->info.bindings.descriptor_counts;
		if (counts[static_cast<size_t>(Kind::FlattenedSrt)] == 0 &&
		    counts[static_cast<size_t>(Kind::FlattenedSrtUniform)] == 0) {
			return;
		}
		for (const auto& expected: stage.read.heaps) {
			if (expected.view.kinds.empty()) continue;
			const auto at = stage.specialization.images[expected.image].indirect_mapping_offset;
			stream.Replace(found.flattened_srt.offset + at * sizeof(uint32_t),
			               std::span {stage.resources.flattened_srt}.subspan(at, 3u));
		}
	};
	place(noted.tables.vertex, noted.vertex_bindings);
	if (noted.state.ps_active) place(noted.tables.pixel, noted.pixel_bindings);
	return Loud::No;
}

DrawCount::Doubt RenderExecutor::ShortTest(const CommandBuffer& buffer, NotedDraw* noted) {
	using Doubt = DrawCount::Doubt;
	if (noted == nullptr) return Doubt::NotNoted;
	if (!noted->ready) return Doubt::NotPrepared;
	const auto& look  = noted->look;
	const auto& ahead = noted->ahead;
	const auto& state = noted->state;
	if (!look.done) return Doubt::NotLookedAt;
	for (size_t i = 0; i < look.ranges.size(); ++i) m_count.sums.ranges[i] += look.ranges[i];
	if (!look.stores_made) return Doubt::StoreToCome;
	const auto mappings = LibKernel::Memory::MappingEpoch();
	if (noted->tables.shader_map != ShaderMapVersion() || noted->tables.mappings != mappings || mappings % 2u != 0) {
		return Doubt::Maps;
	}
	auto& buffers = m_context.GetBufferCache();
	if (!look.buffers_known) return Doubt::BufferUnknown;
	if (look.table != buffers.PageTableChanges()) return Doubt::BufferChanged;
	if (look.card_writes != buffers.GetWorkCounts().card_writes.load(std::memory_order_relaxed)) {
		return Doubt::CardWrite;
	}
	if (!look.made) [[unlikely]] {
		if (look.unknown != DrawLook::Unknown::None) {
			m_count.sums.unknown[static_cast<size_t>(look.unknown)]++;
			return Doubt::ImageUnknown;
		}
		m_count.refusal = look.refusal;
		return look.room ? Doubt::NoRecipe : Doubt::NoRoom;
	}
	// The draw thread could not tell whether the card wrote these, nor compare them with what it read.
	if (ahead.open_tables && !DrawCount::s_plants_blind) {
		using Words    = TableReadAhead::Words;
		const auto now = m_context.GetPipelineCache().CheckOpenTables(noted->tables, state.ps_active);
		if (now != Words::Same) [[unlikely]] {
			m_count.sums.card_words += now == Words::GpuWritten ? 1u : 0u;
			return now == Words::GpuWritten ? Doubt::CardWords : Doubt::Tables;
		}
	}
	// Only this thread can tell, and only once all before the draw is recorded.
	if (ahead.texels &&
	    std::ranges::any_of(std::span {ahead.reads}.first(ahead.read_count), [&](const AheadRecipe::Read& read) {
		    return read.texels && m_context.GetTextureCache().MayHoldNewerTexels(read.address);
	    })) {
		return Doubt::Texels;
	}
	// Whether an image is settled is asked now and not by the draw thread: the draws before this one settle most of
	// those that were not when it looked.
	for (const auto& [id, layout]: std::span {ahead.images}.first(ahead.image_count)) {
		if (ImageStamps::FoundAt(id) > look.images) [[unlikely]] return Doubt::ImageChanged;
		if (!ImageStamps::IsSettled(id, layout)) [[unlikely]] {
			auto&      cache = m_context.GetTextureCache();
			auto       now   = ImageStamps::Layout::Unknown;
			const auto why   = cache.WhyUnsettled(cache.m_slot_images[ImageId {id}], now);
			m_count.sums.unsettled[static_cast<size_t>(why)]++;
			return Doubt::ImageUnsettled;
		}
	}
	auto& scheduler = m_context.GetCommandScheduler();
	if (ahead.clear_keys && (noted->window != buffers.DrawWindow() || ahead.tick != scheduler.CurrentTick())) {
		return Doubt::ImageWindow;
	}
	// Draws with one context have all registers of the targets in common.
	const bool same_context = noted->context_number == m_draw_context && m_target_registers.known &&
	                          m_target_registers.mrt_mask == state.mrt_mask;
	const auto colors       = std::span {m_targets.colors, m_targets.color_count};
	if ((colors.empty() && !m_targets.depth.image_id) ||
	    (!same_context && (!SameTargetRegisters(buffer.GetRegisters(), state.mrt_mask) ||
	                       // The view of such a target goes by the blending too, see SelectPackedUnormViews.
	                       std::ranges::any_of(colors, [](const RenderColorInfo& color) {
		                       return color.desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm;
	                       })))) {
		return Doubt::Targets;
	}
	if (m_pass.number == 0 || m_pass.number != buffer.OpenPass()) return Doubt::PassEnded;
	auto&      held    = m_held;
	const auto frame   = m_context.GetTextureCache().m_gc_tick;
	const auto current = [&](const ResolveStamp& stamp) {
		return !stamp.clear_keys || (stamp.window == buffers.DrawWindow() && stamp.tick == scheduler.DrawTick());
	};
	if (!std::ranges::all_of(colors, [&](const RenderColorInfo& color) { return current(color.desc.stamp); }) ||
	    (m_targets.depth.image_id && !current(m_targets.depth.desc.stamp))) {
		return Doubt::TargetChanged;
	}
	if (!held.known || held.frame != frame) {
		// Behind a draw of the usual way the same tests as there, and the same notes. Their answer holds until one of
		// the images gets a stamp.
		held.count = ImageStamps::Count(); // First: a change meanwhile has to show.
		held.plane = {};
		if (!ContinuesPass(buffer, &held.plane)) return Doubt::TargetChanged;
		held.known = true;
		held.frame = frame;
	} else {
		const auto changed = [&](ImageId id) { return id && ImageStamps::At(id.index) > held.count; };
		if (std::ranges::any_of(colors, [&](const RenderColorInfo& color) { return changed(color.image_id); }) ||
		    changed(m_targets.depth.image_id) || changed(held.plane)) {
			return Doubt::TargetChanged;
		}
	}
	// A later upload of an open page goes ahead of all in its section if no store to the page was noted there, as
	// whoever reads it would have closed it (BufferCache::UploadFirst). These ranges are read without a look at their
	// pages. In the section of the look that is right, as they were closed in it.
	if (look.section != scheduler.SectionCount() && !DrawCount::s_plants_blind &&
	    std::ranges::any_of(std::span {ahead.reads}.first(ahead.read_count), [&](const AheadRecipe::Read& read) {
		    return buffers.IsRegionCpuModified(read.address, read.size);
	    })) {
		return Doubt::Reopened;
	}
	// Last, as it costs most. An image of the heap that is a target of the pass is in no layout to be read: that is noted
	// until a draw of the usual way behind the pass takes it back, see ImageHeap::Commit.
	if (ahead.heap) {
		m_count.loud = AskHeap(*noted);
		if (m_count.loud != DrawCount::Loud::No) return Doubt::HeapLoud;
	}
	return ahead.uploads ? Doubt::DirtyRange : Doubt::None;
}

void RenderExecutor::BeginCount(const CommandBuffer& buffer, NotedDraw* noted) {
	auto& count = m_count;
	count.doubt = ShortTest(buffer, noted);
	count.noted = noted;
	if (count.doubt != DrawCount::Doubt::None && count.doubt != DrawCount::Doubt::DirtyRange) {
		return;
	}
	count.images.clear();
	ForEachLookedUp(noted->state, [&](const PreparedBindings& found) {
		for (const auto& image: found.images) count.images.emplace_back(image.image_id, image.image_view);
	});
	auto& buffers    = m_context.GetBufferCache();
	count.own_images = ImageStamps::Own();
	count.all_images = ImageStamps::Count();
	count.table      = buffers.PageTableChanges();
	count.uploads    = buffers.GetWorkCounts().uploads.load(std::memory_order_relaxed);
	count.own_stores = noted->look.own_stores;
	count.pass       = buffer.OpenPass();
	count.tick       = m_context.GetCommandScheduler().CurrentTick();
	count.targets    = m_target_changes;
	count.rendering  = m_pass.rendering;
	count.heap_work   = m_context.GetImageHeap().Work();
	count.heap_stores = m_context.GetImageHeap().Stores();
	// Now, as the usual way may close the pages.
	if (std::ranges::any_of(std::span {noted->ahead.reads}.first(noted->ahead.read_count),
	                        [&](const AheadRecipe::Read& read) { return buffers.MissesStore(read.address, read.size); })) {
		TellWrong(DrawCount::Wrong::Unclosed, "", noted->state);
	}
}

void RenderExecutor::FindCardWords(const NotedDraw& noted) {
	const auto written = [&](const auto& ranges) {
		return std::ranges::any_of(ranges, [&](const auto& range) {
			return m_context.GetBufferCache().HasGpuDirtyBytes(range.address, uint64_t {range.count} * sizeof(uint32_t));
		});
	};
	const auto& vertex = noted.tables.vertex.read;
	const auto& pixel  = noted.tables.pixel.read;
	if (written(vertex.held) || written(vertex.open) ||
	    (noted.state.ps_active && (written(pixel.held) || written(pixel.open)))) {
		TellWrong(DrawCount::Wrong::CardWords, "", noted.state);
	}
}

namespace {

// Where the bytes of a descriptor come from.
struct InfoSource {
	enum class Kind : uint8_t { Image, Range, Words, Data };
	Kind                      kind    = Kind::Image; // Or sampler. Data: the words of the stage's shader_data.
	uint64_t                  address = 0, size = 0;
	std::span<const uint32_t> words {};
	const PreparedBindings*   stage = nullptr;
	uint32_t                  index = 0; // Among those of its kind.
};

// Calls func for each descriptor of the stages, in the order of a recipe.
template <typename Func>
void ListSources(std::span<PreparedBindings* const> stages, Func&& func) {
	using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
	for (const auto* prepared: stages) {
		const auto& program = prepared->runtime->module->info;
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = static_cast<size_t>(std::countr_zero(mask));
			const auto count = program.bindings.descriptor_counts[index];
			for (uint32_t i = 0; i < count; ++i) {
				InfoSource source;
				switch (static_cast<Kind>(index)) {
					case Kind::Buffers:
						source = {InfoSource::Kind::Range, prepared->buffer_sources[i].address, prepared->buffer_sources[i].size};
						break;
					case Kind::FlattenedSrt:
					case Kind::FlattenedSrtUniform:
						source = {.kind = InfoSource::Kind::Words, .words = prepared->runtime->resources->flattened_srt};
						break;
					case Kind::ShaderData:
						source = {.kind = InfoSource::Kind::Data, .words = prepared->shader_data};
						break;
					default: break;
				}
				source.stage = prepared;
				source.index = i;
				func(source);
			}
		}
	}
}

} // namespace

std::string RenderExecutor::CompareRecipes(const NotedDraw& noted, std::span<PreparedBindings* const> stages,
                                           bool& stored) const {
	const auto&                 usual   = m_recipe;
	const auto&                 ahead   = noted.ahead.recipe;
	const auto&                 stream  = *m_context.GetDrawRuns()->Stream();
	auto&                       buffers = m_context.GetBufferCache();
	static std::vector<uint8_t> bytes; // GPU thread.
	// For the log.
	const auto place = [&](vk::Buffer buffer, uint64_t offset) {
		const auto* const name = buffer == stream.Handle() ? "a draw thread's copy "
		                         : buffer == buffers.GetUtilityBuffer(MemoryUsage::Stream).Handle() ? "the stream ring "
		                                                                                            : "buffer ";
		return fmt::format("{}0x{:x}+0x{:x}", name, std::bit_cast<uint64_t>(buffer), offset);
	};
	const auto moved = [&](std::string_view kind, uint64_t address, uint64_t size, vk::Buffer buffer, uint64_t offset,
	                       vk::Buffer other, uint64_t other_offset) {
		using Work         = AheadRecipe::Range::Work;
		const auto& ranges = noted.ahead.ranges;
		const auto  end    = ranges.begin() + noted.ahead.range_count;
		const auto  found  = std::find_if(ranges.begin(), end, [&](const auto& range) { return range.address == address; });
		return fmt::format("{} 0x{:x}+0x{:x}, {}: {}, ahead {}", kind, address, size,
		                   found == end                 ? "clean or copied"
		                   : found->work == Work::Touch ? "first use in the frame"
		                                                : "to upload",
		                   place(buffer, offset), place(other, other_offset));
	};
	const auto values = [](std::string_view kind, uint64_t usual_value, uint64_t other) {
		return fmt::format("{}: 0x{:x}, ahead 0x{:x}", kind, usual_value, other);
	};
	// The first of the words that differ.
	const auto words_differ = [](std::string_view kind, std::span<const uint32_t> usual_words, const uint32_t* other) {
		for (size_t i = 0; i < usual_words.size(); ++i) {
			if (usual_words[i] != other[i]) {
				return fmt::format("{}, word {} of {}: 0x{:x}, ahead 0x{:x}", kind, i, usual_words.size(), usual_words[i], other[i]);
			}
		}
		return std::string {};
	};
	// Whether both begin at the same bytes. What the game stored after the look is no fault of either.
	const auto same_place = [&](vk::Buffer buffer, uint64_t offset, vk::Buffer other, uint64_t other_offset,
	                            uint64_t address, uint64_t size) {
		if (buffer == other && offset == other_offset) return true;
		if (other == stream.Handle()) {
			bytes.resize(size);
			if (!LibKernel::Memory::CopySparseMemory(address, bytes.data(), size)) return false;
			stored |= std::memcmp(bytes.data(), stream.CopyAt(other_offset), size) != 0;
			return true;
		}
		const bool modified = buffers.IsRegionCpuModified(address, size);
		stored |= modified;
		return modified;
	};
	if (usual.info_count != ahead.info_count) return values("number of descriptors", usual.info_count, ahead.info_count);
	// Buffers whose descriptor begins another few bytes before them than on the usual way, as they lie in another
	// buffer. The words of their stage say how many, so those have to differ by just that.
	struct OtherRest {
		const PreparedBindings* stage = nullptr;
		uint32_t                index = 0, rest = 0, range = 0;
	};
	std::vector<OtherRest> rests;
	// The words of the usual way as they have to be with the descriptors of the recipe.
	const auto expect = [&](std::span<const uint32_t> words, const PreparedBindings* stage, uint32_t first) {
		std::vector<uint32_t> all {words.begin(), words.end()};
		for (const auto& other: rests) {
			if (other.stage != stage) continue;
			const auto& layout = stage->runtime->module->info.bindings;
			const auto  shift  = other.index % 4u * 8u;
			auto&       packed = all[first + layout.memory_offset_dword + other.index / 4u];
			packed             = (packed & ~(0xffu << shift)) | other.rest << shift;
			all[first + layout.MemorySizeDword() + other.index] = other.range;
		}
		return all;
	};
	uint32_t    next = 0;
	std::string difference;
	ListSources(stages, [&](const InfoSource& source) {
		const auto& info  = usual.Infos()[next];
		const auto& other = ahead.Infos()[next++];
		if (!difference.empty()) return;
		if (source.kind == InfoSource::Kind::Image) {
			if (info.image != other.image) {
				difference = fmt::format("descriptor {}: sampler 0x{:x} view 0x{:x} layout {}, ahead 0x{:x} 0x{:x} {}", next - 1u,
				                         std::bit_cast<uint64_t>(info.image.sampler), std::bit_cast<uint64_t>(info.image.imageView),
				                         static_cast<uint32_t>(info.image.imageLayout),
				                         std::bit_cast<uint64_t>(other.image.sampler), std::bit_cast<uint64_t>(other.image.imageView),
				                         static_cast<uint32_t>(other.image.imageLayout));
			}
		} else if (source.kind == InfoSource::Kind::Words || source.kind == InfoSource::Kind::Data) {
			if (info.buffer.range != other.buffer.range || other.buffer.buffer != stream.Handle()) {
				difference = values("size of the words for a stage", info.buffer.range, other.buffer.range);
				return;
			}
			const auto* const words = reinterpret_cast<const uint32_t*>(stream.CopyAt(other.buffer.offset));
			if (source.kind == InfoSource::Kind::Data) {
				difference = words_differ("data of a stage", expect(source.words, source.stage, 0), words);
			} else if (!stored) {
				difference = words_differ("words for a stage", source.words, words);
			}
		} else if (source.size == 0 || source.address == 0) {
			if (info.buffer != other.buffer) difference = values("empty buffer", info.buffer.range, other.buffer.range);
		} else {
			const auto begin = info.buffer.offset + info.buffer.range - source.size;
			const auto there = other.buffer.offset + other.buffer.range - source.size;
			if (other.buffer.range < source.size) {
				difference = values("size of a buffer", source.size, other.buffer.range);
			} else if (!same_place(info.buffer.buffer, begin, other.buffer.buffer, there, source.address, source.size)) {
				difference = moved("range", source.address, source.size, info.buffer.buffer, begin, other.buffer.buffer, there);
			} else if (info.buffer.range != other.buffer.range) {
				rests.push_back({source.stage, source.index, static_cast<uint32_t>(other.buffer.range - source.size),
				                 static_cast<uint32_t>(other.buffer.range)});
			}
		}
	});
	if (!difference.empty()) return difference;
	if (usual.vertex_count != ahead.vertex_count) {
		return values("number of vertex buffers", usual.vertex_count, ahead.vertex_count);
	}
	for (uint32_t i = 0; i < usual.vertex_count; ++i) {
		const auto size    = usual.vertex_sizes[i];
		const auto address = noted.state.vertex_info[0].buffers[i].addr;
		if (size != ahead.vertex_sizes[i]) return values("size of a vertex buffer", size, ahead.vertex_sizes[i]);
		if (!same_place(usual.vertex_buffers[i], usual.vertex_offsets[i], ahead.vertex_buffers[i], ahead.vertex_offsets[i],
		                address, size)) {
			return moved("vertex buffer", address, size, usual.vertex_buffers[i], usual.vertex_offsets[i],
			             ahead.vertex_buffers[i], ahead.vertex_offsets[i]);
		}
	}
	const auto* indexed = std::get_if<DrawIndexArgs>(&noted.args);
	const auto& records = indexed != nullptr ? indexed->indirect : std::get<DrawAutoArgs>(noted.args).indirect;
	if (usual.index_type != ahead.index_type) {
		return values("index type", static_cast<uint32_t>(usual.index_type), static_cast<uint32_t>(ahead.index_type));
	}
	if (indexed != nullptr) {
		const auto address = reinterpret_cast<uint64_t>(indexed->index_addr);
		const auto size    = uint64_t {indexed->index_count} * (usual.index_type == vk::IndexType::eUint32 ? 4u : 2u);
		if (!same_place(usual.index_buffer, usual.index_offset, ahead.index_buffer, ahead.index_offset, address, size)) {
			return moved("index buffer", address, size, usual.index_buffer, usual.index_offset, ahead.index_buffer,
			             ahead.index_offset);
		}
	}
	if (usual.call != ahead.call) {
		return values("kind of draw", static_cast<uint32_t>(usual.call), static_cast<uint32_t>(ahead.call));
	}
	if (usual.count != ahead.count) return values("count", usual.count, ahead.count);
	if (usual.instances != ahead.instances) return values("instances", usual.instances, ahead.instances);
	if (records.address == 0) {
		if (usual.first_vertex != ahead.first_vertex) {
			return values("first vertex", static_cast<uint32_t>(usual.first_vertex), static_cast<uint32_t>(ahead.first_vertex));
		}
		if (usual.first_instance != ahead.first_instance) {
			return values("first instance", usual.first_instance, ahead.first_instance);
		}
	} else {
		if (usual.stride != ahead.stride) return values("stride", usual.stride, ahead.stride);
		if (!same_place(usual.args_buffer, usual.args_offset, ahead.args_buffer, ahead.args_offset, records.address,
		                sizeof(vk::DrawIndirectCommand))) {
			return moved("records", records.address, sizeof(vk::DrawIndirectCommand), usual.args_buffer, usual.args_offset,
			             ahead.args_buffer, ahead.args_offset);
		}
	}
	if (records.count_address != 0 && !same_place(usual.count_buffer, usual.count_offset, ahead.count_buffer, ahead.count_offset,
	                                              records.count_address, sizeof(uint32_t))) {
		return moved("count of records", records.count_address, sizeof(uint32_t), usual.count_buffer, usual.count_offset,
		             ahead.count_buffer, ahead.count_offset);
	}
	if (usual.has_push_data != ahead.has_push_data) {
		return values("has push constants", usual.has_push_data ? 1u : 0u, ahead.has_push_data ? 1u : 0u);
	}
	if (!usual.has_push_data) return {};
	std::vector<uint32_t> words {usual.push_data.dwords.begin(), usual.push_data.dwords.end()};
	for (const auto* stage: stages) {
		if (const auto& layout = stage->runtime->module->info.bindings; layout.UsesPushData()) {
			words = expect(words, stage, layout.push_data_start_dword);
		}
	}
	return words_differ("push constants", words, ahead.push_data.dwords.data());
}

// For the log: the first attachment that differs.
static std::string DescribeDifference(const RenderState& before, const RenderState& now) {
	for (size_t i = 0; i <= before.color_attachments.size(); ++i) {
		const bool  depth = i == before.color_attachments.size();
		const auto& was   = depth ? before.depth_stencil_attachment : before.color_attachments[i];
		const auto& is    = depth ? now.depth_stencil_attachment : now.color_attachments[i];
		if (was != is) {
			return fmt::format("{}: view 0x{:x} layout {} clears {}, before 0x{:x} {} {}",
			                   depth ? std::string {"depth"} : "color " + std::to_string(i), std::bit_cast<uint64_t>(is.image_view),
			                   static_cast<uint32_t>(is.image_layout), is.depth_clear || is.stencil_clear,
			                   std::bit_cast<uint64_t>(was.image_view), static_cast<uint32_t>(was.image_layout),
			                   was.depth_clear || was.stencil_clear);
		}
	}
	return fmt::format("size {}x{}x{}, before {}x{}x{}", now.width, now.height, now.num_layers, before.width, before.height,
	                   before.num_layers);
}

void RenderExecutor::CheckCount(const CommandBuffer& buffer, const DrawRenderState& state,
                                std::span<PreparedBindings* const> stages) {
	using Wrong = DrawCount::Wrong;
	auto& count = m_count;
	count.NoteMovable();
	if (count.doubt != DrawCount::Doubt::None && count.doubt != DrawCount::Doubt::DirtyRange) {
		return;
	}
	size_t      next        = 0;
	std::string what;
	const bool  other_image = std::ranges::any_of(stages, [&](const PreparedBindings* prepared) {
		return std::ranges::any_of(prepared->images, [&](const TextureBinding& image) {
			const auto found = next < count.images.size() ? count.images[next] : std::pair {ImageId {}, vk::ImageView {}};
			next++;
			if (found == std::pair {image.image_id, image.image_view}) [[likely]] return false;
			what = fmt::format("number {}: image {} view 0x{:x}, ahead {} 0x{:x}", next - 1u, image.image_id.index,
			                   std::bit_cast<uint64_t>(image.image_view), found.first.index,
			                   std::bit_cast<uint64_t>(found.second));
			return true;
		});
	});
	// Else it uploads a range, which the short way would do too and then look again.
	const bool          exact   = count.doubt == DrawCount::Doubt::None;
	auto&               buffers = m_context.GetBufferCache();
	const auto&         work    = buffers.GetWorkCounts();
	const auto          own     = ImageStamps::Own() - count.own_images;
	const auto          all     = ImageStamps::Count() - count.all_images;
	const bool          stored  = exact && work.uploads.load(std::memory_order_relaxed) != count.uploads;
	bool                changed = false; // Bytes, by the game.
	std::optional<Wrong> wrong;
	// Without a store to a table or a change of an image by another thread since the test, it has overlooked something.
	const auto&         heap      = m_context.GetImageHeap();
	const bool          heap_work = count.noted->ahead.heap && heap.Work() != count.heap_work;
	// The same attachments found again are no fault. The rest of the targets comes from the registers, which are the same.
	const bool again = m_target_changes != count.targets, same = m_pass.rendering == count.rendering;
	count.sums.targets_again += again && same ? 1u : 0u;
	if (again && !same) {
		wrong = Wrong::Targets;
		what  = DescribeDifference(count.rendering, m_pass.rendering);
	} else if (buffers.PageTableChanges() != count.table) {
		const auto range = buffers.LastTableChange();
		what = fmt::format("0x{:x}+0x{:x} {}", range.address, range.size, buffers.LastTableChangeCame() ? "came" : "went");
		// The test compared the memory map with that of the look.
		const bool mapped = LibKernel::Memory::MappingEpoch() != count.noted->tables.mappings;
		if (mapped || all > own) {
			changed = true;
			auto& excused = count.excused[static_cast<size_t>(mapped ? DrawCount::Excuse::Map : DrawCount::Excuse::Image)];
			if (excused++ < 8u) {
				Log::WriteToConsoleAndLog(fmt::format("SHORT_TEST not counted: buffer {}, after another thread changed {}\n", what,
				                                      mapped ? "the memory map" : "an image"));
			}
		} else {
			wrong = Wrong::Buffer;
		}
	} else if (other_image) {
		wrong = Wrong::OtherImage;
	} else if (heap_work && all <= own && heap.Stores() == count.heap_stores) {
		wrong = Wrong::Heap;
	} else if (own != 0 && all <= own) {
		wrong = Wrong::Image;
	} else if (exact && m_context.GetCommandScheduler().CurrentTick() != count.tick) {
		wrong = Wrong::Submission;
	} else if (own != 0 || stored || heap_work) {
		// Another thread changed an image just now, or a range that the draw thread saw clean was uploaded.
		changed = true;
	} else if (exact && buffer.OpenPass() != count.pass) {
		wrong = Wrong::Pass;
	} else if (auto difference = CompareRecipes(*count.noted, stages, changed); !difference.empty()) {
		wrong = Wrong::Recipe;
		what  = std::move(difference);
	}
	if (changed) {
		count.sums.stored++;
		count.sums.own_stored += work.own_stores.load(std::memory_order_relaxed) != count.own_stores ? 1u : 0u;
	}
	if (wrong) [[unlikely]] TellWrong(*wrong, what, state);
}

void RenderExecutor::TellWrong(DrawCount::Wrong wrong, const std::string& what, const DrawRenderState& state) {
	const auto kind = static_cast<size_t>(wrong);
	m_count.wrong[kind]++;
	static std::array<uint32_t, DrawCount::Wrongs> told {}; // GPU thread. So many of each kind.
	if (told[kind]++ < 16u) {
		const auto image = wrong == DrawCount::Wrong::Image
		                       ? " " + m_context.GetTextureCache().Describe(ImageId {ImageStamps::LastOwn()})
		                       : std::string {};
		Log::WriteToConsoleAndLog(fmt::format(
		    "SHORT_TEST wrong: {}{}{}{}, vertex shader {:016x}, pixel shader {:016x}\n", WrongNames[kind],
		    what.empty() ? "" : ", ", what, image,
		    state.vertex_info[0].stage.module->info.shader_hash,
		    state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0u));
	}
}

} // namespace Libs::Graphics
