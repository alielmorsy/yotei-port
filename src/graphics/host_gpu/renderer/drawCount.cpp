#include "graphics/host_gpu/renderer/drawCount.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/drawRuns.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <fmt/format.h>
#include <mutex>
#include <optional>
#include <span>
#include <string>

namespace Libs::Graphics {

static constexpr std::array<const char*, DrawCount::Doubts> DoubtNames {
    "nothing to do",        "not noted",         "not prepared",         "not looked at in time",
    "store to come",        "memory or shader map", "buffer not known",  "buffer came or went",
    "new write of the card", "image not known",  "image not settled",    "image changed",
    "color metadata",       "other targets",     "pass ended",           "target changed",
    "range to upload",      "table words"};
static constexpr std::array<const char*, DrawCount::Wrongs> WrongNames {
    "a new buffer", "another image bound", "an image changed", "a submission", "another pass"};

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
	const auto ms = [&](uint64_t ns) { return static_cast<double>(ns) / 1e6 / frames; };
	std::fprintf(out, "\n    DRAW_THREADS, %zu together, ms per frame: working %.2f, waiting awake %.2f, asleep %.2f\n",
	             times.threads, ms(times.working), ms(times.awake), ms(times.asleep));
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

DrawCount::Doubt RenderExecutor::ShortTest(const CommandBuffer& buffer, const NotedDraw* noted) const {
	using Doubt = DrawCount::Doubt;
	if (noted == nullptr) return Doubt::NotNoted;
	if (!noted->ready) return Doubt::NotPrepared;
	const auto& look  = noted->look;
	const auto& state = noted->state;
	if (!look.done) return Doubt::NotLookedAt;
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
	if (!look.images_known) return Doubt::ImageUnknown;
	if (!look.images_settled) return Doubt::ImageUnsettled;
	auto&      scheduler     = m_context.GetCommandScheduler();
	const auto changed_since = [](ImageId id, uint64_t number) { return id && ImageStamps::At(id.index) > number; };
	auto       doubt         = Doubt::None;
	ForEachLookedUp(state, [&](const PreparedBindings& found) {
		if (std::ranges::any_of(found.images, [&](const TextureBinding& image) {
			    return changed_since(image.image_id, look.images);
		    })) {
			doubt = Doubt::ImageChanged;
		} else if (doubt == Doubt::None && found.images_has_clear_keys &&
		           (found.images_window != buffers.DrawWindow() || found.images_tick != scheduler.CurrentTick())) {
			doubt = Doubt::ImageWindow;
		}
	});
	if (doubt != Doubt::None) return doubt;
	const auto colors = std::span {m_targets.colors, m_targets.color_count};
	if (!SameTargetRegisters(buffer.GetRegisters(), state.mrt_mask) ||
	    // The view of such a target goes by the blending too, see SelectPackedUnormViews.
	    (noted->context_number != m_draw_context && std::ranges::any_of(colors, [](const RenderColorInfo& color) {
		     return color.desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm;
	     }))) {
		return Doubt::Targets;
	}
	if (!m_count.held || m_pass.number == 0 || m_pass.number != buffer.OpenPass()) return Doubt::PassEnded;
	const auto target_changed = [&](ImageId id, const ResolveStamp& stamp) {
		return changed_since(id, m_count.before) ||
		       (id && stamp.clear_keys &&
		        (stamp.window != buffers.DrawWindow() || stamp.tick != scheduler.DrawTick()));
	};
	if (std::ranges::any_of(colors, [&](const RenderColorInfo& color) {
		    return target_changed(color.image_id, color.desc.stamp);
	    }) ||
	    target_changed(m_targets.depth.image_id, m_targets.depth.desc.stamp) ||
	    changed_since(m_count.plane, m_count.before)) {
		return Doubt::TargetChanged;
	}
	return look.dirty_ranges != 0 ? Doubt::DirtyRange : Doubt::None;
}

void RenderExecutor::BeginCount(const CommandBuffer& buffer, const NotedDraw* noted) {
	auto& count = m_count;
	count.doubt = ShortTest(buffer, noted);
	count.moved = false;
	if (count.doubt != DrawCount::Doubt::None) {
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
}

void RenderExecutor::CheckCount(const CommandBuffer& buffer, const DrawRenderState& state,
                                std::span<PreparedBindings* const> stages) {
	using Wrong = DrawCount::Wrong;
	auto& count = m_count;
	count.moved = true;
	count.sums.movable++;
	count.sums.doubts[static_cast<size_t>(count.doubt)]++;
	if (count.doubt != DrawCount::Doubt::None) {
		count.EndRow();
		return;
	}
	count.row++;
	size_t     next        = 0;
	const bool other_image = std::ranges::any_of(stages, [&](const PreparedBindings* prepared) {
		return std::ranges::any_of(prepared->images, [&](const TextureBinding& image) {
			return next == count.images.size() ||
			       count.images[next++] != std::pair {image.image_id, image.image_view};
		});
	});
	auto&               buffers = m_context.GetBufferCache();
	const auto&         work    = buffers.GetWorkCounts();
	const auto          own     = ImageStamps::Own() - count.own_images;
	const auto          all     = ImageStamps::Count() - count.all_images;
	const bool          stored  = work.uploads.load(std::memory_order_relaxed) != count.uploads;
	std::optional<Wrong> wrong;
	if (buffers.PageTableChanges() != count.table) {
		wrong = Wrong::Buffer;
	} else if (other_image) {
		wrong = Wrong::OtherImage;
	} else if (own != 0 && all <= own) {
		wrong = Wrong::Image;
	} else if (m_context.GetCommandScheduler().CurrentTick() != count.tick) {
		wrong = Wrong::Submission;
	} else if (own != 0 || stored) {
		// Another thread changed an image just now, or a range that the draw thread saw clean was uploaded.
		count.sums.stored++;
		count.sums.own_stored += work.own_stores.load(std::memory_order_relaxed) != count.own_stores ? 1u : 0u;
	} else if (buffer.OpenPass() != count.pass) {
		wrong = Wrong::Pass;
	}
	if (!wrong) [[likely]] {
		return;
	}
	count.wrong[static_cast<size_t>(*wrong)]++;
	static uint32_t told = 0; // GPU thread.
	if (told++ < 16u) {
		const auto image = *wrong == Wrong::Image
		                       ? " " + m_context.GetTextureCache().Describe(ImageId {ImageStamps::LastOwn()})
		                       : std::string {};
		Log::WriteToConsoleAndLog(fmt::format(
		    "SHORT_TEST wrong: {}{}, vertex shader {:016x}, pixel shader {:016x}\n",
		    WrongNames[static_cast<size_t>(*wrong)], image, state.vertex_info[0].stage.module->info.shader_hash,
		    state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0u));
	}
}

void RenderExecutor::EndCount() {
	auto& count = m_count;
	if (!count.moved) {
		count.sums.stay++;
		count.EndRow();
	}
	auto&       cache = m_context.GetTextureCache();
	const auto& depth = m_targets.depth;
	count.before      = ImageStamps::Count(); // First: a change meanwhile has to show.
	count.plane       = {};
	std::scoped_lock lock {cache.m_lock};
	count.held = m_pass.number != 0 && !depth.depth_clear_enable && !depth.stencil_clear_enable &&
	             !depth.load_clear_aspects && TargetsHold(count.plane);
}

} // namespace Libs::Graphics
