#include "common/assert.h"
#include "common/common.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/chunkTrace.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <format>
#include <functional>
#include <span>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
namespace Libs::Graphics {

CommandBuffer::CommandBuffer(CommandScheduler& scheduler)
    : m_context(scheduler.Context()), m_graphics(scheduler.Graphics()) {}

void CommandBuffer::Begin() {
	EXIT_IF(m_rendering || IsInvalid());
	auto buffer = Handle();

	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;

	auto result = buffer.begin(&begin_info);

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

int ComputeOverlapLevel() {
	static const int level = [] {
		const auto* value = std::getenv("KYTY_COMPUTE_OVERLAP");
		return value == nullptr ? 2 : std::clamp(std::atoi(value), 0, 2);
	}();
	return level;
}

template <typename Ranges>
static bool AnyMeet(const Ranges& earlier, const RangeList& later) {
	bool found = false;
	if (!earlier.Empty()) {
		later.ForEach([&](uint64_t begin, uint64_t end) {
			found = found || earlier.Intersects(begin, end - begin);
		});
	}
	return found;
}

static bool AnyMeet(const std::vector<ImageId>& some, const std::vector<ImageId>& others) {
	return std::ranges::find_first_of(some, others) != some.end();
}

template <typename Ranges>
std::optional<PerfDiag::ComputeBarrier>
ComputeAccesses<Ranges>::Conflict(const ComputeAccesses<RangeList>& other) const {
	const auto ranges = [](const Ranges& earlier, const RangeList& later) { return AnyMeet(earlier, later); };
	const auto images = [](const auto& some, const auto& others) { return AnyMeet(some, others); };
	if (ranges(writes, other.writes) || ranges(writes, other.reads) || ranges(reads, other.writes) ||
	    images(images_written, other.images_written) || images(images_written, other.images_read) ||
	    images(other.images_written, images_read) || (any_image && !other.images_written.empty()) ||
	    (other.any_image && !images_written.empty())) {
		return PerfDiag::ComputeBarrier::Access;
	}
	if ((!address_readers.empty() && !other.writes.Empty()) ||
	    (!other.address_readers.empty() && !writes.Empty())) {
		return PerfDiag::ComputeBarrier::Address;
	}
	if (gds && other.gds) {
		return PerfDiag::ComputeBarrier::Gds;
	}
	return std::nullopt;
}

template <typename Ranges>
PerfDiag::SoftOrder ComputeAccesses<Ranges>::SoftConflict(const ComputeAccesses<RangeList>& other) const {
	using Why = PerfDiag::SoftOrder;
	if (AnyMeet(writes, other.writes) || AnyMeet(writes, other.reads) || AnyMeet(reads, other.writes)) {
		return Why::Bytes;
	}
	const auto writes_too = [&](ImageId id) { return std::ranges::find(other.images_written, id) != other.images_written.end(); };
	if (AnyMeet(images_only_read, other.images_written) || AnyMeet(other.images_only_read, images_written) ||
	    std::ranges::any_of(other.images_read, [&](ImageId id) {
		    return !writes_too(id) && std::ranges::find(images_written, id) != images_written.end();
	    })) {
		return Why::Images;
	}
	if ((any_image && !other.images_written.empty()) || (other.any_image && !images_written.empty())) {
		return Why::Heap;
	}
	// What is written to an image does not get to those bytes before a copy, which ends the group.
	if ((!address_readers.empty() && !other.writes.Empty()) || (!other.address_readers.empty() && !writes.Empty())) {
		return Why::Address;
	}
	return gds && other.gds ? Why::Gds : Why::None;
}

template <typename Ranges>
void ComputeAccesses<Ranges>::NoteOnlyRead(const ComputeAccesses<RangeList>& other) {
	for (const auto id: other.images_read) {
		if (std::ranges::find(other.images_written, id) == other.images_written.end()) images_only_read.push_back(id);
	}
}

template <typename Ranges>
template <typename Other>
void ComputeAccesses<Ranges>::Merge(const ComputeAccesses<Other>& other) {
	other.reads.ForEach([&](uint64_t begin, uint64_t end) { reads.Add(begin, end - begin); });
	other.writes.ForEach([&](uint64_t begin, uint64_t end) { writes.Add(begin, end - begin); });
	images_read.insert(images_read.end(), other.images_read.begin(), other.images_read.end());
	images_written.insert(images_written.end(), other.images_written.begin(),
	                      other.images_written.end());
	images_only_read.insert(images_only_read.end(), other.images_only_read.begin(), other.images_only_read.end());
	address_readers.insert(address_readers.end(), other.address_readers.begin(),
	                       other.address_readers.end());
	any_image |= other.any_image;
	gds |= other.gds;
}

template struct ComputeAccesses<RangeList>;
template struct ComputeAccesses<RangeSet>;
template void ComputeAccesses<RangeList>::Merge(const ComputeAccesses<RangeList>&);
template void ComputeAccesses<RangeSet>::Merge(const ComputeAccesses<RangeList>&);
template void ComputeAccesses<RangeSet>::Merge(const ComputeAccesses<RangeSet>&);

// For the list of KYTY_DISPATCH_ORDER=2.
static uint32_t WhatMeets(const ComputeAccess& earlier, const ComputeAccess& later) {
	using namespace DispatchOrder;
	const auto bit = [](bool found, Meets what) { return found ? static_cast<uint32_t>(what) : 0u; };
	return bit(AnyMeet(earlier.writes, later.writes), BytesWritten) |
	       bit(AnyMeet(earlier.writes, later.reads), BytesReadAfter) |
	       bit(AnyMeet(earlier.reads, later.writes), BytesWrittenAfter) |
	       bit(AnyMeet(earlier.images_written, later.images_written), ImagesWritten) |
	       bit(AnyMeet(earlier.images_written, later.images_read), ImagesReadAfter) |
	       bit(AnyMeet(earlier.images_read, later.images_written), ImagesWrittenAfter) |
	       bit(earlier.any_image || later.any_image, AnyImage) |
	       bit(!earlier.address_readers.empty() || !later.address_readers.empty(), AddressReads) |
	       bit(earlier.gds && later.gds, Gds);
}

void DispatchOrder::Print(std::FILE* out, double frames) {
	auto& stats = PerfDiag::GetStats();
	if (s_mode != 2) {
		std::fprintf(out, "  DISPATCH_ORDER %s, per frame: overlapped behind PFP_SYNC_ME or an indirect one %.1f | kept apart for",
		             s_on ? "on" : "off", stats.soft_overlaps.exchange(0) / frames);
		for (size_t i = 1; i < stats.soft_barriers.size(); ++i) {
			std::fprintf(out, " %s %.1f", PerfDiag::kSoftOrderNames[i], stats.soft_barriers[i].exchange(0) / frames);
		}
		std::fputc('\n', out);
		return;
	}
	std::vector<std::pair<Pair, uint32_t>> pairs(g_pairs.begin(), g_pairs.end());
	g_pairs.clear();
	std::ranges::stable_sort(pairs, std::greater {}, &std::pair<Pair, uint32_t>::second);
	double overlap = 0.0;
	for (const auto& [pair, count]: pairs) overlap += pair.overlaps ? count / frames : 0.0;
	std::fprintf(out, "  DISPATCH_ORDER pairs per frame that only PFP_SYNC_ME or an indirect dispatch parts: %zu kinds, "
	             "%.1f would overlap\n", pairs.size(), overlap);
	static constexpr std::array<const char*, 9> names {
	    "bytes written by both", "bytes read after the write", "bytes written after the read", "images written by both",
	    "images read after the write", "images written after the read", "an image heap", "reads by address", "GDS"};
	constexpr size_t Most = 80;
	for (const auto& [pair, count]: std::span(pairs).first(std::min(pairs.size(), Most))) {
		std::fprintf(out, "    %016llx then %016llx x%.2f, %s: %s%s%s, known:", static_cast<unsigned long long>(pair.before),
		             static_cast<unsigned long long>(pair.after), count / frames,
		             pair.sync_me ? "PFP_SYNC_ME" : "indirect", pair.overlaps ? "would overlap" : "stay apart for ",
		             pair.overlaps ? "" : pair.kept == PerfDiag::SoftOrder::None ? "another dispatch" : PerfDiag::kSoftOrderNames[static_cast<size_t>(pair.kept)],
		             pair.image_barrier ? " (an image barrier is between)" : "");
		for (size_t i = 0; i < names.size(); ++i) {
			if ((pair.meets & 1u << i) != 0) std::fprintf(out, " [%s]", names[i]);
		}
		std::fputs(pair.meets == 0 ? " nothing in common\n" : "\n", out);
	}
	if (pairs.size() > Most) std::fprintf(out, "    and %zu more kinds\n", pairs.size() - Most);
}

void CommandBuffer::FlushCompute(PerfDiag::ComputeBarrier cause) const {
	ShaderAccessBarrier(m_buffer, vk::PipelineStageFlagBits::eComputeShader, m_compute_writes);
	EndComputeGroup(cause);
}

vk::CommandBuffer CommandBuffer::SyncAll(PerfDiag::ComputeBarrier cause) const {
	EXIT_IF(m_rendering);
	const vk::MemoryBarrier barrier {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	    .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
	m_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                         vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlags {}, 1,
	                         &barrier, 0, nullptr, 0, nullptr);
	if (m_compute_pending) {
		EndComputeGroup(cause);
		PerfDiag::GetStats().compute_joint_barriers.fetch_add(1, std::memory_order_relaxed);
	}
	m_synced       = true;
	m_bda_followed = true;
	m_touched      = true;
	return m_buffer;
}

void CommandBuffer::EndComputeGroup(PerfDiag::ComputeBarrier cause) const {
	GpuTimer::NoteBarrier(cause);
	if (PerfDiag::g_enabled) {
		for (const auto* readers: {&m_compute_group.Earlier().address_readers,
		                           &m_compute_group.Before().address_readers,
		                           &m_compute_group.Current().address_readers}) {
			for (const auto shader: *readers) {
				PerfDiag::GetWriteHistory().address_readers[shader].barriers[static_cast<size_t>(cause)]++;
			}
		}
	}
	m_compute_pending = false;
	m_compute_writes  = false;
	m_compute_lds     = false;
	m_compute_group.Clear();
	m_wished.clear();
	PerfDiag::GetStats().compute_barriers[static_cast<size_t>(cause)].fetch_add(
	    1, std::memory_order_relaxed);
}

std::optional<PerfDiag::ComputeBarrier>
CommandBuffer::ComputeBarrierCause(const ComputeAccess* access, bool storage_writes) const {
	if (access == nullptr) {
		return PerfDiag::ComputeBarrier::Alone;
	}
	// The deferred barrier orders only dispatches. m_synced tells whether anything else still
	// needs the full barrier a writer takes.
	if (storage_writes && !m_synced) {
		return PerfDiag::ComputeBarrier::Writer;
	}
	return m_compute_group.Conflict(*access, m_context.GetBufferCache().DrawWindow(), OrderWindow());
}

uint64_t CommandBuffer::OrderWindow() const {
	const auto& cache = m_context.GetBufferCache();
	return DispatchOrder::s_on ? cache.OrderWindow() : cache.DrawWindow();
}

bool CommandBuffer::NotePairs(const ComputeAccess* access, bool storage_writes) const {
	using Kept = PerfDiag::SoftOrder;
	if (access == nullptr) {
		return false; // Its accesses are not known.
	}
	const auto window = m_context.GetBufferCache().DrawWindow(), order = m_context.GetBufferCache().OrderWindow();
	const auto is_soft = [&](const Wished& earlier) {
		return earlier.order == order && (earlier.window != window || earlier.piece != m_piece);
	};
	bool overlaps = !storage_writes || m_synced || m_only_indirect;
	for (const auto& earlier: m_wished) {
		if (!overlaps) break;
		overlaps = is_soft(earlier) ? earlier.access.SoftConflict(*access) == Kept::None
		                            : earlier.order == order || !earlier.access.Conflict(*access);
	}
	const auto image_barriers = PerfDiag::GetStats().image_barriers.load(std::memory_order_relaxed);
	for (const auto& earlier: m_wished) {
		if (!is_soft(earlier)) continue;
		DispatchOrder::g_pairs[{.before        = earlier.access.shader,
		                        .after         = access->shader,
		                        .sync_me       = earlier.window != window,
		                        .overlaps      = overlaps,
		                        .image_barrier = earlier.image_barriers != image_barriers,
		                        .kept          = earlier.access.SoftConflict(*access),
		                        .meets         = WhatMeets(earlier.access, *access)}]++;
	}
	return overlaps;
}

// For the list of groups: what an earlier dispatch wrote or read of the bytes and images of this one.
static void DescribeConflict(const ComputeAccesses<RangeSet>& earlier, const ComputeAccess& access) {
	const auto ranges = [](const char* name, const RangeSet& before, const RangeList& now) {
		now.ForEach([&](uint64_t begin, uint64_t end) {
			before.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
				GpuTimer::Describe(std::format(" {}:{:x}+{:x}", name, first, last - first));
			});
		});
	};
	ranges("ww", earlier.writes, access.writes);
	ranges("wr", earlier.writes, access.reads);
	ranges("rw", earlier.reads, access.writes);
	const auto images = [](const char* name, const std::vector<ImageId>& before,
	                       const std::vector<ImageId>& now) {
		for (const auto id: now) {
			if (std::ranges::find(before, id) != before.end()) {
				GpuTimer::Describe(std::format(" {}:i{}", name, id.index));
			}
		}
	};
	images("ww", earlier.images_written, access.images_written);
	images("wr", earlier.images_written, access.images_read);
	images("rw", earlier.images_read, access.images_written);
	if ((earlier.any_image && !access.images_written.empty()) ||
	    (access.any_image && !earlier.images_written.empty())) {
		GpuTimer::Describe(" heap");
	}
}

void CommandBuffer::BeginCompute(const ComputeAccess* access, bool storage_writes,
                                 bool joins) const {
	const auto count = [](PerfDiag::Counter& counter) {
		counter.fetch_add(1, std::memory_order_relaxed);
	};
	auto& stats = PerfDiag::GetStats();
	count(stats.compute_dispatches);
	if (m_compute_group.Window() == m_context.GetBufferCache().DrawWindow()) {
		count(stats.compute_unordered);
	}
	const bool overlapped = m_compute_pending && joins;
	if (!m_wished.empty() && !NotePairs(access, storage_writes)) [[unlikely]] {
		m_wished.clear();
	}
	if (PerfDiag::g_enabled && access != nullptr) {
		for (const auto shader: access->address_readers) {
			auto& reader = PerfDiag::GetWriteHistory().address_readers[shader];
			reader.count++;
			reader.overlapped += overlapped ? 1 : 0;
		}
	}
	if (overlapped) [[likely]] {
		count(stats.compute_overlaps);
		if (m_compute_group.HasBefore()) [[unlikely]] count(stats.soft_overlaps);
		// shortcut: one in 128 counts for all, as the number is only printed; count all to tell
		// single dispatches apart.
		static uint32_t overlaps = 0; // GPU thread.
		if (PerfDiag::g_enabled && ++overlaps % 128u == 0) [[unlikely]] {
			if (m_compute_group.Current().Conflict(*access)) {
				stats.compute_guest_overlaps.fetch_add(128, std::memory_order_relaxed);
			}
			const auto& earlier = m_compute_group.Earlier();
			if ((!earlier.address_readers.empty() && !access->images_written.empty()) ||
			    (!access->address_readers.empty() && !earlier.images_written.empty())) {
				stats.compute_address_overlaps.fetch_add(128, std::memory_order_relaxed);
			}
		}
		return;
	}
	if (m_compute_pending) {
		if (GpuTimer::TimesGroups() && access != nullptr) [[unlikely]] {
			DescribeConflict(m_compute_group.Earlier(), *access);
			if (m_compute_group.HasBefore()) DescribeConflict(m_compute_group.Before(), *access);
		}
		if (m_compute_group.HasBefore() && access != nullptr && !m_compute_group.Earlier().Conflict(*access))
		    [[unlikely]] {
			const auto why = m_compute_group.Before().SoftConflict(*access);
			if (why != PerfDiag::SoftOrder::None) count(stats.soft_barriers[static_cast<size_t>(why)]);
		}
		// With 1 this barrier would not be there, if any of them is left.
		auto wished = std::move(m_wished);
		FlushCompute(*ComputeBarrierCause(access, storage_writes));
		m_wished = std::move(wished);
	}
	if (storage_writes && !m_synced) {
		// Preserves read-before-write ordering against draws, copies and indirect arguments.
		ShaderWriteHazardBarrier(m_buffer, vk::PipelineStageFlagBits::eComputeShader);
		count(stats.compute_write_barriers);
		m_synced = true;
	}
}

void CommandBuffer::EndCompute(const ComputeAccess* access, bool writes_memory,
                               bool indirect) const {
	m_compute_pending = true;
	m_compute_writes |= writes_memory;
	// The deferred barrier's source is the compute stage, not the argument read. But the source of a barrier takes
	// in the stages before it as well, and the arguments are among the reads of the access. So with DispatchOrder a
	// later writer of them waits for that barrier, and no other one has to.
	const bool softens = indirect && DispatchOrder::s_on;
	if (indirect && !softens) {
		m_only_indirect = m_synced || m_only_indirect;
		m_synced        = false;
	}
	if (access == nullptr) {
		FlushCompute(PerfDiag::ComputeBarrier::Alone);
		return;
	}
	const auto& cache = m_context.GetBufferCache();
	m_compute_group.Add(*access, cache.DrawWindow(), OrderWindow());
	if (softens) m_compute_group.Soften();
	if (DispatchOrder::s_mode == 2) [[unlikely]] {
		m_wished.push_back({*access, cache.DrawWindow(), cache.OrderWindow(), m_piece,
		                    PerfDiag::GetStats().image_barriers.load(std::memory_order_relaxed)});
		m_wished.back().access.NoteOnlyRead(*access);
		m_piece += indirect ? 1u : 0u;
	}
}

void CommandBuffer::PrepareComputeBda() const {
	auto&      cache  = m_context.GetBufferCache();
	auto&      stats  = PerfDiag::GetStats();
	const auto window = cache.DrawWindow();
	const auto tick   = m_context.GetCommandScheduler().BdaTick();
	if (m_bda_window == window && m_bda_tick == tick && m_bda_table == cache.PageTableChanges() &&
	    m_bda_release == cache.TakenRelease()) [[likely]] {
		if (!m_bda_followed || g_keep_bda_window == 1) [[likely]] {
			stats.compute_bda_reused.fetch_add(1, std::memory_order_relaxed);
			stats.compute_bda_kept.fetch_add(m_bda_followed ? 1 : 0, std::memory_order_relaxed);
			return;
		}
		if (g_keep_bda_window == 2) [[unlikely]] {
			stats.compute_bda_kept.fetch_add(1, std::memory_order_relaxed);
			stats.compute_bda_late.fetch_add(cache.HasQueuedBdaSync() ? 1 : 0, std::memory_order_relaxed);
		}
	}
	m_context.PrepareBda();
	m_bda_window   = window;
	m_bda_tick     = m_context.GetCommandScheduler().BdaTick();
	m_bda_table    = cache.PageTableChanges();
	m_bda_release  = cache.TakenRelease();
	m_bda_followed = false;
}

void CommandBuffer::End() const {
	EndRendering();
	auto buffer = Handle(PerfDiag::ComputeBarrier::Submit);

	auto result = buffer.end();

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::BeginPass(vk::CommandBuffer buffer, const RenderState& state, vk::RenderingFlags flags) {
	std::array<vk::RenderingAttachmentInfo, RENDER_COLOR_ATTACHMENTS_MAX> colors {};
	for (uint32_t i = 0; i < state.num_color_attachments; i++) {
		const auto& attachment = state.color_attachments[i];
		colors[i].imageView    = attachment.image_view;
		colors[i].imageLayout  = attachment.image_layout;
		colors[i].loadOp       = vk::AttachmentLoadOp::eLoad;
		colors[i].storeOp      = vk::AttachmentStoreOp::eStore;
	}

	const auto&                 depth_stencil = state.depth_stencil_attachment;
	vk::RenderingAttachmentInfo depth {};
	depth.imageView   = depth_stencil.image_view;
	depth.imageLayout = depth_stencil.image_layout;
	depth.loadOp =
	    depth_stencil.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	depth.storeOp                       = vk::AttachmentStoreOp::eStore;
	depth.clearValue.depthStencil.depth = std::bit_cast<float>(depth_stencil.clear_value[0]);

	vk::RenderingAttachmentInfo stencil {};
	stencil.imageView   = depth_stencil.image_view;
	stencil.imageLayout = depth_stencil.image_layout;
	stencil.loadOp =
	    depth_stencil.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	stencil.storeOp                         = vk::AttachmentStoreOp::eStore;
	stencil.clearValue.depthStencil.stencil = depth_stencil.clear_value[1];

	vk::RenderingInfo rendering {};
	rendering.flags                = flags;
	rendering.renderArea.extent    = {state.width, state.height};
	rendering.layerCount           = state.num_layers;
	rendering.colorAttachmentCount = state.num_color_attachments;
	rendering.pColorAttachments    = colors.data();
	rendering.pDepthAttachment     = depth_stencil.has_depth ? &depth : nullptr;
	rendering.pStencilAttachment   = depth_stencil.has_stencil ? &stencil : nullptr;
	buffer.beginRendering(rendering);
}

void CommandBuffer::BeginRendering(const RenderState& state, Pieces pieces) const {
	EXIT_IF(pieces == Pieces::Secondary && !m_graphics.maintenance7_enabled);
	const bool same = m_rendering && m_render_state == state;
	if (same && (m_pieces == pieces || pieces == Pieces::None)) {
		return;
	}
	EndRendering();
	if (same) [[unlikely]] {
		// Nothing else orders the loads of the targets after their stores just before.
		(void)SyncAll(PerfDiag::ComputeBarrier::Command);
	}
	vk::RenderingFlags flags {};
	if (pieces == Pieces::Secondary) [[unlikely]] {
		flags = vk::RenderingFlagBits::eContentsSecondaryCommandBuffers |
		        vk::RenderingFlagBits::eContentsInlineKHR;
	} else if (pieces == Pieces::Primary) [[unlikely]] {
		flags = vk::RenderingFlagBits::eSuspending;
	}
	BeginPass(Handle(), state, flags);
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::BeginPass(state);
	}
	m_render_state = state;
	// The open pass holds the cleared contents, so a later clear begins a new pass.
	m_render_state.depth_stencil_attachment.depth_clear   = false;
	m_render_state.depth_stencil_attachment.stencil_clear = false;
	m_depth_cleared                                       = state.depth_stencil_attachment.depth_clear;
	m_stencil_cleared                                     = state.depth_stencil_attachment.stencil_clear;
	m_rendering                                           = true;
	m_pieces                                              = pieces;
	m_pass                                                = ++s_passes;
}

RenderState CommandBuffer::PassState() const {
	auto state                                   = m_render_state;
	state.depth_stencil_attachment.depth_clear   = m_depth_cleared;
	state.depth_stencil_attachment.stencil_clear = m_stencil_cleared;
	return state;
}

void CommandBuffer::EndRendering() const {
	if (!m_rendering) {
		return;
	}
	Handle().endRendering();
	m_rendering = false;
	if (m_pieces == Pieces::Primary) [[unlikely]] {
		// That only suspended the pass. A part that does not suspend it again ends it.
		BeginPass(m_buffer, PassState(), vk::RenderingFlagBits::eResuming);
		m_buffer.endRendering();
	}
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::EndPass();
	}
}

} // namespace Libs::Graphics
