#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_

#include "common/alignment.h"
#include "common/assert.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/image/imageStamps.h"
#include "graphics/host_gpu/renderer/leaveOut.h"

#include <algorithm>
#include <atomic>
#include <compare>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <string>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;
class TileManager;
struct ImageTestAccess;

using ImageId = Common::SlotId;

struct CachedImageView {
	ImageViewInfo info;
	vk::ImageView view = nullptr;
};

struct ImageUsage {
	bool render_target = false;
	bool video_out     = false;
};

struct ImageBinding {
	vk::ImageLayout  attachment_layout = vk::ImageLayout::eUndefined;
	vk::AccessFlags2 attachment_access;
	bool             is_bound      = false;
	bool             is_target     = false;
	bool             needs_rebind  = false;
	bool             force_general = false;
	bool             shader_write  = false;
};

class Image final {
public:
	// native: an image that fits info already, instead of a new one. Its older uses stay in its state.
	// shared: a new one gets GraphicContext::image_families.
	Image(GraphicContext& graphics, CommandScheduler& scheduler, const ImageInfo& info,
	      VulkanImage native = {}, bool shared = false);
	~Image();
	KYTY_CLASS_NO_COPY(Image);

	[[nodiscard]] vk::ImageView FindView(const ImageViewInfo& view_info);
	using Barriers = std::vector<vk::ImageMemoryBarrier2>;
	// by_dispatch: for a guest dispatch. Two of them that write the image alike get no barrier here:
	// where the guest orders them, the barrier between the dispatches covers images too.
	[[nodiscard]] Barriers GetBarriers(vk::ImageLayout                      destination_layout,
	                                   vk::AccessFlags2                     destination_access,
	                                   vk::PipelineStageFlags2              destination_stage,
	                                   std::optional<ImageSubresourceRange> range,
	                                   bool by_dispatch = false);
	void Transit(vk::ImageLayout destination_layout, vk::AccessFlags2 destination_access,
	             std::optional<ImageSubresourceRange> range, vk::CommandBuffer command_buffer);
	void Upload(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	            uint64_t size);
	void Download(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	              uint64_t size);
	void CopyImage(Image& source);
	void Resolve(Image& source, const ImageSubresourceRange& source_range,
	             const ImageSubresourceRange& destination_range);
	void CopyImageWithBuffer(Image& source, Buffer& buffer, TileManager& tiler);
	void CopyMip(Image& source, uint32_t mip, uint32_t layer);
	// A native image of the same kind with other memory, or one without a handle if there is none to have.
	[[nodiscard]] VulkanImage                MakeTwin();
	// Copies all levels, layers and aspects to the twin, which takes the place of the native image. Gives that one
	// and its views, which the commands recorded so far may use.
	std::pair<VulkanImage, std::vector<vk::ImageView>> MoveTo(VulkanImage&& twin);

	// The guest bytes of a buffer-modified image while they are those of one fill: value over and over
	// or, with head_bytes, only that much of it at the start of each 256-byte block, as DCC stores a
	// block of one color.
	struct Fill {
		uint64_t value      = 0;
		uint64_t epoch      = 0; // See TextureCache::ForgetImageFills.
		uint32_t head_bytes = 0;
	};
	void                                     NoteFill(const Fill& fill) noexcept { m_fill = fill; }
	void                                     ForgetFill() noexcept { m_fill.reset(); }
	[[nodiscard]] const std::optional<Fill>& KnownFill() const noexcept { return m_fill; }

	void MarkCpuDirty() {
		m_fill.reset();
		m_cpu_dirty       = true;
		m_maybe_cpu_dirty = false;
		HeapChanged();
	}

	[[nodiscard]] bool IsCpuDirty() const { return m_cpu_dirty || m_maybe_cpu_dirty; }
	[[nodiscard]] bool IsDefinitelyCpuDirty() const { return m_cpu_dirty; }
	[[nodiscard]] bool IsMaybeCpuDirty() const { return m_maybe_cpu_dirty; }
	void               MarkMaybeCpuDirty() {
		m_fill.reset();
		if (!IsCpuDirty()) {
			m_maybe_cpu_hash  = HashGuestEdges();
			m_maybe_cpu_dirty = true;
			HeapChanged();
		}
	}
	void ResolveMaybeCpuHash(uint64_t hash) {
		m_maybe_cpu_dirty = false;
		m_cpu_dirty       = hash != m_maybe_cpu_hash;
	}

	// Starts over as a new image of the same native layout. Its contents are the caller's concern.
	void Reuse(const ImageInfo& next) {
		info                 = next;
		usage                = {};
		binding.needs_rebind = false;
		depth_id             = {};
		stencil_subresources = {0, next.resources.levels, 0, next.resources.layers};
		block_alias          = false;
		stale                = {};
		head_hash            = 0;
		tail_hash            = 0;
		m_cpu_dirty          = next.metadata.compression == VideoOutCompression::Uncompressed;
		m_maybe_cpu_dirty    = false;
		m_gpu_modified       = false;
		gpu_written          = false;
		alias_parked         = false;
		drawn                = {};
		cleared              = {};
		depth_only           = {};
		m_buffer_modified    = false;
		m_filled             = false;
		m_fill.reset();
	}

	void RefreshComplete() {
		m_cpu_dirty       = false;
		m_maybe_cpu_dirty = false;
		m_filled          = true;
		missed_write      = false;
	}
	// Whether it held contents before, for the diagnostics.
	[[nodiscard]] bool WasFilled() const noexcept { return m_filled; }

	[[nodiscard]] bool IsGpuModified() const noexcept { return m_gpu_modified; }
	void               MarkGpuModified() noexcept {
		gpu_written = true;
		if (!std::exchange(m_gpu_modified, true)) {
			Changed();
		}
	}
	void               ClearGpuModified() noexcept {
		if (std::exchange(m_gpu_modified, false)) {
			Changed();
		}
	}

	[[nodiscard]] bool IsBufferModified() const noexcept { return m_buffer_modified; }
	void               MarkBufferModified() noexcept {
		m_buffer_modified = true;
		m_fill.reset();
		stale             = {};
		HeapChanged();
	}
	// As above, but the image still holds the guest bytes outside range.
	void MarkBufferModified(GuestRange range) noexcept {
		const bool clean = !IsBufferModified() && !IsCpuDirty();
		const auto known = stale;
		MarkBufferModified();
		if (clean) {
			stale = range;
		} else if (!IsCpuDirty() && !known.Empty()) {
			stale.address = std::min(known.address, range.address);
			stale.size    = std::max(known.End(), range.End()) - stale.address;
		}
	}
	void               ClearBufferModified() noexcept {
		m_buffer_modified = false;
		m_fill.reset();
	}

	[[nodiscard]] bool Overlaps(uint64_t address, uint64_t size) const noexcept {
		return info.data.address < address + size && address < info.data.End();
	}
	[[nodiscard]] bool SafeToDownload() const noexcept {
		return IsGpuModified() && !IsBufferModified() && !IsCpuDirty();
	}
	[[nodiscard]] bool IsTracked() const noexcept { return track_addr != 0 && track_addr_end != 0; }
	[[nodiscard]] uint64_t AccountedSize() const noexcept {
		return backing.image == nullptr ? 0 : Common::AlignUp(info.data.size, 1024);
	}
	// The guest bytes of the levels that have no memory, or an empty range. The chain runs backwards, so
	// the finest levels are the end of it.
	[[nodiscard]] GuestRange LeftOut() const noexcept {
		if (backing.first_level == 0) {
			return {};
		}
		const auto& last = info.mip_layout[backing.first_level - 1u];
		const auto& mip0 = info.mip_layout[0];
		return {info.data.address + last.offset, mip0.offset + mip0.size - last.offset};
	}
	// Where the guest bytes end that it holds, and so those that are loaded and watched. Stores, maps and unmaps
	// past it do not concern the image.
	[[nodiscard]] uint64_t LoadedEnd() const noexcept {
		return info.data.address + info.SizeFromLevel(backing.first_level);
	}
	[[nodiscard]] uint64_t HashGuestEdges() const;
	[[nodiscard]] vk::ImageLayout ReadLayout() const noexcept {
		// A color image can record a stencil plane that its depth image holds.
		return ImageAspectMask(backing.format) == vk::ImageAspectFlagBits::eColor
		           ? vk::ImageLayout::eShaderReadOnlyOptimal
		           : vk::ImageLayout::eDepthStencilReadOnlyOptimal;
	}
	// Whether another queue may sample the image: it is shared and in its read layout, and all that wrote to it or
	// brought it there is done on the card. So nothing changes it until a barrier is recorded that takes it out of that layout.
	[[nodiscard]] bool IsSettled() const;
	// For logs: what keeps it from that.
	[[nodiscard]] std::string WhyUnsettled() const;
	// gpuBackend.generalLayouts: storage that shaders sample in between keeps the layout it is stored in, once
	// it came back from the read layout twice. Then no layout change parts the dispatches that use it, only
	// the barriers they need. Never render targets, whose compression could suffer, nor what a resident heap
	// samples, which expects the read layout.
	void NoteStorageUse() noexcept {
		if (backing.state.layout == ReadLayout() && m_general_turns < GeneralTurns) {
			m_general_turns++;
		}
	}
	[[nodiscard]] bool StaysGeneral() const noexcept {
		return m_general_turns == GeneralTurns && !usage.render_target && !usage.video_out &&
		       heap_refs.load(std::memory_order_relaxed) == 0u;
	}

	struct HeapChange {
		GuestRange data;
		uint64_t   serial = 0;
	};

	// For ImageStamps, after a change that whoever binds the image could notice. found: lookups may give another image
	// or view now.
	void Changed(bool found = false) const noexcept {
		if (ImageStamps::s_on) [[unlikely]] {
			ImageStamps::Change(slot, found);
			if (depth_id) { // A stencil plane, which is bound with its depth image.
				ImageStamps::Change(depth_id.index, found);
			}
		}
	}

	// Resident image heaps sample an image without rediscovering it until it changes its
	// contents, tracking, identity or layout, which queues a heap change.
	void HeapChanged() const {
		Changed();
		QueueHeapChange();
	}
	// Without a change of the image itself.
	void QueueHeapChange() const {
		if (heap_refs.load(std::memory_order_relaxed) != 0u) {
			std::scoped_lock lock {heap_mutex};
			// Without the levels that it leaves out: ImageHeap::UnmapMemory takes those it overlaps as gone.
			heap_changes.push_back({{info.data.address, LoadedEnd() - info.data.address}, serial});
			heap_has_changes.store(true, std::memory_order_release);
		}
	}

	// Notes that a command of the current section of the submission uses the image. GetBarriers does it.
	void               NoteUse() noexcept;
	// Whether the barriers that GetBarriers just gave could go before the section (CommandScheduler::BarrierFirst)
	// and part no dispatches there: nothing in it had used the image. Heaps sample images without a note.
	[[nodiscard]] bool CouldGoFirst() const noexcept {
		return m_used_before != m_used_section && heap_refs.load(std::memory_order_relaxed) == 0u;
	}

	static inline std::mutex              heap_mutex; // After TextureCache::m_lock.
	static inline std::vector<HeapChange> heap_changes;
	static inline std::atomic<bool>       heap_has_changes {false};
	static inline std::atomic<uint64_t>   serials {0};

	// Unique per image, unlike ImageId: freed slots are reused.
	const uint64_t   serial = serials.fetch_add(1u, std::memory_order_relaxed) + 1u;
	// The index of its ImageId, for ImageStamps. Images outside the cache share one place.
	uint32_t         slot   = UINT32_MAX;
	ImageInfo        info;
	VulkanImage      backing;
	std::vector<CachedImageView> views;
	ImageUsage       usage;
	ImageBinding     binding;
	bool             registered     = false;
	uint32_t         freed_line     = 0; // For messages: which line of textureCache.cpp took it out last.
	// PS5: the collector's tick at the last use, and at the last move to the end of its list. Beside the
	// binding, which each use loads anyway, unlike the entry of the list.
	uint64_t         used_tick      = 0;
	uint64_t         listed_tick    = 0;
	uint64_t         track_addr     = 0;
	uint64_t         track_addr_end = 0;
	// XXH3 of the image's bytes on its untracked head and tail pages; 0 while tracked.
	uint64_t         head_hash      = 0;
	uint64_t         tail_hash      = 0;
	ImageId          depth_id {};
	// Stencil associations that refer to this depth image.
	std::vector<ImageId> stencil_ids;
	// The current stencil plane's mapping into the depth image, also retained by its association.
	ImageSubresourceRange stencil_subresources;
	uint64_t         tick_accessed_last = 0;
	size_t           lru_id             = 0;
	bool             kept               = false; // lru_id is of the cache's idle textures.
	bool             parked             = false; // In no list of the collector, as image heaps select it.
	bool             stays              = false; // DLSS or FSR got its handle: see BlockStay::Upscaler.
	// The GPU wrote to its memory, but not from its start on, and only some images take note of that. Kept
	// when idle, it would show the old bytes long after.
	bool             missed_write       = false;
	// Resident image heap elements that select this image.
	std::atomic<uint32_t> heap_refs {0};
	bool             gpu_written  = false; // The GPU wrote to it at some time, unlike IsGpuModified.
	bool             alias_parked = false; // Retired for the next turn of its use, see KYTY_KEEP_TARGETS.
	// A BC image and raw images of its blocks are cached over the same guest memory. A write to one
	// makes the others upload again, and an upload first publishes what the others wrote.
	bool block_alias = false;
	// The only guest bytes a buffer-modified image must reload; empty for all.
	GuestRange stale;
	// As a render target: drawn to, and its depth cleared for a pass. Kept while draws may be left out.
	LeaveOut::History drawn;
	LeaveOut::History cleared;
	LeaveOut::History depth_only; // Its depth written by a pass without color.

private:
	friend struct ImageTestAccess;

	[[nodiscard]] static uint32_t             CopyRows(uint64_t row_size, uint32_t rows,
	                                                   uint64_t capacity) noexcept;
	[[nodiscard]] static std::pair<uint32_t, uint32_t>
	SanitizeCopyLayers(const Image& source, const Image& destination, uint32_t depth);

	GraphicContext&   m_graphics;
	CommandScheduler& m_scheduler;
	uint64_t          m_maybe_cpu_hash  = 0;
	bool              m_cpu_dirty       = false;
	bool              m_maybe_cpu_dirty = false;
	bool              m_gpu_modified    = false;
	bool              m_buffer_modified = false;
	bool              m_filled          = false;
	static constexpr uint8_t GeneralTurns = 2;
	uint8_t           m_general_turns   = 0;
	uint64_t          m_used_section    = UINT64_MAX; // CommandScheduler::SectionCount of the last use.
	uint64_t          m_used_before     = UINT64_MAX; // The same of the use before.
	uint64_t          m_moved_tick      = 0; // Of the last barrier.
	std::optional<Fill> m_fill;
};

namespace ImageOps {

void                                 Validate(const ImageInfo& info);
// Whether the device has images of this kind and size, with the usage that Image asks for.
[[nodiscard]] bool                   Supported(GraphicContext& graphics, const ImageInfo& info);
// The finest level that an Image of this kind gets memory for.
[[nodiscard]] uint32_t               FirstLoadedLevel(const GraphicContext& graphics, const ImageInfo& info);
// Kinds of large textures that a game is likely to have, if some of their levels get no memory.
[[nodiscard]] std::vector<GraphicContext::LevelKind> UsualLargeTextures(GraphicContext& graphics);
[[nodiscard]] Prospero::BufferFormat RenderTargetTransferFormat(uint32_t bytes_per_element);

} // namespace ImageOps

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
