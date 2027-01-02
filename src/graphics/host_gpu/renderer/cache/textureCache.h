#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "common/smallVector.h"
#include "graphics/host_gpu/pageCounts.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/image/blitHelper.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/tiler.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

struct GraphicContext;
class Buffer;
class BufferCache;
class CommandBuffer;
class CommandScheduler;
class RenderExecutor;
class ResolveCache;
class TextureCache;
struct TextureBinding;
enum class BlockStay : uint32_t;
struct TextureCacheTestAccess;

namespace BcAlias {
[[nodiscard]] bool Matches(const ImageInfo& requested, const ImageInfo& cached);
[[nodiscard]] bool Publish(TextureCache& cache, Image& image);
} // namespace BcAlias

// ZMask, bits 3:0 of an HTile word in both layouts, is 0 for a cleared depth tile.
[[nodiscard]] constexpr bool IsHtileClear(uint32_t fill_value) {
	return (fill_value & 0xfu) == 0;
}

// What a fill of HTile words does to the tiles: Expand leaves none cleared, and ClearDepth keeps the
// state of stencil, SMem in bits 9:8.
enum class HtileFill : uint8_t { Clear, ClearDepth, Expand };

class TextureCache {
public:
	enum class BindingType : uint8_t { Texture, Storage, RenderTarget, DepthTarget, VideoOut };

	struct ImageDesc {
		ImageInfo     info;
		ImageViewInfo view_info;
		BindingType   type = BindingType::Texture;
		bool          heap = false; // PS5: resolved for a resident image heap.
		// A storage access consumed as an attachment clear, which needs no storage view.
		bool          stencil_clear = false;
		// A storage access that writes every texel of the image, so its old contents are not loaded.
		bool          overwritten = false;
		// PS5: set by FindImage.
		ResolveStamp stamp;
	};

	TextureCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	             BufferCache& buffer_cache, ResolveCache& resolve_cache);
	~TextureCache();
	KYTY_CLASS_NO_COPY(TextureCache);

	[[nodiscard]] ImageId       FindImage(ImageDesc& desc, bool exact_format = false);
	void                        UpdateImage(ImageId id);
	// For a guess: makes and loads a texture, or returns none if anything else may lie in its memory, or another one
	// would have to give way.
	[[nodiscard]] ImageId       MakeAhead(ImageDesc& desc);
	// Whether the image is still the same and was used after this tick.
	[[nodiscard]] bool WasUsedSince(ImageId id, uint64_t serial, uint64_t tick) const {
		return m_slot_images.is_allocated(id) && m_slot_images[id].serial == serial &&
		       m_slot_images[id].tick_accessed_last > tick;
	}
	[[nodiscard]] ImageId       FindImageFromRange(uint64_t address, uint64_t size,
	                                               bool ensure_valid = true);
	[[nodiscard]] vk::ImageView FindTexture(ImageId id, const ImageDesc& desc);
	[[nodiscard]] vk::ImageView FindRenderTarget(ImageId id, const ImageDesc& desc);
	// How many images were filled from guest memory so far. GPU thread.
	[[nodiscard]] uint64_t      ImageLoads() const noexcept { return m_image_loads; }
	// uses_stencil: whether the draw tests, writes or clears stencil. If not, its plane need not be the one
	// that the image holds.
	[[nodiscard]] vk::ImageView FindDepthTarget(ImageId id, const ImageDesc& desc, bool uses_stencil = true);
	// Brings the plane into the depth image if that holds none of it, as FindDepthTarget does.
	void                        LoadStencil(ImageId id, const ImageDesc& desc);
	[[nodiscard]] Image&        GetImage(ImageId id) {
		auto& image = m_slot_images[id];
		TouchImage(image);
		return image;
	}
	// Without counting as a use.
	[[nodiscard]] Image& GetUntouched(ImageId id) { return m_slot_images[id]; }
	// Whether BlockMover may give the image other memory, if it lies in this block (null: any).
	[[nodiscard]] BlockStay WhyStays(ImageId id, VkDeviceMemory block);
	struct MovedImage { // What an image had before, for the commands recorded so far.
		VulkanImage                before;
		std::vector<vk::ImageView> views;
	};
	// Between frames. Nothing if there is no memory for it, and then nothing has changed.
	[[nodiscard]] std::optional<MovedImage> MoveImage(ImageId id);
	void MarkGpuWritten(ImageId id);
	// Fetches what binding the image as a texture looks at. GPU thread, like all that adds images.
	void FetchImage(ImageId id) const noexcept {
#if defined(__x86_64__) || defined(_M_X64)
		const auto& image = m_slot_images[id];
		_mm_prefetch(reinterpret_cast<const char*>(&image.binding), _MM_HINT_T0);
		_mm_prefetch(reinterpret_cast<const char*>(&image.backing.first_level), _MM_HINT_T0);
		_mm_prefetch(reinterpret_cast<const char*>(&image.block_alias), _MM_HINT_T0);
#endif
	}

	[[nodiscard]] bool ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
	                                        uint32_t packed_clear);
	// Notes that a dispatch just filled the range, for the images that are exactly this range. Unless
	// anything else writes to them, their next use clears them instead of loading them from there. Returns
	// whether there is one. See Image::Fill for value and head_bytes.
	bool NoteImageFill(uint64_t address, uint64_t size, uint64_t value, uint32_t head_bytes);
	// A shader may write to any address.
	void ForgetImageFills();
	// The images that overlap a range, as text, or nothing if none begins at its address.
	[[nodiscard]] std::string DescribeImagesAt(uint64_t address, uint64_t size);
	void               InvalidateMemory(uint64_t address, uint64_t size);
	// Without the lock, after a store: false if no image lies on the pages of the range and no fill in it.
	[[nodiscard]] bool MayConcern(uint64_t address, uint64_t size) const noexcept;
	// GPU thread: false if no image at the address can hold newer texels than the buffer there, so that
	// BufferCache::SynchronizeBufferFromImage would do nothing.
	[[nodiscard]] bool MayHoldNewerTexels(uint64_t address) {
		bool found = false;
		if (m_image_pages.Any(address, 1)) {
			ForEachImageWithAddress(address, [&](ImageId, const Image& image) {
				found = found || (image.depth_id ? m_slot_images[image.depth_id].IsGpuModified() : image.IsGpuModified());
			});
		}
		return found;
	}
	// Returns whether an image or fill was there.
	bool               InvalidateMemoryFromGPU(uint64_t address, uint64_t size);
	// Writes a copy into whole levels of one layer of a GPU-written image straight into it, and
	// returns false for any other copy.
	[[nodiscard]] bool CopyToImage(uint64_t address, uint64_t source, uint64_t size);
	[[nodiscard]] bool IsRegionRegistered(uint64_t address, uint64_t size);
	// This and IsMeta without the lock, for the GPU thread: nothing else changes the tables of images and HTile.
	[[nodiscard]] bool FindsImage(uint64_t address, uint64_t size) {
		bool found = false;
		ForEachImageInRegion(address, size, [&](ImageId, Image&) { return found = true; });
		return found;
	}
	[[nodiscard]] bool FindsMeta(uint64_t address) const { return m_surface_metas.contains(address); }

	// At the end of a session.
	void PrintCreatedTextures();

	[[nodiscard]] bool IsMeta(uint64_t address);
	[[nodiscard]] bool IsMetaCleared(uint64_t address, uint32_t slice);
	// Marks the HTile slices that lie wholly inside the range as cleared, or as no longer cleared if
	// the fill expands them; returns whether any is cleared now.
	bool ClearMeta(uint64_t address, uint64_t size, HtileFill fill = HtileFill::Clear);
	// Notes a fill, done in guest memory or on the GPU, and does the same, also to the slices of a
	// surface that takes this HTile over within the next frame. Returns whether a slice of a known
	// surface is cleared now.
	bool NoteMetaFill(uint64_t address, uint64_t size, uint32_t value, bool in_memory,
	                  bool keeps_stencil = false);
	// Takes the pending HTile clears of a depth bind. True if every bound layer has one, so that the
	// attachment can load them as its clear; if only some have, this clears those layers.
	[[nodiscard]] bool TakeMetaClears(ImageId id, const ImageDesc& desc);
	// Accesses sampled textures whose views are known. False if FindTexture would do more for one of
	// them; the caller then calls it for all.
	[[nodiscard]] bool AccessTextures(std::span<const TextureBinding> textures);
	// What a shader that samples an image would have to wait for, the first of these. Since: nothing now, but it
	// changed after it was last noted as settled.
	enum class Unsettled : uint8_t { Since, Gone, GuestStore, CardWrite, Watch, Parts, Layout, Levels, Plane, Clear, Count };
	// GPU thread, for ImageStamps, once the barriers of a command that samples the image are made: notes whether
	// the next one has nothing to do for it, and returns why not, or Since.
	Unsettled NoteSettled(ImageId id) const;
	// Without noting it. layout: gets that in which shaders sample it.
	[[nodiscard]] Unsettled WhyUnsettled(const Image& image, ImageStamps::Layout& layout) const;
	// For messages: the address and layout, and what became of an image.
	[[nodiscard]] static std::string Describe(const ImageInfo& info);
	[[nodiscard]] std::string        Describe(ImageId id) const;
	// Whether the range is whole known HTile slices, the first of them at the start of a surface.
	[[nodiscard]] bool IsWholeMeta(uint64_t address, uint64_t size);
	[[nodiscard]] bool TouchMeta(uint64_t address, uint32_t slice, bool is_clear);
	// The depth hardware of the PS5 keeps the range of depths of each 8x8 tile in HTile, and shaders read it:
	// Ghost of Yotei chooses by it the tiles that a cascade of the sun shadow falls on. Here draws leave the
	// words alone. So whether those at the address, where a surface's HTile begins, are out of date, and
	// what makes them from the depth image; before a shader that reads them. GPU thread.
	[[nodiscard]] bool HasOldHtile(uint64_t address);
	void               WriteHtile(uint64_t address);

	void UnmapMemory(uint64_t address, uint64_t size);
	// Images created before their memory was mapped hold zeros there and watch no page of it.
	void MapMemory(uint64_t address, uint64_t size);
	void ProcessDownloadImages();
	// With storage readback, a GL2 writeback makes GPU-written images visible to the CPU; returns
	// whether a download was recorded.
	[[nodiscard]] bool WriteBackImages();
	// Before a label of a guest compute queue: copies back what that queue wrote to linear images that the CPU
	// has read before. The guest gets the label at once, so the pages stay closed until the bytes are there.
	// Returns whether a copy was recorded, which should be submitted soon.
	// shortcut: other queues' images still follow at the end of the frame; include them if a game reads those.
	[[nodiscard]] bool CopyReadImages();
	// The tick of the latest write-back pending over the range's pages, or 0 when none is.
	[[nodiscard]] uint64_t WriteBackTick(uint64_t address, uint64_t size);
	// Lock-free hints; nonzero callers still verify under m_write_back_mutex / m_lock.
	[[nodiscard]] bool     HasPendingImageDownloads() const noexcept {
		return m_pending_image_downloads.load(std::memory_order_acquire) != 0;
	}
	[[nodiscard]] bool     HasPendingImageDownload(uint64_t address, uint64_t size);
	// After a store past the protection: whether an image download will land on it that did not see
	// it. DownloadImageMemory notes itself before it reads the memory.
	[[nodiscard]] bool     LandsOnStore(uint64_t address, uint64_t size) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return HasPendingImageDownload(address, size);
	}
	[[nodiscard]] uint64_t ImageDownloadTick(uint64_t address, uint64_t size);
	[[nodiscard]] bool     MayOverlapMetaFills(uint64_t address, uint64_t size) const noexcept {
		if (MayOverlapWaitingFills(address, size)) [[unlikely]] {
			return true;
		}
		const auto s0 = m_meta_fill_seq.load(std::memory_order_acquire);
		if ((s0 & 1u) != 0) [[unlikely]] {
			return true;
		}
		// The last fill that begins before the end of the range: they are in order and do not overlap.
		size_t first = 0;
		for (size_t left = m_listed_fill_count.load(std::memory_order_relaxed); left != 0;) {
			const auto half = left / 2;
			if (m_listed_fills[first + half].begin.load(std::memory_order_relaxed) < address + size) {
				first += half + 1;
				left -= half + 1;
			} else {
				left = half;
			}
		}
		const bool overlaps = first != 0 && address < m_listed_fills[first - 1].end.load(std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_acquire);
		if (m_meta_fill_seq.load(std::memory_order_relaxed) != s0) [[unlikely]] {
			return true;
		}
		return overlaps;
	}
	[[nodiscard]] uint64_t TrackEpoch() const noexcept {
		return m_track_epoch.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool     HasCleanTrackedImage(uint64_t address, uint64_t size);
	// GPU thread: returns once every recorded image download over the range is in guest memory.
	void WaitImageDownloads(uint64_t address, uint64_t size);
	// KYTY_LAZY_LINEAR_READBACK: whether the range holds bytes of a linear image that were not copied back.
	[[nodiscard]] bool HasLazyReadback(uint64_t address, uint64_t size);
	// Opens the range's pages to the CPU, with such images copied back first where the thread can wait for
	// it. Returns whether any was closed for one.
	bool ServeLazyReadbacks(uint64_t address, uint64_t size);
	// At the frame boundary: what is counted in frames.
	void NextFrame();
	// Once per frame, after NextFrame and between two lists, also within the next frame.
	void Evict();
	void RunGarbageCollector() {
		NextFrame();
		Evict();
	}
	void DumpDiagStats(FILE* out, double seconds = 1.0);

	// For MemoryMap.
	struct ImageMemory {
		GuestRange data;
		GuestRange left_out; // Of the levels the image has no memory for.
		bool       changed = false; // The image and guest memory may differ, or the GPU wrote to it.
	};
	// Any thread: adds the images in use.
	void ListImages(std::vector<ImageMemory>& images);

private:
	struct MetaDataInfo {
		// PS5 DB_DEPTH_VIEW encodes 13-bit base and last array-slice indices.
		std::bitset<8192> clear_mask;
		// Those of them a fill cleared. The others only mean that the surface is new.
		std::bitset<8192> by_fill;
		// The depth image that last acquired this HTile range.
		ImageId  owner;
		uint64_t slice_size = 0;
		uint64_t size       = 0; // Of the most slices a bind has shown.
		uint64_t filled     = 0; // Bytes from the start that a fill cleared since the last bind.
		bool     stencil_compressed = false;
		bool     words_old          = false; // See HasOldHtile.
	};

	// A fill with an HTile clear value. The approach (keep the fills of two frames, drop them on
	// later writes, compare memory at the bind) is that of AnyKyty by Jan Slegl, GPL-2.0:
	// github.com/simnJS/AnyPS5 50ac8d3387, 2196bfbf48, f9d4407204, 845fe773ab, and 409f6edf80 by Simon.
	// shortcut: a store by the CPU between a fill on the GPU and the bind goes unnoticed; if a game
	// does that, port the write protection of 2affc91af3 and f41e7d80e3 too.
	struct MetaFill {
		uint64_t size      = 0;
		uint64_t tick      = 0;
		uint32_t value     = 0;
		bool     in_memory = false;
	};

	// Why an image that replaces another between depth and color needs what that one holds, or None.
	enum class DepthCopy : uint8_t {
		None,
		Sampled,
		Stored,
		ColorTarget,
		Shown,
		InUse,
		ReadBack,
		Merged,
		NoHtile,
		Layers,
		NoClear,
		SomeCleared,
		Count
	};

	struct OverlapResult {
		ImageId image;
		int32_t mip   = -1;
		int32_t layer = -1;
	};

	// A recorded image download whose guest pages stay inaccessible until it lands.
	struct WriteBack {
		GuestRange range;
		uint64_t   tick;
	};

	// A linear image whose guest pages stay closed until the CPU wants them. The tick is that of its copy,
	// 0 before one is recorded.
	struct LazyReadback {
		GuestRange range;
		ImageId    id;
		uint64_t   tick;
	};

	// PS5: guest addresses span 44 bits, so an entry keeps the whole image address.
	struct BucketEntry {
		uint64_t address;
		uint32_t size;
		ImageId  id;

		[[nodiscard]] bool Overlaps(uint64_t addr, size_t size) const noexcept {
			return address < addr + size && addr < address + this->size;
		}
	};

	struct alignas(64) Bucket {
		Common::SmallVector<BucketEntry, 3, uint32_t> entries;
	};
	static_assert(sizeof(Bucket) == 64);

	using ImagePageTable = MultiLevelPageTable<Bucket, 20, 44, 14>;

	// Callers pass a nonempty, valid guest range.
	template <typename Func>
	static void ForEachPage(uint64_t address, size_t size, Func&& func) {
		static constexpr bool RETURNS_BOOL =
		    std::is_same_v<std::invoke_result_t<Func, uint64_t>, bool>;
		const uint64_t page_end = (address + size - 1) >> ImagePageTable::kPageBits;
		for (uint64_t page = address >> ImagePageTable::kPageBits; page <= page_end; ++page) {
			if constexpr (RETURNS_BOOL) {
				if (func(page)) {
					break;
				}
			} else {
				func(page);
			}
		}
	}

	// The walks below iterate the page entries in place: func must not insert, register,
	// unregister or free images. Caller holds m_lock.

	// Calls func once per image overlapping the region, from the first page both share; a func
	// returning true stops the walk.
	template <typename Func>
	void ForEachImageInRegion(uint64_t address, size_t size, Func&& func) {
		static constexpr bool BOOL_BREAK =
		    std::is_same_v<std::invoke_result_t<Func, ImageId, Image&>, bool>;
		ImagePageTable::PageRange pages {};
		if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
			return;
		}
		const uint64_t first_page = address >> ImagePageTable::kPageBits;
		ForEachPage(address, size, [&](uint64_t page) {
			const auto* bucket = m_image_page_table.Find(page);
			if (bucket == nullptr) {
				if constexpr (BOOL_BREAK) {
					return false;
				} else {
					return;
				}
			}
			for (const auto& entry: bucket->entries) {
				const uint64_t base_page = entry.address >> ImagePageTable::kPageBits;
				if (page != std::max(first_page, base_page)) {
					continue;
				}
				if (!entry.Overlaps(address, size)) {
					continue;
				}
				Image& image = m_slot_images[entry.id];
				if constexpr (BOOL_BREAK) {
					if (func(entry.id, image)) {
						return true;
					}
				} else {
					func(entry.id, image);
				}
			}
			if constexpr (BOOL_BREAK) {
				return false;
			}
		});
	}

	// Calls func for each image registered at address.
	template <typename Func>
	void ForEachImageWithAddress(uint64_t address, Func&& func) {
		const auto* bucket = m_image_page_table.Find(address >> ImagePageTable::kPageBits);
		if (bucket == nullptr) {
			return;
		}
		for (const auto& entry: bucket->entries) {
			if (entry.address == address) {
				func(entry.id, m_slot_images[entry.id]);
			}
		}
	}

	// sampled: it begins as a texture or as small storage, or takes the place of one, see GraphicContext::shares_images.
	[[nodiscard]] ImageId     InsertImage(const ImageInfo& info, bool sampled = false);
	// A retired image with info's guest range and native layout, zeroed as new memory is, or none.
	[[nodiscard]] ImageId     ReuseImage(const ImageInfo& info, bool shared);
	// Whether the image is what Image would create for info.
	[[nodiscard]] bool        HasNativeLayout(const VulkanImage& image, const ImageInfo& info, bool shared) const;
	// Frees the idle texture that no frame used for the longest time among those whose native image fits
	// info, and returns that image, or none. The GPU may still read it.
	[[nodiscard]] VulkanImage TakeIdleTexture(const ImageInfo& info, bool shared = false);
	// The native image of a retired one that is large, was at any address and fits info, or none. It holds
	// what it did, and the GPU may still use it.
	[[nodiscard]] VulkanImage TakeRetiredImage(const ImageInfo& info, bool shared);
	void                      ZeroImage(Image& image);
	// Drops an image whose contents moved to its replacement, but keeps it and its stencil planes a
	// few frames for ReuseImage: games flip depth and color uses of one target every frame.
	void                      RetireImage(ImageId id, std::source_location from = std::source_location::current());
	void                      TrimRetiredImages();
	void                      RegisterImage(ImageId id);
	void                      NoteBlockUser(ImageId id); // See BlockMover.
	void                      UnregisterImage(ImageId id);
	// For ImageStamps, once an image over the range came, went or became another: bindings of the others there may
	// find this one now, or the other way round. The caller holds m_lock.
	void                      NoteOverlaps(const GuestRange& range);
	void                      DeleteImage(ImageId id, bool retire = false);
	// alias: another use of its address replaces it.
	void FreeImage(ImageId id, bool alias = false,
	               std::source_location from = std::source_location::current());
	// Whether only the card holds contents of the image or of one of its stencil planes.
	[[nodiscard]] bool        HoldsCardContents(const Image& image) const;
	// What the collector leaves on a card with room, with g_keep_targets.
	[[nodiscard]] bool IsKeptTarget(const Image& image) const;
	void                      TouchImage(Image& image);
	// Textures of the guest's memory that no frame used for a while stay in a list of their own until
	// they take too much together.
	[[nodiscard]] static uint64_t KeptSize(const Image& image) noexcept;
	void                      KeepTexture(ImageId id, Image& image);
	void                      ParkImage(Image& image);
	void                      UnparkImage(ImageId id, Image& image);
	[[nodiscard]] uint64_t    KeptLimit() const noexcept;
	// The limit while so much of the textures' blocks is free: what they fill is not needed for new textures then.
	[[nodiscard]] static constexpr uint64_t RaisedKeptLimit(uint64_t kept, uint64_t room, uint64_t most) noexcept {
		constexpr uint64_t ForNew = 384ull << 20u;
		// Memory comes back only once the card is done with a texture, so not all that lacks at once.
		return std::min(most, room >= ForNew ? kept + (room - ForNew) : kept - std::min(kept, (ForNew - room) / 4));
	}
	struct KeptLimitState {
		uint64_t cut    = 0;
		uint64_t raised = 0;
	};
	static constexpr int64_t TightKeptRoom = 256ll << 20u;
	[[nodiscard]] static constexpr bool NeedsKeptTrim(int64_t card_room, uint64_t kept_cut) noexcept {
		return card_room < TightKeptRoom || kept_cut != 0;
	}
	[[nodiscard]] static constexpr KeptLimitState StepKeptLimits(KeptLimitState state, uint64_t max_kept,
	                                                             uint64_t max_cut, uint64_t kept_bytes,
	                                                             uint64_t kept_room, uint64_t most_kept,
	                                                             bool has_blocks, bool card_full,
	                                                             int64_t card_room) noexcept {
		constexpr uint64_t CutPerFrame = 8ull << 20u;
		const bool         spilling    = card_full || card_room < 0;
		const bool         tight       = spilling || card_room < TightKeptRoom;
		const uint64_t     target      = spilling ? max_cut : tight ? max_kept / 2 : 0;
		if (state.cut < target) {
			state.cut = std::min(state.cut + CutPerFrame, target);
		} else {
			state.cut = std::max(state.cut - std::min(state.cut, CutPerFrame), target);
		}
		const uint64_t last_raised = state.raised;
		state.raised               = 0;
		if (most_kept != 0) {
			state.raised = has_blocks ? RaisedKeptLimit(kept_bytes, kept_room, most_kept) : 0;
			if (state.raised != 0 && tight) {
				// Card room is tight or Windows moved memory out, so step the raised limit down too.
				state.raised = std::min(state.raised, last_raised - std::min(last_raised, CutPerFrame));
			}
		}
		return state;
	}
	void                      TrimKeptTextures();
	void                      TrackImage(ImageId id);
	void                      UntrackImage(ImageId id);
	void                      UntrackImageHead(ImageId id);
	void                      UntrackImageTail(ImageId id);
	// Marks the image CPU dirty if the guest wrote to its untracked head or tail page.
	void                      MarkDirtyIfEdgesModified(Image& image);
	void                      MarkAsMaybeDirty(ImageId id, Image& image);
	void                      TrackImageDownload(ImageId id, Image& image);
	[[nodiscard]] static bool SameBacking(const ImageInfo& cached, const ImageInfo& requested,
	                                      bool exact_format);
	[[nodiscard]] static BindingType UploadBinding(const Image& image);

	[[nodiscard]] OverlapResult ResolveOverlap(const ImageInfo& requested, BindingType binding,
	                                           ImageId cached, ImageId merged, bool exact_format);
	[[nodiscard]] ImageId       ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
	                                                ImageId cached, bool merged);
	// info is that of the replacement. merged: requested is another image's, not the binding's own.
	[[nodiscard]] DepthCopy     WhyCopyDepth(const ImageInfo& info, const ImageInfo& requested,
	                                         BindingType binding, ImageId cached, bool merged);
	[[nodiscard]] ImageId       ExpandImage(const ImageInfo& info, ImageId source);
	void                        RefreshImage(ImageId id);
	void                        ClearMetaLayer(ImageId id, uint32_t layer);
	void                        ApplyMetaClears(ImageId id, uint32_t first, uint32_t count);
	[[nodiscard]] bool          ClearFilledImage(ImageId id);
	// Records a copy of the texels, as ImageInfo::BufferCopies lays them out.
	[[nodiscard]] std::shared_ptr<Buffer> ReadTexels(Image& image);
	void CheckFill(Image& image, const Image::Fill& fill, std::shared_ptr<Buffer> loaded);
	void                        ForgetWaitingFills(uint64_t address, uint64_t size);
	void                        TakeWaitingFill(Image& image);
	// Fills of block heads where no image was yet, as in the first frame the game uses a target again. Changed
	// under the lock; only the GPU thread adds some. The end is 0 in those not in use.
	struct WaitingFill {
		std::atomic<uint64_t> begin {0}, end {0};
		Image::Fill           fill;
	};
	std::array<WaitingFill, 8> m_waiting_fills;
	uint32_t                   m_next_waiting_fill = 0;
	std::atomic<uint32_t>      m_waiting_fill_count {0};
	[[nodiscard]] bool         MayOverlapWaitingFills(uint64_t address, uint64_t size) const noexcept {
		return m_waiting_fill_count.load(std::memory_order_relaxed) != 0 &&
		       std::ranges::any_of(m_waiting_fills, [&](const WaitingFill& waiting) {
			       return waiting.begin.load(std::memory_order_relaxed) < address + size &&
			              address < waiting.end.load(std::memory_order_relaxed);
		       });
	}
	[[nodiscard]] bool          TakeMetaFill(GuestRange range, uint32_t value);
	uint64_t                    m_fill_epoch = 0; // GPU thread.
	void                        ApplyMetaFills(const ImageMetadataInfo& metadata, MetaDataInfo& meta);
	bool                        DropMetaFills(uint64_t address, uint64_t size); // Whether there were any.
	void                        MaterializeColorClear(ImageId id, const ImageDesc& desc,
	                                                uint32_t metadata_base_layer);
	void                        InitializeImage(ImageId id);
	// Calls func for each image over the same memory whose texels are the other's blocks, and for the
	// other raw images there (V2). A write to one of them makes the others load again.
	template <typename Func>
	void ForEachBlockAlias(const Image& image, Func&& func);
	// Two images of single texels over the same memory, of the same tiling and texel size.
	[[nodiscard]] static bool AreRawTwins(const Image& image, const Image& other);
	// Whether an image over the memory of this raw one takes no part in the above.
	[[nodiscard]] bool        HasUnlikeTwin(const Image& image);
	void PublishBlockAliases(const Image& image);
	// The published images that nothing wrote to since have to load again. Caller holds m_lock.
	void ForgetPublished();
	// For the check mode: what the tiled bytes of each image are when it is tiled alone.
	[[nodiscard]] std::vector<std::shared_ptr<Buffer>>
	     TileAlone(std::span<const TileManager::TiledImage> images);
	void CheckTiled(std::span<const TileManager::TiledImage> images,
	                std::vector<std::shared_ptr<Buffer>>     alone);
	void SupersedeBlockAliases(const Image& image);
	[[nodiscard]] bool          CanDownload(const Image& image) const;
	void UploadImage(Image& image, Buffer& source, uint64_t source_offset);
	// Reloads the array layers that hold image.stale; false if they are no whole layers to reload.
	[[nodiscard]] bool UploadStaleLayers(Image& image);
	void DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
	                   uint64_t destination_size, uint32_t levels);
	void DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset);
	void CommitGpuWrite(Image& image);
	// Where a shader that reads this depth image can write some of its texels, instead of moving the
	// image to an R32F one and back. Null unless it is a plain single-layer 32-bit depth image.
	[[nodiscard]] vk::ImageView BeginDepthWrites(ImageId id);
	void                        ApplyDepthWrites(ImageId id);
	// Caller holds m_lock. Volume layer ranges select depth slices.
	void ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
	                const vk::ImageSubresourceRange& range, const vk::ClearValue& clear);
	// Caller holds m_lock and ends rendering. Begins rendering `layers` layers of one color mip
	// through a `format` view, clearing them or, when `clear` is null, loading them; returns the
	// render area.
	vk::Rect2D BeginColorRendering(Image& image, vk::Format format, uint32_t level,
	                               uint32_t layer, uint32_t layers, const vk::ClearValue* clear,
	                               vk::CommandBuffer command);
	void RefreshCopySource(ImageId id);
	[[nodiscard]] bool CopyD16(Image& destination, Image& source);
	void               CopyImage(ImageId destination, ImageId source);
	// The depth image's stencil plane record covering exactly range, or none.
	[[nodiscard]] ImageId FindStencilPlane(const Image& depth, GuestRange range) const;
	[[nodiscard]] ImageId AssociateStencil(ImageId depth, GuestRange stencil);
	// Copies a single-sample stencil plane between images that hold it as stencil or one-byte color.
	void CopyStencil(const ImageInfo& plane, Image& source, uint32_t source_layer,
	                 Image& destination, uint32_t destination_layer);
	// Moves an attached plane with its contents from the single-sample depth image to an image of
	// its own.
	[[nodiscard]] ImageId ReleaseStencil(ImageId plane, const char* cause);
	// For the statistics, of the pass being prepared. for_target: it binds the depth image.
	void NoteStencilCopy(const Image& depth, uint64_t stencil, const char* cause, bool for_target);
	void CopyImageMip(ImageId destination, ImageId source, uint32_t mip, uint32_t layer);
	void ValidateImageDesc(const ImageDesc& desc) const;
	// Whether a new image can be made of a texture and filled. With other, an image over its whole range
	// may serve it instead.
	[[nodiscard]] bool CanCreate(const ImageInfo& info, bool other);
	void ConfigureGarbageCollectionBudget(uint64_t available_budget);

	// Caller holds m_lock. With unlocked_copy, m_lock is released while the guest bytes are copied
	// and the download is dropped if the image changed meanwhile, so the caller must not keep
	// references or iterators into the cache across the call. close: the CPU's accesses wait for the bytes,
	// as they always do with storage readback.
	[[nodiscard]] bool DownloadImageMemory(ImageId id, bool unlocked_copy = false,
	                                       bool collected = false, bool close = false);
	[[nodiscard]] bool HasLazyReadbacks() const noexcept {
		return m_pending_lazy_readbacks.load(std::memory_order_acquire) != 0;
	}
	void ArmLazyReadback(ImageId id, const Image& image);
	void RecordLazyReadbacks(uint64_t address, uint64_t size);
	void ReleaseLazyReadback(ImageId id);
	// Without m_lock. `queue` has those not copied back yet go with the next queued downloads.
	template <typename Pred>
	void ReleaseLazyReadbacks(Pred&& pred, bool queue);
	[[nodiscard]] bool HasLazyReadback(ImageId id);
	void MoveReadback(ImageId source, ImageId destination);
	void (*m_download_read_hook)(uint64_t address, bool read) = nullptr; // For tests.
	[[nodiscard]] bool DownloadQueuedImages();

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	TrackingSpinLock                                  m_lock {LockKind::Textures};
	PageManager&                                      m_page_manager;
	BlitHelper                                        m_blit_helper;
	TileManager                                       m_tiler;
	BufferCache&                                      m_buffer_cache;
	ResolveCache&                                     m_resolve_cache;
	Common::SlotVector<Image>                         m_slot_images;
	ImagePageTable                                    m_image_page_table;
	PageCounts                                        m_image_pages; // The images of that table.
	Common::LeastRecentlyUsedCache<ImageId, uint64_t> m_lru_cache;
	Common::LeastRecentlyUsedCache<ImageId, uint64_t> m_kept_textures; // Not in m_lru_cache.
	uint64_t m_kept_bytes = 0, m_max_kept_bytes = 512ull << 20u;
	uint64_t m_kept_cut   = 0; // How far a full card has lowered the limit, at most by half.
	uint64_t m_most_kept_bytes = 0; // gpuBackend.keptTexturesMb
	uint64_t m_kept_raised = 0, m_kept_room = 0; // The limit that gives, and the free room in their blocks.
	uint32_t m_trim_line = 0, m_trims_stopped = 0; // For the log: who frees them, and how often for its time.
	uint64_t m_lru_uses = 0, m_lru_moves = 0; // Since the last statistics.
	// Of the whole session: block textures that got a new native image, and how long that took.
	struct Created {
		uint64_t                 count = 0;
		std::chrono::nanoseconds time {}, longest {};
	};
	Created  m_created_partial, m_created_whole; // Without their finest levels, and with them.
	uint64_t m_taken_textures = 0; // Got the image of an idle one.
	uint64_t m_few_idle       = 0; // Got a new one as too few were idle.
	std::vector<std::pair<ImageId, uint64_t>>         m_retired_images; // Unregistered; GC tick.
	uint32_t                                          m_reused_images = 0; // Since the last print.
	// gpuBackend.oldTargetFrames: GPU-written images that left before their usual age. Those made again within 256
	// frames would have been there still.
	struct EarlyTarget {
		GuestRange data;
		vk::Format format = vk::Format::eUndefined;
		uint64_t   tick   = 0;
	};
	std::deque<EarlyTarget>                           m_early_targets;
	uint64_t m_targets_early = 0, m_targets_early_bytes = 0, m_targets_again = 0; // Since the last print.
	// Of GPU-written images, since the last print. See KYTY_KEEP_TARGETS.
	uint64_t m_parked_reused = 0, m_target_refills = 0, m_target_refill_bytes = 0;
	uint64_t m_keep_checked = 0, m_keep_wrong = 0; // Of the whole session.
	std::array<uint64_t, static_cast<size_t>(DepthCopy::Count)> m_depth_copies {}; // Since the last print.
	uint64_t m_image_loads = 0;
	bool     m_check_fills = false; // For tests: compares each cleared image with the loaded one.
	// Images of BC blocks written back to the buffer, since the last print.
	uint64_t m_tiled_together = 0, m_tiled_alone = 0;
	uint64_t m_htile_writes = 0;
	bool     m_check_tiled = false; // For tests: compares those of the first kind with the second.
	std::atomic<uint64_t> m_tiled_checked {0}, m_tiled_wrong {0};
	// Raw images that stayed valid as their texels went to the buffer, by serial.
	std::unordered_map<uint64_t, GuestRange> m_published;
	uint64_t m_address_write_window = UINT64_MAX; // The draw window of the last ForgetImageFills.
	std::map<std::string, uint64_t> m_stencil_copies; // By what caused them, since the last print.
	bool     m_targets_released = false;           // Whether a full card was reported.
	std::unordered_map<ImageId, uint32_t>             m_download_images; // And the guest queue that wrote them.
	std::mutex                                        m_write_back_mutex;
	std::vector<WriteBack>                            m_write_backs;
	std::vector<WriteBack>                            m_image_downloads; // Not yet published.
	void UpdateMetaFillRangeLocked();

	std::atomic<uint32_t>                             m_pending_write_backs {0};
	std::atomic<uint32_t>                             m_pending_image_downloads {0};
	// Under m_write_back_mutex, down to m_lazy_bytes.
	std::vector<LazyReadback>                         m_lazy_readbacks;
	std::vector<ImageId>                              m_lazy_queued;
	uint64_t                                          m_lazy_armed  = 0;
	uint64_t                                          m_lazy_faults = 0;
	uint64_t                                          m_lazy_bytes  = 0;
	std::atomic<uint32_t>                             m_pending_lazy_readbacks {0};
	// Addresses, as the images over them come and go every frame.
	struct ReadImage {
		uint64_t written = 0; // The frame of the last write by the card,
		uint64_t copied  = 0; // of the one whose bytes the CPU has,
		uint64_t told    = 0; // and of the one a label told of.
		uint64_t size    = 0; // Of the last copy; 0: there was none.
	};
	std::unordered_map<uint64_t, ReadImage>           m_cpu_read_images;
	bool                                              m_prompt_image_readback = false;
	// Since the last print: labels for such images, the ages in frames of what the CPU had then, and copies
	// that closed pages, with the time until they were there.
	uint64_t                                          m_read_labels = 0, m_read_ages = 0;
	std::atomic<uint64_t>                             m_prompt_copies {0}, m_prompt_copy_ns {0};
	std::atomic<uint64_t>                             m_meta_fill_seq {0};
	// m_meta_fills for MayOverlapMetaFills, by address. The last one reaches to the end of those that find no
	// place. Fills last two frames, and most writes of the game's heavy scenes lie somewhere between two.
	struct ListedFill {
		std::atomic<uint64_t> begin {0};
		std::atomic<uint64_t> end {0};
	};
	std::array<ListedFill, 64>                        m_listed_fills;
	std::atomic<uint32_t>                             m_listed_fill_count {0};
	std::atomic<uint64_t>                             m_track_epoch {0};
	std::map<uint64_t, MetaDataInfo>                  m_surface_metas;
	std::map<uint64_t, MetaFill>                      m_meta_fills;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t                                          m_trigger_gc_memory  = 0;
	uint64_t                                          m_pressure_gc_memory = 1536ull * 1024 * 1024;
	uint64_t m_critical_gc_memory      = 3ull * 1024 * 1024 * 1024;
	uint64_t m_full_gc_memory          = 4ull * 1024 * 1024 * 1024; // The whole budget.
	uint64_t m_gc_budget               = 0;
	uint64_t m_gc_tick                 = 0;
	bool     m_card_full               = false;
	// Frames in about 3 s, from 20 to 80, counted anew every 3 s.
	uint64_t                              m_frames_of_3s = 80;
	uint64_t                              m_3s_tick      = 0;
	std::chrono::steady_clock::time_point m_3s_start     = std::chrono::steady_clock::now();
	const ImageDesc* m_diag_lookup     = nullptr; // The FindImage under way.
	bool     m_readback_linear_images  = false;
	bool     m_lazy_linear_readback    = false;
	bool     m_general_layouts         = false; // See Image::StaysGeneral.
	bool     m_readback_tiled_images   = false;
	bool     m_readback_storage_images = false;

	friend struct TextureCacheTestAccess;
	friend class BufferCache;
	friend class RenderExecutor;
	friend class ImageHeap;
	friend class PassProbe;
	friend class ResolveCache;
	friend bool BcAlias::Matches(const ImageInfo&, const ImageInfo&);
	friend bool BcAlias::Publish(TextureCache&, Image&);
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
