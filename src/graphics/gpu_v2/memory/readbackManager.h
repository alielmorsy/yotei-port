#pragma once

#include "graphics/gpu_v2/memory/intervalIndex.h"
#include "graphics/gpu_v2/public/config.h"
#include "graphics/gpu_v2/public/types.h"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Kyty::GpuV2 {

struct LazyImageEntry {
	uint64_t   image_id = 0;
	GuestRange range;
	uint64_t   mapping_gen = 0;
	QueueKind  queue       = QueueKind::Graphics;
	uint64_t   tick        = 0;
	uint64_t   writer_seq  = 0;
};

struct ScalarSlot {
	uint64_t  guest_addr      = 0;
	uint32_t  width           = 0; // 4 or 8.
	uint64_t  mapping_gen     = 0;
	uint64_t  writer_seq      = 0;
	QueueKind queue           = QueueKind::Graphics;
	uint64_t  completion_tick = 0;
	uint32_t  ring_index      = 0;
	bool      in_use          = false;
	bool      invalidated     = false;
};

struct ReadbackStats {
	uint64_t ring_hits = 0;
	uint64_t stale_rejections =
	    0; // The ring had the address, but not the bytes that were asked for.
	uint64_t lazy_promotions     = 0;
	uint64_t demand_fallbacks    = 0; // Calls of TryReadExact that returned false.
	uint64_t active_lazy_entries = 0;
};

// Waits for the entry's writer and copies the image to `dst`, which holds `dst_size` (= range.size)
// bytes.
using DownloadCallback = std::function<bool(const LazyImageEntry&, void* dst, uint64_t dst_size)>;
// Copies downloaded bytes to guest memory: only those in CoherenceTracker::OwnedRanges(writer_seq),
// as the CPU or a later GPU write may have replaced others. Must bypass the page protection.
using PublishCallback = std::function<void(const LazyImageEntry&, const void* src, uint64_t size)>;

// Two ways to get GPU results to the CPU without copying everything back all the time.
//
// Lazy linear images: a linear image that the GPU wrote is only noted, and its pages stay closed.
// The first CPU access copies it back and promotes it, so that later writes of it are copied back
// ahead of the read.
//
// Scalar ring: single words that the GPU copied to host memory, each valid for exactly one write.
//
// No callback runs with the lazy mutex held. The callbacks of HandleCpuReadFault may call any
// method, except HandleCpuReadFault itself for the same pages, and HandleUnmap from inside
// PublishCallback.
class ReadbackManager {
public:
	static constexpr uint64_t PAGE_BYTES      = 4096; // Protection of guest memory works on these.
	static constexpr uint64_t MIN_SLOT_STRIDE = 64;

	// Before any other method, while no other thread uses the object.
	void Configure(const GpuV2Config& cfg);

	// Part A: lazy linear images.

	// False if the image has to be copied back right away instead: lazy readback is off, or the CPU
	// reads it. Close its pages before this call. Replaces entries of older writes that lie within
	// the new range.
	bool ArmLazyImage(const LazyImageEntry& entry);
	bool IsEagerPromoted(uint64_t addr, uint64_t mapping_gen) const;
	// Whether an image that is not in guest memory yet overlaps the range.
	bool HasLazyCovering(GuestRange range) const;
	// For a CPU load or store. Copies back every lazy image in the pages of the range, and waits
	// for those that another thread is copying. True if there was one and all of them are in guest
	// memory now. The caller opens the page after that, if CoherenceTracker::IsPageSafeToExpose
	// allows it. Without `publish`, `download` has to write to guest memory too, and a remap may
	// overtake it.
	bool HandleCpuReadFault(GuestRange fault_range, uint64_t mapping_gen,
	                        const DownloadCallback& download, bool& out_promoted,
	                        const PublishCallback& publish = {});
	// For a store by a thread that must not wait for the GPU, like a label of the async queue.
	// Takes the images in these pages out, for TakeDeferredCopies. Neither waits nor promotes.
	bool ReleaseForAsyncStore(GuestRange range);
	// The images that were taken out. The caller copies them back with its next batch of work.
	std::vector<LazyImageEntry> TakeDeferredCopies();
	// Remembers where a linear image lies in guest memory, for NotifyCpuStoreRange, until the memory is
	// unmapped or the image is noted at another place. ArmLazyImage does this itself.
	void TrackLinearImage(uint64_t image_id, GuestRange range, uint64_t mapping_gen);
	// The CPU stores exactly these bytes, not their whole page. Returns the noted images of this
	// mapping that overlap them: the copy on the GPU is old now and has to be uploaded again before its next
	// use. Forgets copies back and ring words that the store replaces. Of an image that is replaced in part,
	// the other bytes may exist on the GPU only, so copy it back with HandleCpuReadFault first.
	std::vector<uint64_t> NotifyCpuStoreRange(GuestRange range, uint64_t mapping_gen);
	// Whether NotifyCpuStoreRange would return an image. Changes nothing.
	bool HasTrackedLinearImage(GuestRange range, uint64_t mapping_gen) const;
	// Call before the memory goes away: waits until no PublishCallback writes there. Also does the
	// ring.
	void HandleUnmap(GuestRange range);

	// Part B: scalar ring.

	// `atom_size` is nonCoherentAtomSize, and `mapped_base` must lie on a multiple of it in its
	// memory.
	bool ConfigureScalarRing(uint8_t* mapped_base, uint64_t total_bytes, uint64_t atom_size,
	                         uint32_t max_slots);
	// The GPU copies the word to `out_byte_offset` before `completion_tick`. No value if the next
	// slot is not retired yet. The tick must not be 0, and the queue is Graphics or AsyncCompute.
	std::optional<uint32_t> AllocateSlot(uint64_t guest_addr, uint32_t width, uint64_t mapping_gen,
	                                     uint64_t writer_seq, QueueKind queue,
	                                     uint64_t completion_tick, uint64_t& out_byte_offset);
	// Reads the word as exactly this write left it, or returns false and leaves `dst` alone.
	// `invalidate_fn` gets an offset from `mapped_base`, runs with the ring mutex held, and may be
	// empty for coherent memory.
	bool TryReadExact(uint64_t guest_addr, uint32_t width, uint64_t expected_mapping_gen,
	                  uint64_t required_writer_seq, uint64_t completed_gfx_tick,
	                  uint64_t completed_compute_tick, void* dst,
	                  const std::function<void(uint64_t offset, uint64_t size)>& invalidate_fn);
	// For a CPU store or a newer GPU write. For the latter, call it before AllocateSlot for that
	// write.
	void InvalidateRange(GuestRange range);
	void RetireCompleted(uint64_t retired_gfx_tick, uint64_t retired_compute_tick);

	uint32_t      ScalarSlotCount() const;
	uint64_t      ScalarSlotStride() const;
	ReadbackStats GetStats() const;

private:
	struct Download {
		LazyImageEntry entry;
		bool           cancelled  = false; // Its memory was unmapped.
		bool           replaced   = false; // A newer write covers all of it.
		bool           publishing = false;
		bool           landed     = false; // At the end: its bytes are in guest memory, or newer ones.
	};
	using LazyImages   = IntervalIndex<LazyImageEntry>; // By writer_seq.
	using LinearImages = IntervalIndex<uint64_t>;       // The mapping_gen by image_id.

	static constexpr uint32_t NO_SLOT = UINT32_MAX;
	// Of a slot in the list of those with the same hash. The newest is the first one.
	struct SlotLink {
		uint32_t newer = NO_SLOT;
		uint32_t older = NO_SLOT;
	};

	void              TrackLocked(uint64_t image_id, GuestRange range, uint64_t mapping_gen);
	const LazyImageEntry* FindOldestLazy(GuestRange range) const;
	bool              IsDownloading(GuestRange range) const;
	template <typename Fn>
	void EraseLazyIf(GuestRange range, Fn&& fn);

	uint32_t& FirstSlotAt(uint64_t guest_addr);
	void      LinkSlot(uint32_t index);
	void      UnlinkSlot(uint32_t index);

	// Never taken together.
	mutable std::mutex m_lazy_mutex;
	mutable std::mutex m_ring_mutex;

	std::condition_variable                 m_download_done;
	bool                                    m_lazy_enabled = false;
	LazyImages                              m_lazy;
	std::vector<std::shared_ptr<Download>>  m_downloads; // Those that wait for one keep it.
	std::vector<LazyImageEntry>             m_deferred;
	std::set<std::pair<uint64_t, uint64_t>> m_promoted; // Address and mapping_gen.
	uint64_t                                m_lazy_promotions = 0;

	LinearImages                             m_tracked;
	std::unordered_map<uint64_t, GuestRange> m_tracked_at; // By image_id.

	bool                    m_ring_enabled   = false;
	uint32_t                m_ring_max_slots = 0;
	uint8_t*                m_ring_base      = nullptr;
	uint64_t                m_ring_stride    = MIN_SLOT_STRIDE;
	uint32_t                m_ring_next      = 0;
	std::vector<ScalarSlot> m_slots;
	std::vector<SlotLink>   m_slot_links; // By slot.
	std::vector<uint32_t>   m_slot_heads; // By the hash of the address. As many as a power of two.
	uint64_t                m_ring_hits        = 0;
	uint64_t                m_stale_rejections = 0;
	uint64_t                m_demand_fallbacks = 0;
};

} // namespace Kyty::GpuV2
