#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAP_H_

#include "common/common.h"
#include "graphics/host_gpu/pageCounts.h"
#include "graphics/host_gpu/renderer/drawCount.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// KYTY_HEAP_REVIVE=1: a texture in a table that is null, as the game had unmapped its memory, is looked up again once
// the memory it begins in is mapped. Else it stays null until its descriptor changes. Off until a game is seen to miss
// such a texture (DEAD_TEXTURES in the statistics), as those without their fine levels take video memory again. Not
// constant for the tests.
inline bool g_heap_revive = [] {
	const char* value = std::getenv("KYTY_HEAP_REVIVE");
	return value != nullptr && value[0] == '1';
}();

class Buffer;
class CommandBuffer;
class PageManager;
class RenderContext;
class RenderExecutor;
struct ImageHeapTestAccess;

// Guest image tables that shaders index by GPU-computed offsets, kept resident in one bindless
// sampled-image array. A table is keyed by its base and follows its descriptor's size. Each view
// of a table owns device slot words, one per table dword, that select an array element; one
// element serves each host binding across views. CPU writes to a table fault in its
// snapshot, which each draw refreshes once; a view takes the changes when a draw first acquires
// it. Images behind elements report their changes through Image::heap_changes. A smaller table
// leaves at the suspend point after SmallTableIdleFrames frames that did not acquire it, a larger
// one after LargeTableIdleFrames such frames, both sooner while device memory exceeds its budget.
// For one look at the game: KYTY_HEAP_MARKS=1 shows a texture in a table that is null, though the memory of all levels
// that its descriptor allows is mapped, in magenta. Only 2D textures that are read as floats.
inline bool g_heap_marks = [] {
	const char* value = std::getenv("KYTY_HEAP_MARKS");
	return value != nullptr && value[0] == '1';
}();

class ImageHeap final: public ShaderRecompiler::IR::ImageHeapSource {
public:
	ImageHeap(RenderContext& context, PageManager& page_manager);
	~ImageHeap();
	KYTY_CLASS_NO_COPY(ImageHeap);

	// Starts a draw or dispatch, before its programs acquire views.
	void BeginDraw() { ++m_draw; }
	bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest& request,
	             ShaderRecompiler::IR::ImageHeapView&          result) override;
	// Right before Rebind, changes nothing: the first cause for which that or Commit would have something to do.
	[[nodiscard]] DrawCount::Loud WhyLoud() const;
	// In place of Acquire for a draw that may go the short way (gpuBackend.parallelDraws): gives what that would give,
	// and notes the use of the table, but does nothing else. loud: the first cause why Acquire or Commit would have
	// something to do for one of the tables. False without a view for the request.
	class Quiet final: public ShaderRecompiler::IR::ImageHeapSource {
	public:
		explicit Quiet(ImageHeap& heap) noexcept: m_heap(heap) {}
		bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest& request,
		             ShaderRecompiler::IR::ImageHeapView&          result) override {
			return m_heap.Ask(request, result, loud);
		}
		DrawCount::Loud loud = DrawCount::Loud::No;

	private:
		ImageHeap& m_heap;
	};
	// For the check mode: how often Acquire, Rebind and Commit had something to do, and how often another thread gave
	// them something: a store that took pages of a table out of its watch, or a change of the map. GPU thread.
	[[nodiscard]] uint64_t Work() const noexcept { return m_work; }
	[[nodiscard]] uint64_t Stores() const noexcept;
	[[nodiscard]] vk::DescriptorSet Set() const noexcept { return m_set; }
	// For a guess, between draws: textures that a table names now, but not when it was read last. Changes nothing.
	void CollectNew(const ShaderRecompiler::IR::ImageHeapRequest& request,
	                std::vector<std::pair<ShaderRecompiler::IR::ImageResource, ShaderRecompiler::IR::DescriptorValue>>& found);
	// Image discovery: resolves new elements and rediscovers changed images.
	void Rebind(RenderExecutor& executor);
	// Recording: uploads slots, moves resident images to their read layout and binds the array.
	void Commit(CommandBuffer& buffer, vk::PipelineBindPoint bind_point, vk::PipelineLayout layout);
	// Right after Commit, for EarlyResults: whether the card is done with all changes of the images that the draw or
	// dispatch can select, and of its slots. Bind is for a dispatch on another queue.
	[[nodiscard]] bool IsSettled();
	void               Bind(vk::CommandBuffer buffer, vk::PipelineLayout layout) const;
	// CPU write fault, on any thread.
	void InvalidateMemory(uint64_t address, uint64_t size);
	[[nodiscard]] uint64_t WatchEpoch() const noexcept {
		return m_watch_epoch.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool HasCleanWatchedTable(uint64_t address, uint64_t size);
	void UnmapMemory(uint64_t address, uint64_t size);
	// GPU thread, between draws: the image of this serial has a new handle, so its elements need new views. The next
	// discovery gives its slots new elements, and pending draws keep the old ones.
	void NoteMoved(uint64_t serial);
	// At a suspend point.
	void RunGarbageCollector();
	void DumpDiagStats(FILE* out);

private:
	using DescriptorValue = ShaderRecompiler::IR::DescriptorValue;
	using ImageResource   = ShaderRecompiler::IR::ImageResource;

	struct Key {
		DescriptorValue                          value;
		ShaderRecompiler::Decoder::ImageDimension dimension = ShaderRecompiler::Decoder::ImageDimension::Unknown;
		bool                                     r128 = false;
		bool                                     depth_view = false;

		bool operator==(const Key&) const = default;
	};

	struct KeyHash {
		size_t operator()(const Key& key) const noexcept;
	};

	// A stale element's slots move to a new element of its descriptor, a buried one's to null.
	enum class State : uint8_t { Live, Stale, Buried };

	struct View;

	// A probe of a view, whose slot selects an element.
	struct Place {
		View*    view  = nullptr;
		uint64_t probe = 0;
	};

	struct Element {
		Key      key;
		ImageId  image;
		uint64_t serial = 0; // Image::serial of image.
		uint32_t kind   = 0;
		uint32_t refs   = 0; // Slots of all views that select it.
		State    state  = State::Live;
		Place    first; // Of those refs slots; the views' links lead to the others.
	};

	struct Memory;

	struct Link {
		Place previous;
		Place next;
	};

	struct View {
		Memory&                      memory;
		uint64_t                     step    = 0;
		uint64_t                     first   = 0;
		uint64_t                     count   = 0;
		uint64_t                     limit   = 0; // Probes a key domain allows, if fewer.
		ImageResource                root;
		std::vector<uint32_t>        slots; // Plus a trailing null slot.
		std::vector<Link>            links; // Per probe: other places of the element it selects.
		std::vector<uint32_t>        kind_keys;
		std::vector<DescriptorValue> kinds; // One representative per kind_keys entry.
		std::unique_ptr<Buffer>      buffer;
		size_t                       dirty_begin   = 0; // Slots to upload.
		size_t                       dirty_end     = 0;
		std::vector<std::pair<size_t, size_t>> changed; // Table bytes changed since it was probed.
		bool                         moved = false; // To another table since it was acquired.
		uint64_t                     upload_tick = 0; // Of the last change of its slots on the card.
		uint64_t                     away        = 0; // m_away_number when it named an image of m_away.
	};

	struct Memory {
		uint64_t                           base = 0;
		uint64_t                           size = 0;
		std::vector<uint32_t>              words;
		std::vector<uint8_t>               dirty_pages; // Unwatched, so unread since a write.
		std::unordered_map<uint32_t, uint64_t> dead;   // Buried words: their descriptor hashes.
		uint64_t                           map_changes = 0; // RenderContext::MapChanges when Revive last looked at them.
		uint64_t                           draw = 0;    // Last draw that refreshed it, or used it on the short way.
		uint64_t                           clean_at = UINT64_MAX; // m_stores when Ask last found all pages watched.
		uint32_t                           idle = 0;    // Suspend points since a frame acquired it.
		std::vector<std::unique_ptr<View>> views;
	};

	[[nodiscard]] bool Refresh(Memory& memory);
	// Has the buried words looked up again whose texture begins in mapped memory. Once after each change of the map, so
	// that those which never come back cost nothing. only_asks: whether there is one, and changes none.
	bool               Revive(Memory& memory, bool only_asks);
	[[nodiscard]] bool Ask(const ShaderRecompiler::IR::ImageHeapRequest& request,
	                       ShaderRecompiler::IR::ImageHeapView& result, DrawCount::Loud& loud);
	// Calls fn(View&) for each slot that selects the image, in any view of it, or another image in its memory.
	template <typename Fn>
	void               ForEachSharing(const Image& image, Fn&& fn);
	// Whether an image that is not in the layout to be read may be one of the view's.
	[[nodiscard]] bool NamesAway(const View& view) const noexcept {
		return !m_away.empty() && (!m_away_known || view.away == m_away_number);
	}
	// For the check mode: the same for the tables of the draw at hand, from their slots.
	[[nodiscard]] uint64_t CountAwaySlots();
	// The view to bind in place of null, if KYTY_HEAP_MARKS can show the element. Null if not.
	[[nodiscard]] vk::ImageView MarkFor(const Element& element);
	struct Missing {
		uint64_t count = 0, bytes = 0, needed = 0; // See RenderExecutor::TextureBytes.
	};
	// Of m_unmapped, those that a table of the last frame names: all, those that are mapped now, those of which all
	// needed bytes are, and the rest.
	[[nodiscard]] std::array<Missing, 4> CountMissing() const;
	// The first probe and the limit of the view for a request.
	static std::pair<uint64_t, uint64_t> Lattice(const ShaderRecompiler::IR::ImageHeapRequest& request);
	void               ReportBadTexture(const Element& element, const Common::CheckFailed& check,
	                                    bool unsupported) const;
	static std::string PlaceName(const Place& place);
	// Notes that the views have to probe these bytes again.
	static void        NoteChanged(Memory& memory, size_t begin, size_t end);
	// The copy of another table that a new one of this size can take over, or null.
	[[nodiscard]] Memory* FindMovable(uint64_t size) const;
	// Gives a view that moved the kinds a new one would have. False if only a new one can.
	[[nodiscard]] bool RenewKinds(View& view) const;
	// Counts the slots that do not select what the table's copy says.
	void               CheckSlots(const View& view);
	void               DropView(View& view);
	void               MarkDirty(Memory& memory, size_t begin, size_t end);
	template <bool track>
	void     Watch(const Memory& memory, size_t begin, size_t end);
	void     Unwatch(const Memory& memory);
	void     Drop(Memory& memory);
	void     UpdateProbes(View& view, uint64_t begin, uint64_t end);
	void     UpdateProbe(View& view, uint64_t probe);
	// What the probe reads, and its kind; 0 if it selects nothing.
	static uint32_t ReadProbe(const View& view, uint64_t probe, Key& key);
	static DescriptorValue ReadDescriptor(const View& view, uint32_t offset); // In words.
	void     Assign(View& view, uint64_t probe, uint32_t entry);
	uint32_t Intern(View& view, uint32_t kind, const Key& key);
	void     Release(uint32_t entry);
	void     Retire();
	void     Mark(uint32_t index, State state);
	template <typename Fn>
	void     ForEachChanged(Fn&& fn);
	void     Repoint();
	void     TakeChanges();
	ImageId  CurrentImage(const Image::HeapChange& change);
	void     Reclaim(bool wait);
	uint32_t Allocate();
	void     Resize(Memory& memory, uint64_t base, uint64_t size);
	void     WriteDescriptors();

	RenderContext&                       m_context;
	PageManager&                         m_page_manager;
	std::mutex                           m_mutex; // Fault-visible Memory state and m_memories.
	PageCounts                           m_watched_pages; // Changed with it.
	std::atomic<uint64_t>                m_watch_epoch {0};
	std::atomic<uint64_t>                m_stores {0}; // Raised with m_mutex held, before the store goes on.
	uint64_t                             m_work = 0;
	std::vector<std::unique_ptr<Memory>> m_memories;
	std::vector<View*>                   m_active; // Acquired since the last commit.
	std::vector<View*>                   m_committed; // By the last commit. Valid only right after it.
	uint64_t                             m_draw         = 1;
	uint64_t                             m_suspend_draw = 0; // m_draw at the last suspend point.
	uint32_t                                          m_capacity = ShaderRecompiler::IR::ImageHeapCapacity;
	std::unique_ptr<Buffer>                           m_null_slot; // See g_null_heap_slot.
	std::vector<Element>                              m_elements;
	std::unordered_map<Key, uint32_t, KeyHash>        m_index;
	std::unordered_multimap<uint64_t, uint32_t>       m_by_serial; // Selected elements with images.
	std::vector<uint32_t>                             m_marked;    // Their slots have to move.
	std::vector<uint32_t>                             m_free;
	std::vector<uint32_t>                             m_pending;  // Not yet resolved.
	std::vector<uint32_t>                             m_released; // Unselected after the upload.
	std::vector<uint32_t>                             m_held; // Another extent holds the address.
	std::vector<uint32_t>                             m_dcc;  // Metadata clears apply per draw.
	struct Unmapped {
		uint32_t index  = 0;
		uint64_t bytes  = 0, needed = 0; // See RenderExecutor::TextureBytes.
		bool     marked = false;         // Magenta instead, or it cannot be.
	};
	std::vector<Unmapped>                             m_unmapped; // Null, as the texture's memory was not mapped.
	std::unique_ptr<Image>                            m_mark;     // See g_heap_marks.
	uint64_t                                          m_map_changes = 0; // MapChanges when those were last looked at.
	std::vector<std::pair<uint64_t, ImageId>>         m_away; // Serial, image: not read layout.
	uint64_t                                          m_away_number = 0;
	bool                                              m_away_known  = false; // View::away holds for m_away as it is.
	uint64_t                                          m_held_serial = 0; // Image::serials.
	std::deque<std::pair<uint64_t, uint32_t>>         m_retired; // Tick, element.
	std::vector<std::pair<size_t, size_t>>            m_runs;
	std::vector<uint32_t>                             m_scratch;
	struct SlotCopy {
		vk::Buffer dst;
		uint64_t   src_offset = 0;
		uint64_t   dst_offset = 0;
		uint64_t   size       = 0;
	};
	std::vector<SlotCopy>                              m_slot_copies;
	std::vector<vk::WriteDescriptorSet>                m_vk_writes;
	std::vector<vk::ImageMemoryBarrier2>               m_away_barriers;
	std::vector<Image::HeapChange>                     m_changes;
	std::vector<std::pair<uint32_t, vk::DescriptorImageInfo>> m_writes;
	vk::DescriptorSetLayout                           m_layout = nullptr;
	vk::DescriptorPool                                m_pool   = nullptr;
	vk::DescriptorSet                                 m_set    = nullptr;
	// Statistics: tables, and slots. The arrays: tables below MinTableBytes, and the others.
	std::array<uint64_t, 2> m_made {}, m_moved {}, m_probed {};
	uint64_t                m_wrong = 0, m_revived = 0;

	friend struct ImageHeapTestAccess;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAP_H_
