#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_OLDRESULTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_OLDRESULTS_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics {

class RenderContext;

struct OldResultPlace {
	uint64_t shader = 0;
	bool     moves  = false; // Writes to another address each time: the last one counts, wherever it was.
	bool     all    = false; // See KYTY_OLD_RESULTS.
};

// Temporary, for measuring: what the frame would be if the game did not wait for results of the card. A load of the
// game's own code from bytes that one of the named shaders has still to write gets those of its last finished
// dispatch, one or two frames old. The values are wrong by that much, so this shows a ceiling and is not for play.
//
// KYTY_OLD_RESULTS=<list>: hashes of shaders, "depth" for the culling depth, or "all" for those of Places marked so,
// and the depth. KYTY_OLD_RESULTS_TURNS=1: 20 s with it and 20 s without, as KYTY_TURNS, which it excludes.
//
// The bytes come from a copy of ours behind each such dispatch, so a whole result is from one dispatch. Loads that
// follow the first one within Together get the same one, also if the new bytes are there by then.
// Never served: bytes that no named shader wrote, as labels; loads of the command processor and of the emulator's own
// code; a place without a finished result of at most MaxAge frames. Those wait as always, see READ_WAITS.
class OldResults {
public:
	static constexpr uint64_t MaxBytes = 16 * 1024; // Of one output.
	static constexpr uint64_t MaxAge   = 8;
	static constexpr auto     Together = std::chrono::milliseconds(1);

	using Place = OldResultPlace;
	// Of Ghost of Yotei. Not in "all": counts that a loop of the game takes as its end, or that it draws by. An old one
	// does not fit the records beside it, and the game may then read one that is gone.
	static constexpr std::array<Place, 6> Places {{
	    {0xd4f47b82e297c7fc, true, true},   // Heights of the water. Their numbering is new each time.
	    {0xa6f3a76234a50f1a, false, true},  // Three pairs that the game smooths.
	    {0x76015bd3bffbe680, false, true},  // The exposure.
	    {0x384feb63f5729a86, false, false}, // A count.
	    {0x96b9658e2732e76a, false, false}, // Counts of particles.
	    {0x5920ef742004eaf1, false, false}, // The same.
	}};

	// Tests may assign them before they make a RenderContext.
	inline static std::string s_wanted = [] {
		const char* value = std::getenv("KYTY_OLD_RESULTS");
		return std::string(value == nullptr || std::string_view(value) == "0" ? "" : value);
	}();
	inline static bool s_turns = [] {
		const char* value = std::getenv("KYTY_OLD_RESULTS_TURNS");
		const char* other = std::getenv("KYTY_TURNS");
		const bool  turns = value != nullptr && std::atoi(value) == 1;
		const bool  both  = turns && other != nullptr && std::atoi(other) == 1;
		if (both) std::fprintf(stderr, "KYTY_OLD_RESULTS_TURNS: ignored, as KYTY_TURNS is set\n");
		return turns && !both;
	}();

	explicit OldResults(RenderContext& context);
	KYTY_CLASS_NO_COPY(OldResults);

	// GPU thread, at the end of a frame.
	void NextFrame(int64_t seconds);
	// GPU thread, right after the dispatch was recorded in `buffer`.
	void Note(CommandBuffer& buffer, const ShaderStageRuntime& stage, const PreparedBindings& bindings, bool async);
	// Any thread: a load of the game's own code. False if it has to wait.
	[[nodiscard]] bool Load(uint64_t vaddr, void* data, uint64_t size);
	// Any thread: something else writes these bytes.
	void Forget(uint64_t vaddr, uint64_t size);
	// GPU thread: whether the pages of the culling depth stay open while its copy is under way.
	[[nodiscard]] bool OpensDepth() const noexcept { return m_depth && m_on.load(std::memory_order_relaxed); }
	void               NoteOpenDepth() noexcept { m_open_depths.fetch_add(1, std::memory_order_relaxed); }

	void Print(std::FILE* out, double frames);

private:
	static constexpr size_t Slots      = 128; // Copies under way.
	static constexpr size_t MaxKept    = 512;
	static constexpr size_t MaxPending = 256;

	struct Result {
		uint64_t               shader  = 0;
		uint32_t               output  = 0; // The index of the buffer in the shader.
		uint64_t               address = 0;
		uint64_t               frame   = 0;
		std::vector<std::byte> bytes;
	};
	// An output that the card has still to write, or whose bytes the game does not have yet.
	struct Pending {
		uint64_t                              number  = 0;
		uint64_t                              shader  = 0;
		uint32_t                              output  = 0;
		bool                                  moves   = false;
		bool                                  done    = false;
		bool                                  on_game = false; // The first load was of the game's frame thread.
		uint64_t                              address = 0;
		uint64_t                              size    = 0;
		uint64_t                              frame   = 0;
		std::shared_ptr<const Result>         given; // What loads get, from the first one on.
		std::chrono::steady_clock::time_point given_at;
	};
	struct Sum { // Of a shader, since the last print.
		uint32_t given = 0, loads = 0, ages = 0, nothing = 0;
		uint64_t saved_ns = 0, game_saved_ns = 0;
	};

	[[nodiscard]] const Place* Find(uint64_t shader) const noexcept;
	void                       Finish(uint64_t number, Result&& result);

	RenderContext&                       m_context;
	std::vector<Place>                   m_wanted;
	bool                                 m_depth = false;
	std::atomic<bool>                    m_on {false};
	Buffer                               m_copies; // Slots of MaxBytes.
	std::array<std::atomic<bool>, Slots> m_busy {};
	uint64_t                             m_numbers = 0; // GPU thread, down to m_left_out.
	uint64_t                             m_frame   = 1;
	bool                                 m_told    = false;
	std::array<uint32_t, 3>              m_left_out {}; // Outputs: too large, no slot free, on the compute queue.
	std::atomic<uint32_t>                m_open_depths {0};

	std::mutex                                 m_mutex; // For the rest.
	std::vector<std::shared_ptr<const Result>> m_results; // The newest one of each place.
	std::vector<Pending>                       m_pending; // In the order of their numbers.
	std::vector<Sum>                           m_sums;    // As m_wanted.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_OLDRESULTS_H_
