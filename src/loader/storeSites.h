#ifndef KYTY_LOADER_STORE_SITES_H_
#define KYTY_LOADER_STORE_SITES_H_

#include "common/common.h"
#include "loader/guestInstructionPatcher.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Stores of the game that fault again and again (gpuBackend.storeSites). One session records them into a file,
// the next one patches those that pass all rules before a thread of the game runs, so that they go past the
// page protection without an exception.
namespace Loader::StoreSites {

// Record changes nothing in the game's code. Check patches the places that are not refuted yet, but lets each
// store still fault, and compares it with what the stub would have done. On patches only the sure ones.
enum class Mode : uint8_t { Off, Record, Check, On };

enum class State : uint8_t {
	Seen,    // Passes the rules that can be told from the instruction alone.
	Sure,    // Was patched in Check sessions and compared MinCompared times without a difference.
	Refused, // By a rule, see the reason.
	Failed,  // Did something else than the instruction in a Check session. Never patched again.
};

struct Place {
	uint32_t    length = 0;
	std::string kind; // The mnemonic.
	uint64_t    hash = 0; // Of the bytes around it.
	uint64_t    faults = 0, frame = 0, opened = 0; // In all; on the game's frame thread; that opened a page.
	uint64_t    stored = 0, compared = 0;          // By its stub; by a Check session.
	State       state = State::Seen;
	std::string reason;
};

// What a file holds. Players may share theirs, so it has no code of the game, no path and no address, only
// offsets, lengths, names of instructions and hashes. And what another one says is only a hint: nothing is
// patched that does not pass the rules here, and that does not lie in code with the same hash.
struct Book {
	std::string               title;   // Such as PPSA26344.
	std::string               version; // Such as 02.002.000.
	std::map<uint32_t, Place> places;  // By offset in the program.
	std::vector<uint64_t>     merged;  // Hashes of the files whose places are in here already.

	[[nodiscard]] std::string Text() const;
	// Nothing if any line is odd, a number out of its bounds, or the end is missing. `why` tells what.
	[[nodiscard]] static std::optional<Book> Read(std::string_view text, std::string& why);
	// Adds up the counts. A place that failed for one of the two has failed, else a sure one is sure.
	void Add(const Book& other);
};
constexpr size_t MaxFileBytes = 8u << 20u;
constexpr size_t MaxPlaces    = 65536;
constexpr uint64_t MinCompared = 16;
// PPSA26344_02.002.000.stores, or nothing for odd names.
[[nodiscard]] std::string FileName(std::string_view title, std::string_view version);

using Segments = std::span<const std::pair<uint64_t, uint64_t>>; // Address and size, in ascending order.

// Reads bytes of the program as they are in its file, by their address: what others or the user have patched
// must not change the hashes.
using CodeReader = std::function<bool(uint64_t address, void* data, uint64_t size)>;

struct GameCode {
	std::string                title, version;
	uint64_t                   base = 0;
	Segments                   code;
	std::span<const uintptr_t> function_starts;
	CodeReader                 read;
};

// Before time stamps and the like are patched in the program's code. Reads the files of this title and version
// in the folder: FileName(), which is written, and any other that begins with the same title and version and
// ends with .stores, such as another player's. In `shipped`, the folder of those that come with the emulator, only
// the latter. Then plans what the mode asks for.
void Open(Mode mode, uint32_t limit, const std::filesystem::path& folder, const GameCode& game,
          const std::filesystem::path& shipped = {});
// After everything else has changed the code or looked at it, and before a thread of the game runs. Leaves out
// the reserved ranges, whose addresses others know, and places that code in `written` may jump into.
void Patch(Segments reserved, Segments written);
[[nodiscard]] Mode Current() noexcept;
// Writes the file. By itself every 30 s and at the end of the process.
void Save();
// For tests: ends the session. The code stays patched.
void Close();

// Where the live table of page watchers is, see PageManager::Watchers. Null: nothing is watched.
void SetWatchers(const void* table) noexcept;
// Returns how many bytes it stored past the protection.
using Writer = size_t (*)(uint64_t vaddr, const void* data, uint64_t size) noexcept;
void SetWriter(Writer writer) noexcept;
// Opens the page as a fault of the store at pc would, or returns false if such a fault would leave it closed.
//
// A stub that stores past the protection saves its own fault, but the next store of the same code to that page then
// faults in its place, and is often one that has no stub. So a stub opens the page first and then makes the plain
// store. A place whose pages nobody stores to right after it goes on past the protection: that saves the opening and
// the closing after it. Each place finds out for itself, see StaysClosed.
using Opener = bool (*)(uint64_t pc, uint64_t vaddr) noexcept;
void SetOpener(Opener opener) noexcept;

// Around the handling of a write fault.
class FaultScope final {
public:
	FaultScope(void* native_context, uint64_t pc, uint64_t vaddr) noexcept;
	~FaultScope();
	KYTY_CLASS_NO_COPY(FaultScope);
	void Opens() noexcept { m_opened = true; }

private:
	uint64_t m_pc     = 0; // Of the instruction in the program, or 0.
	bool     m_opened = false;
};

} // namespace Loader::StoreSites

#endif /* KYTY_LOADER_STORE_SITES_H_ */
