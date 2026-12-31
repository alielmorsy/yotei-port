#include "loader/storeSites.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/longFrames.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/renderer/faultSites.h"
#include "loader/x64InstructionEmulator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <xxhash.h>

namespace Loader::StoreSites {

namespace {

using X64InstructionEmulator::GuestRegisters;
using X64InstructionEmulator::StoreForm;

constexpr std::string_view Header     = "store-sites 1"; // With the version of the format.
constexpr uint64_t         HashedSide = 16; // Bytes before and behind the instruction.
constexpr auto             SaveEvery  = std::chrono::seconds(30);
constexpr std::string_view Extension  = ".stores";
constexpr size_t           MaxLine    = 256;
constexpr size_t           MaxMerged  = 1024;
constexpr size_t           MaxOthers  = 16; // Files of other players that one start reads.
constexpr uint32_t         MaxLength  = 15; // Of an instruction.

constexpr std::array<std::string_view, 4> StateNames {"seen", "sure", "refused", "failed"};

// A place with a stub.
struct Live {
	uint32_t              offset = 0;
	uint64_t              address = 0;
	StoreForm             form;
	std::atomic<bool>     failed {false};
	std::atomic<uint32_t> stored {0}, compared {0};
	uint64_t              slow_copy = 0; // Where it faults if its page is closed after all.
	// Its stores so far; those that left the page closed, and how many of these another fault followed.
	std::atomic<uint32_t> turns {0}, left_closed {0}, followed {0};
};

// The two copies of the instruction in a stub, by address. Those behind the slow way come right after it.
struct Copy {
	uint64_t address = 0;
	uint32_t live    = 0;
	bool     slow    = false;
};

struct Session {
	Mode                                       mode = Mode::Off;
	std::filesystem::path                      file;
	uint64_t                                   base = 0;
	CodeReader                                 read;
	std::vector<std::pair<uint64_t, uint64_t>> code;
	bool                                       keep_old = false; // The own file cannot be used.

	std::mutex mutex; // Of the book.
	Book       book;

	std::shared_ptr<GuestStorePlan>  plan;
	std::vector<std::unique_ptr<Live>> live; // By the id of the stub.
	std::vector<Copy>                copies;
	std::map<std::string, uint32_t>  left_out;

	Libs::Graphics::FaultSites faults;

	std::atomic<bool>           hurry {false}; // Something the file has to tell at once.
	std::condition_variable_any wake;
	std::jthread                saver; // Last: it ends before what it uses.
};

// Never freed, as threads of the game may be in a stub until the process ends.
std::atomic<Session*>    g_session {nullptr};
std::atomic<const void*> g_watchers {nullptr};
std::atomic<Writer>      g_writer {nullptr};
std::atomic<Opener>      g_opener {nullptr};

// What the stub at hand would do. Its copy of the instruction runs next and faults, unless the page got open.
struct Expected {
	const Live*             live = nullptr;
	uint64_t                address = 0;
	std::array<uint8_t, 32> bytes {};
	GuestRegisters          registers;
	bool                    same_store = false;
};
thread_local Expected t_expected;

// Pages that stubs of this thread left closed or opened just now.
struct Recent {
	uint64_t                              page = UINT64_MAX;
	Live*                                 live = nullptr;
	bool                                  opened = false;
	std::chrono::steady_clock::time_point at;
};
// Within this time a fault counts as one that an open page would have saved. Uploads close pages again sooner or later.
constexpr auto                       Behind = std::chrono::milliseconds(1);
thread_local std::array<Recent, 16>  t_recent;
Recent& RecentOf(uint64_t page) noexcept { return t_recent[page % t_recent.size()]; }
constexpr uint64_t PageOf(uint64_t address) noexcept { return address / Libs::Graphics::TRACKER_PAGE_SIZE; }

bool OnFrameThread() noexcept { return Common::LongFrames::IsWatched(Common::LongFrames::Who::Game); }

bool InCode(const Session& session, uint64_t address, uint64_t size) {
	return std::ranges::any_of(session.code, [&](const auto& segment) {
		return address >= segment.first && address - segment.first < segment.second &&
		       size <= segment.second - (address - segment.first);
	});
}

// 0 if the code cannot be read, which no place has.
uint64_t HashAround(const Session& session, uint64_t address, uint32_t length) {
	for (const auto& [start, size]: session.code) {
		if (address >= start && address - start < size) {
			std::array<uint8_t, MaxLength + 2 * HashedSide> bytes {};
			const auto first = address - std::min(address - start, HashedSide);
			const auto last  = std::min(address + std::min(length, MaxLength) + HashedSide, start + size);
			return session.read && session.read(first, bytes.data(), last - first)
			           ? std::max<uint64_t>(XXH3_64bits(bytes.data(), last - first), 1u)
			           : 0;
		}
	}
	return 0;
}

bool IsTitle(std::string_view text) {
	return text.size() == 9 && std::ranges::all_of(text, [](char c) {
		       return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
	       });
}

bool IsVersion(std::string_view text) {
	return !text.empty() && text.size() <= 16 && text.front() != '.' && text.back() != '.' &&
	       std::ranges::all_of(text, [](char c) { return c == '.' || (c >= '0' && c <= '9'); });
}

void AddTo(uint64_t& sum, uint64_t value) { sum += std::min(value, UINT64_MAX - sum); }

const char* Name(GuestStoreOutcome outcome) {
	switch (outcome) {
		case GuestStoreOutcome::NotDecoded: return "not decoded";
		case GuestStoreOutcome::Room: return "no room";
		case GuestStoreOutcome::Jump: return "a jump goes there";
		case GuestStoreOutcome::Changed: return "code changed";
		case GuestStoreOutcome::Reserved: return "reserved";
		case GuestStoreOutcome::NoSpace: return "no space for stubs";
		default: return "";
	}
}

// The rules that need the instruction only. Also fills its form.
std::string RefusedBy(const Session& session, uint64_t address, StoreForm& form) {
	using X64InstructionEmulator::StoreRefusal;
	thread_local const Session* t_session = nullptr;
	t_session                             = &session;
	const auto readable                   = [](uint64_t vaddr, uint64_t size) {
		return InCode(*t_session, vaddr, size);
	};
	// So that decoding any bytes stays in it.
	if (!InCode(session, address, MaxLength)) {
		return "not in the program";
	}
	switch (X64InstructionEmulator::DescribeStore(address, form)) {
		case StoreRefusal::None: break;
		case StoreRefusal::NotDecoded: return "not decoded";
		case StoreRefusal::Kind: return "kind";
		case StoreRefusal::Stack: return "stack";
		case StoreRefusal::Address: return "address";
	}
	return X64InstructionEmulator::IsLoopStore(address, readable) ? "copy loop" : "";
}

uint64_t AddressOf(const StoreForm& form, const GuestStoreFrame& frame) noexcept {
	uint64_t address = static_cast<uint64_t>(form.displacement);
	if (form.base >= 0) {
		address += frame.Gpr(static_cast<uint32_t>(form.base));
	}
	if (form.index >= 0) {
		address += frame.Gpr(static_cast<uint32_t>(form.index)) * form.scale;
	}
	return address;
}

void BytesOf(const StoreForm& form, const GuestStoreFrame& frame, const uint8_t (*ymm)[32],
             std::array<uint8_t, 32>& bytes) noexcept {
	switch (form.source) {
		case StoreForm::Source::Gpr: {
			const auto value = frame.Gpr(form.reg) >> (8u * form.offset);
			std::memcpy(bytes.data(), &value, sizeof(value));
			break;
		}
		case StoreForm::Source::Immediate: std::memcpy(bytes.data(), &form.immediate, sizeof(form.immediate)); break;
		case StoreForm::Source::Vector: std::memcpy(bytes.data(), ymm[form.reg] + form.offset, form.bytes); break;
	}
}

// Whether the next store of the place should leave its page closed. One in eight does so in any case, to see whether a
// fault follows. A fault costs about half as much again as the opening it ends with, so leaving pages closed pays
// if less than half of them are stored to again. The counts are hints: threads that change them at the same
// time do no harm.
bool StaysClosed(Live& live) noexcept {
	constexpr uint32_t TryEvery = 8, Enough = 8, Most = 256;
	if (live.turns.fetch_add(1, std::memory_order_relaxed) % TryEvery == 0) {
		return true;
	}
	const auto closed   = live.left_closed.load(std::memory_order_relaxed);
	const auto followed = live.followed.load(std::memory_order_relaxed);
	if (closed > Most) [[unlikely]] { // The newest count more.
		live.left_closed.store(closed / 2, std::memory_order_relaxed);
		live.followed.store(followed / 2, std::memory_order_relaxed);
	}
	return closed >= Enough && uint64_t {followed} * 2 < closed;
}

bool OpenPage(Live& live, uint64_t address) noexcept {
	const auto opener = g_opener.load(std::memory_order_relaxed);
	if (opener == nullptr || !opener(live.slow_copy, address)) {
		return false;
	}
	RecentOf(PageOf(address)) = {PageOf(address), &live, true, std::chrono::steady_clock::now()};
	auto& stats               = Libs::Graphics::PerfDiag::GetStats();
	stats.store_site_opened.fetch_add(1, std::memory_order_relaxed);
	stats.store_site_game.fetch_add(OnFrameThread() ? 1u : 0u, std::memory_order_relaxed);
	return true;
}

// by_choice: the page could have been opened. Where the card has written, the next store faults whatever a stub does.
void NoteLeftClosed(Live& live, uint64_t address, bool by_choice) noexcept {
	auto& recent = RecentOf(PageOf(address));
	if (by_choice) {
		recent = {PageOf(address), &live, false, std::chrono::steady_clock::now()};
		live.left_closed.fetch_add(1, std::memory_order_relaxed);
	} else if (recent.page == PageOf(address)) {
		recent.live = nullptr;
	}
	auto& stats = Libs::Graphics::PerfDiag::GetStats();
	stats.store_site_closed.fetch_add(1, std::memory_order_relaxed);
	stats.store_site_game.fetch_add(OnFrameThread() ? 1u : 0u, std::memory_order_relaxed);
}

// A write fault: one that a stub has saved in vain, or that took the place of the one it saved?
void NoteFaultBehind(uint64_t vaddr, const Live* own) noexcept {
	auto& recent = RecentOf(PageOf(vaddr));
	if (recent.live == nullptr || recent.page != PageOf(vaddr)) [[likely]] {
		return;
	}
	auto* const live = std::exchange(recent.live, nullptr);
	if (std::chrono::steady_clock::now() - recent.at > Behind) {
		return;
	}
	auto& stats = Libs::Graphics::PerfDiag::GetStats();
	if (!recent.opened) {
		live->followed.fetch_add(1, std::memory_order_relaxed);
		stats.store_site_moved.fetch_add(1, std::memory_order_relaxed);
	} else if (own == live) {
		stats.store_site_vain.fetch_add(1, std::memory_order_relaxed);
	} else {
		return; // The page was closed again after the store.
	}
	stats.store_site_game_lost.fetch_add(OnFrameThread() ? 1u : 0u, std::memory_order_relaxed);
}

// Called by the stubs if the page is watched. 0: the stub makes the plain store.
uint64_t StoreFromStub(const GuestStoreFrame* frame, const uint8_t (*ymm)[32]) noexcept {
	auto* session = g_session.load(std::memory_order_acquire);
	if (session == nullptr) [[unlikely]] {
		return 0;
	}
	auto& live = *session->live[frame->id];
	if (live.failed.load(std::memory_order_relaxed)) [[unlikely]] {
		return 0;
	}
	const auto address   = AddressOf(live.form, *frame);
	bool       by_choice = true;
	if (session->mode == Mode::Check) [[unlikely]] {
		// One in four takes the way that opens the page, all others fault and are compared. Registers cannot be
		// compared then, but the stub keeps and restores them alike on both ways.
		if (live.turns.fetch_add(1, std::memory_order_relaxed) % 4 == 3 && OpenPage(live, address)) {
			t_expected.live = nullptr;
			return 0;
		}
	} else if (g_opener.load(std::memory_order_relaxed) != nullptr && !StaysClosed(live)) {
		if (OpenPage(live, address)) {
			live.stored.fetch_add(1, std::memory_order_relaxed);
			return 0;
		}
		by_choice = false;
	}
	std::array<uint8_t, 32> bytes {};
	BytesOf(live.form, *frame, ymm, bytes);
	if (session->mode == Mode::Check) [[unlikely]] {
		auto& expected   = t_expected;
		expected.live    = &live;
		expected.address = address;
		expected.bytes   = bytes;
		for (uint32_t i = 0; i < 16; ++i) {
			expected.registers.gpr[i] = frame->Gpr(i);
		}
		expected.registers.flags = frame->flags;
		std::memcpy(expected.registers.ymm, ymm, sizeof(expected.registers.ymm));
		return 0;
	}
	const auto writer = g_writer.load(std::memory_order_relaxed);
	const auto done   = writer != nullptr ? writer(address, bytes.data(), live.form.bytes) : 0;
	if (done == 0) [[unlikely]] {
		return 0;
	}
	if (done < live.form.bytes) [[unlikely]] { // Over the end of a page. The rest may fault, as any store of ours.
		std::memcpy(reinterpret_cast<void*>(address + done), bytes.data() + done, live.form.bytes - done);
	}
	live.stored.fetch_add(1, std::memory_order_relaxed);
	NoteLeftClosed(live, address, by_choice);
	return 1;
}

const Copy* FindCopy(const Session& session, uint64_t pc) noexcept {
	const auto& copies = session.copies;
	if (copies.empty() || pc < copies.front().address || pc > copies.back().address) [[likely]] {
		return nullptr;
	}
	const auto found = std::ranges::lower_bound(copies, pc, {}, &Copy::address);
	return found != copies.end() && found->address == pc ? &*found : nullptr;
}

// The instruction itself, as the emulator reads it, against what the stub was about to store.
void Compare(void* native_context, uint64_t vaddr, Live& live) {
	auto& expected = t_expected;
	if (std::exchange(expected.live, nullptr) != &live) {
		return;
	}
	const bool same_registers = X64InstructionEmulator::HasRegisters(native_context, expected.registers);
	bool       decoded        = false;
	thread_local bool* t_decoded = nullptr;
	t_decoded                    = &decoded;
	expected.same_store          = false;
	// Refuses the store, so nothing is changed.
	(void)X64InstructionEmulator::TryEmulateStore(
	    native_context, vaddr, [](uint64_t address, const void* data, uint64_t size) noexcept {
		    auto& wanted      = t_expected;
		    *t_decoded        = true;
		    wanted.same_store = address == wanted.address && size <= wanted.bytes.size() &&
		                        std::memcmp(data, wanted.bytes.data(), size) == 0;
		    return false;
	    });
	if (same_registers && decoded && expected.same_store) [[likely]] {
		// Zeros everywhere would look the same if registers were mixed up.
		const auto& form  = live.form;
		bool        tells = false;
		for (int i = 0; i < 16; ++i) {
			tells |= i != 4 && i != form.base && i != form.index && expected.registers.gpr[i] != 0;
		}
		if (form.source == StoreForm::Source::Vector) {
			const auto* bytes = &expected.registers.ymm[0][0];
			tells = tells && std::any_of(bytes, bytes + sizeof(expected.registers.ymm), [](uint8_t b) { return b != 0; });
		}
		live.compared.fetch_add(tells ? 1u : 0u, std::memory_order_relaxed);
		return;
	}
	if (!live.failed.exchange(true)) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Store sites: the stub at offset 0x{:x} ({}) differs from its instruction: registers {}, store {}. It "
		    "is not used again\n",
		    live.offset, live.form.kind, same_registers ? "same" : "differ",
		    !decoded ? "not decoded" : expected.same_store ? "same" : "differs"));
		auto* session  = g_session.load();
		session->hurry = true;
		session->wake.notify_all();
	}
}

template <typename T>
bool ReadNumber(std::string_view& line, T& value, int radix) {
	line.remove_prefix(std::min(line.find_first_not_of(' '), line.size()));
	const auto [end, error] = std::from_chars(line.data(), line.data() + line.size(), value, radix);
	if (error != std::errc {}) {
		return false;
	}
	line.remove_prefix(static_cast<size_t>(end - line.data()));
	return line.empty() || line.front() == ' ';
}

bool ReadWord(std::string_view& line, std::string& word) {
	line.remove_prefix(std::min(line.find_first_not_of(' '), line.size()));
	const auto end = std::min(line.find(' '), line.size());
	word           = line.substr(0, end);
	line.remove_prefix(end);
	return !word.empty();
}

// With the mutex of the book.
void Merge(Session& session) {
	for (const auto& site: session.faults.Take()) {
		const auto offset = site.pc - session.base;
		if (!InCode(session, site.pc, 1) || offset > UINT32_MAX) {
			continue;
		}
		auto [found, added] = session.book.places.try_emplace(static_cast<uint32_t>(offset));
		auto& place         = found->second;
		if (added) {
			StoreForm form;
			place.reason = RefusedBy(session, site.pc, form);
			if (session.book.places.size() > MaxPlaces) {
				session.book.places.erase(found);
				continue;
			}
			place.state  = place.reason.empty() ? State::Seen : State::Refused;
			place.length = form.length;
			place.kind   = form.kind != nullptr ? form.kind : "unknown";
			place.hash   = HashAround(session, site.pc, form.length);
		}
		AddTo(place.faults, site.count);
		AddTo(place.frame, site.game);
		AddTo(place.opened, site.opened);
	}
	for (const auto& live: session.live) {
		const auto found = session.book.places.find(live->offset);
		if (found == session.book.places.end()) {
			continue;
		}
		auto& place = found->second;
		AddTo(place.stored, live->stored.exchange(0, std::memory_order_relaxed));
		const auto compared = live->compared.exchange(0, std::memory_order_relaxed);
		AddTo(place.compared, compared);
		if (live->failed.load(std::memory_order_relaxed)) {
			place.state  = State::Failed;
			place.reason = "differs";
		} else if (compared != 0 && place.compared >= MinCompared) {
			place.state = State::Sure;
			place.reason.clear();
		}
	}
}

void SaveLoop(const std::stop_token& stop, Session& session) {
	std::mutex       waiting;
	std::unique_lock lock(waiting);
	while (!stop.stop_requested()) {
		(void)session.wake.wait_for(lock, stop, SaveEvery, [&] { return session.hurry.exchange(false); });
		Save();
	}
}

} // namespace

std::string FileName(std::string_view title, std::string_view version) {
	return IsTitle(title) && IsVersion(version) ? fmt::format("{}_{}{}", title, version, Extension) : std::string {};
}

std::string Book::Text() const {
	auto text = fmt::format("{}\ntitle {}\nversion {}\n", Header, title, version);
	for (const auto hash: merged) {
		fmt::format_to(std::back_inserter(text), "merged {:016x}\n", hash);
	}
	text += "# offset, bytes, instruction, hash of the code around it, faults, on the frame thread, that opened a page, "
	        "stored by the stub, compared, state, reason\n";
	for (const auto& [offset, place]: places) {
		fmt::format_to(std::back_inserter(text), "{:x} {} {} {:016x} {} {} {} {} {} {}{}{}\n", offset, place.length,
		               place.kind, place.hash, place.faults, place.frame, place.opened, place.stored, place.compared,
		               StateNames[static_cast<size_t>(place.state)], place.reason.empty() ? "" : " ", place.reason);
	}
	fmt::format_to(std::back_inserter(text), "end {}\n", places.size());
	return text;
}

std::optional<Book> Book::Read(std::string_view text, std::string& why) {
	Book       book;
	size_t     number = 0;
	const auto odd    = [&](std::string_view what) {
		why = fmt::format("{} in line {}", what, number);
		return std::nullopt;
	};
	if (text.size() > MaxFileBytes) {
		return odd("too many bytes");
	}
	bool end = false;
	while (!text.empty()) {
		const auto length = text.find('\n');
		++number;
		if (length == std::string_view::npos || length > MaxLine) {
			return odd("no end of the line");
		}
		auto line = text.substr(0, length);
		text.remove_prefix(length + 1);
		if (line.ends_with('\r')) {
			line.remove_suffix(1);
		}
		if (end) {
			return odd("more after the end");
		}
		if (number == 1) {
			if (line != Header) {
				why = fmt::format("format \"{}\" expected, another one found", Header); // Any bytes: not shown.
				return std::nullopt;
			}
			continue;
		}
		if (number == 2) {
			if (!line.starts_with("title ") || !IsTitle(line.substr(6))) {
				return odd("no title");
			}
			book.title = line.substr(6);
			continue;
		}
		if (number == 3) {
			if (!line.starts_with("version ") || !IsVersion(line.substr(8))) {
				return odd("no version");
			}
			book.version = line.substr(8);
			continue;
		}
		if (line.empty() || line.starts_with('#')) {
			continue;
		}
		if (line.starts_with("merged ")) {
			line.remove_prefix(7);
			uint64_t hash = 0;
			if (!ReadNumber(line, hash, 16) || !line.empty() || book.merged.size() == MaxMerged) {
				return odd("a bad hash");
			}
			book.merged.push_back(hash);
			continue;
		}
		if (line.starts_with("end ")) {
			line.remove_prefix(4);
			size_t count = 0;
			if (!ReadNumber(line, count, 10) || !line.empty() || count != book.places.size()) {
				return odd("another number of places");
			}
			end = true;
			continue;
		}
		uint32_t    offset = 0;
		Place       place;
		std::string state;
		if (!ReadNumber(line, offset, 16) || !ReadNumber(line, place.length, 10) || !ReadWord(line, place.kind) ||
		    !ReadNumber(line, place.hash, 16) || !ReadNumber(line, place.faults, 10) ||
		    !ReadNumber(line, place.frame, 10) || !ReadNumber(line, place.opened, 10) ||
		    !ReadNumber(line, place.stored, 10) || !ReadNumber(line, place.compared, 10) || !ReadWord(line, state)) {
			return odd("a bad place");
		}
		const auto known = std::ranges::find(StateNames, state);
		line.remove_prefix(std::min<size_t>(line.size(), 1));
		place.reason = line;
		const auto letters = [](std::string_view word, bool digits) {
			return std::ranges::all_of(word, [&](char c) {
				return (c >= 'a' && c <= 'z') || (digits ? c >= '0' && c <= '9' : c == ' ');
			});
		};
		if (known == StateNames.end() || place.length > MaxLength || place.kind.size() > 16 ||
		    !letters(place.kind, true) || place.reason.size() > 32 || !letters(place.reason, false)) {
			return odd("a bad place");
		}
		place.state = static_cast<State>(known - StateNames.begin());
		if (book.places.size() == MaxPlaces) {
			return odd("too many places");
		}
		if (!book.places.try_emplace(offset, std::move(place)).second) {
			return odd("a place twice");
		}
	}
	if (!end) {
		return odd("no end");
	}
	return book;
}

void Book::Add(const Book& other) {
	for (const auto& [offset, theirs]: other.places) {
		if (places.size() >= MaxPlaces && !places.contains(offset)) {
			continue;
		}
		const auto [found, added] = places.try_emplace(offset, theirs);
		auto& ours                = found->second;
		if (added || ours.hash != theirs.hash) {
			continue; // Other code: ours stays.
		}
		AddTo(ours.faults, theirs.faults);
		AddTo(ours.frame, theirs.frame);
		AddTo(ours.opened, theirs.opened);
		AddTo(ours.stored, theirs.stored);
		AddTo(ours.compared, theirs.compared);
		if (ours.state == State::Failed || theirs.state == State::Failed) {
			ours.state  = State::Failed;
			ours.reason = "differs";
		} else if (theirs.state == State::Sure) {
			ours.state = State::Sure;
			ours.reason.clear();
		}
	}
}

namespace {

std::optional<std::string> ReadFile(const std::filesystem::path& file) {
	std::error_code error;
	const auto      size = std::filesystem::file_size(file, error);
	if (error || size > MaxFileBytes) {
		return std::nullopt;
	}
	std::ifstream in(file, std::ios::binary);
	std::string   text(static_cast<size_t>(size), '\0');
	if (!in.read(text.data(), static_cast<std::streamsize>(size))) {
		return std::nullopt;
	}
	return text;
}

// The book of a file if it is for this game. Else says why not, in one line.
std::optional<Book> Use(const Session& session, const std::filesystem::path& file, const std::optional<std::string>& text) {
	std::string why  = "it cannot be read, or is too large";
	auto        book = text ? Book::Read(*text, why) : std::nullopt;
	if (book && book->title != session.book.title) {
		why = fmt::format("title {} expected, {} found", session.book.title, book->title);
		book.reset();
	}
	if (book && book->version != session.book.version) {
		why = fmt::format("version {} expected, {} found", session.book.version, book->version);
		book.reset();
	}
	if (!book) {
		Log::WriteToConsoleAndLog(fmt::format("Store sites: nothing of the file {} is used: {}\n",
		                                      Common::PathToString(file.filename()), why));
	}
	return book;
}

// Files that other players made, each only once.
void AddOthers(Session& session, const std::filesystem::path& folder) {
	const auto                         own = Common::PathToString(session.file.filename());
	const auto                         begin = own.substr(0, own.size() - Extension.size());
	std::vector<std::filesystem::path> files;
	std::error_code                    error;
	for (std::filesystem::directory_iterator at(folder, error), last; !error && at != last; at.increment(error)) {
		const auto name = Common::PathToString(at->path().filename());
		if (name != own && name.size() > own.size() && name.starts_with(begin) && name.ends_with(Extension) &&
		    std::isalnum(static_cast<unsigned char>(name[begin.size()])) == 0) {
			files.push_back(at->path());
		}
	}
	std::ranges::sort(files);
	files.resize(std::min(files.size(), MaxOthers));
	for (const auto& file: files) {
		const auto text = ReadFile(file);
		const auto hash = text ? XXH3_64bits(text->data(), text->size()) : 0;
		if (text && std::ranges::find(session.book.merged, hash) != session.book.merged.end()) {
			continue;
		}
		auto other = Use(session, file, text);
		if (!other || session.book.merged.size() == MaxMerged) {
			continue;
		}
		const auto all = other->places.size();
		std::erase_if(other->places, [&](const auto& entry) {
			const auto& [offset, place] = entry;
			const auto address          = session.base + offset;
			return !InCode(session, address, std::max(place.length, 1u)) || place.hash == 0 ||
			       HashAround(session, address, place.length) != place.hash;
		});
		session.book.Add(*other);
		session.book.merged.push_back(hash);
		Log::WriteToConsoleAndLog(fmt::format("Store sites: {} of {} places of the file {} are taken over\n",
		                                      other->places.size(), all,
		                                      Common::PathToString(file.filename())));
	}
}

} // namespace

void Open(Mode mode, uint32_t limit, const std::filesystem::path& folder, const GameCode& game,
          const std::filesystem::path& shipped) {
	if (mode == Mode::Off || g_session.load() != nullptr) {
		return;
	}
	const auto name = FileName(game.title, game.version);
	if (name.empty()) {
		Log::WriteToConsoleAndLog("Store sites: off, as the title or version of the game is not known\n");
		return;
	}
	auto* session = new Session;
	session->mode = mode;
	session->file = folder / name;
	session->base = game.base;
	session->read = game.read;
	session->code.assign(game.code.begin(), game.code.end());
	session->book.title   = game.title;
	session->book.version = game.version;

	if (std::error_code error; std::filesystem::exists(session->file, error)) {
		if (auto book = Use(*session, session->file, ReadFile(session->file))) {
			session->book = std::move(*book);
		} else {
			session->keep_old = true;
		}
	}
	AddOthers(*session, folder);
	if (!shipped.empty()) {
		AddOthers(*session, shipped);
	}
	for (auto& [offset, place]: session->book.places) {
		if (place.state == State::Sure && place.compared < MinCompared) {
			place.state = State::Seen;
		}
	}
	const auto base = game.base;

	// The rules again, whatever a file says.
	struct Wanted {
		uint32_t offset;
		uint64_t frame, faults;
	};
	std::vector<Wanted> wanted;
	if (mode != Mode::Record) {
		for (auto& [offset, place]: session->book.places) {
			if (place.state == State::Failed) {
				session->left_out["failed the check"]++;
				continue;
			}
			StoreForm  form;
			const auto address = base + offset;
			auto       reason  = RefusedBy(*session, address, form);
			if (reason.empty() && place.hash == 0) {
				reason = "code not readable";
			}
			if (reason.empty() && (form.length != place.length || form.kind != place.kind ||
			                       HashAround(*session, address, form.length) != place.hash)) {
				reason = "code changed";
			}
			if (!reason.empty()) {
				place.state  = State::Refused;
				place.reason = reason;
				session->left_out[reason]++;
			} else if (mode == Mode::On && place.state != State::Sure) {
				session->left_out["not checked"]++;
			} else {
				wanted.push_back({offset, place.frame, place.faults});
			}
		}
	}
	std::ranges::sort(wanted, [](const Wanted& a, const Wanted& b) {
		return std::pair(a.frame, a.faults) > std::pair(b.frame, b.faults);
	});
	if (wanted.size() > limit) {
		session->left_out["over the limit"] += static_cast<uint32_t>(wanted.size() - limit);
		wanted.resize(limit);
	}
	std::vector<GuestStoreSite> sites;
	for (const auto& want: wanted) {
		auto& live    = *session->live.emplace_back(std::make_unique<Live>());
		live.offset   = want.offset;
		live.address  = base + want.offset;
		(void)X64InstructionEmulator::DescribeStore(live.address, live.form);
		sites.push_back({.address = live.address, .id = static_cast<uint32_t>(sites.size()), .form = live.form});
	}
	if (!sites.empty()) {
		session->plan = PlanGuestStores(game.code, game.function_starts, std::move(sites));
	}
	g_session.store(session, std::memory_order_release);
	session->saver = std::jthread([session](const std::stop_token& stop) { SaveLoop(stop, *session); });
	static const bool at_exit = std::at_quick_exit([] { Save(); }) == 0;
	(void)at_exit;
	if (mode == Mode::Record) {
		Log::WriteToConsoleAndLog(fmt::format("Store sites: records the game's faulting stores, {} known so far\n",
		                                      session->book.places.size()));
	}
}

void Patch(Segments reserved, Segments written) {
	auto* session = g_session.load();
	if (session == nullptr || session->mode == Mode::Record) {
		return;
	}
	uint32_t patched = 0;
	if (session->plan != nullptr) {
		PatchGuestStores(*session->plan, {.watchers = &g_watchers, .store = StoreFromStub}, reserved, written);
		std::scoped_lock lock(session->mutex);
		for (const auto& site: GuestStoreSites(*session->plan)) {
			if (site.outcome == GuestStoreOutcome::Patched) {
				patched++;
				session->copies.push_back({site.open_copy, site.id, false});
				session->copies.push_back({site.slow_copy, site.id, true});
				session->live[site.id]->slow_copy = site.slow_copy;
				continue;
			}
			const std::string reason = Name(site.outcome);
			session->left_out[reason]++;
			// Others may patch the code differently next time, so a sure place stays one.
			if (auto& place = session->book.places.at(session->live[site.id]->offset); place.state == State::Seen) {
				place.state  = State::Refused;
				place.reason = reason;
			}
		}
		std::ranges::sort(session->copies, {}, &Copy::address);
	}
	std::string left;
	uint32_t    count = 0;
	for (const auto& [reason, places]: session->left_out) {
		fmt::format_to(std::back_inserter(left), "{}{} {}", left.empty() ? ": " : ", ", reason, places);
		count += places;
	}
	Log::WriteToConsoleAndLog(fmt::format("Store sites: {} stores of the game patched{}, {} left out{}\n", patched,
	                                      session->mode == Mode::Check ? " and compared" : "", count, left));
}

Mode Current() noexcept {
	const auto* session = g_session.load(std::memory_order_relaxed);
	return session != nullptr ? session->mode : Mode::Off;
}

void Save() {
	auto* session = g_session.load();
	if (session == nullptr) {
		return;
	}
	std::scoped_lock lock(session->mutex);
	Merge(*session);
	if (session->book.places.empty()) {
		return;
	}
	std::error_code error;
	std::filesystem::create_directories(session->file.parent_path(), error);
	if (std::exchange(session->keep_old, false)) {
		auto old = session->file;
		old += ".old";
		std::filesystem::rename(session->file, old, error);
	}
	auto temporary = session->file;
	temporary += ".tmp";
	{
		std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
		out << session->book.Text();
		if (!out.flush()) {
			return;
		}
	}
	std::filesystem::rename(temporary, session->file, error);
}

void Close() {
	auto* session = g_session.load();
	if (session == nullptr) {
		return;
	}
	session->saver.request_stop();
	session->saver.join();
	g_session.store(nullptr);
	// shortcut: the session itself stays in memory, see g_session.
}

void SetWatchers(const void* table) noexcept {
	if (g_watchers.load(std::memory_order_relaxed) != table) [[unlikely]] {
		g_watchers.store(table, std::memory_order_release);
	}
}

void SetWriter(Writer writer) noexcept { g_writer.store(writer, std::memory_order_relaxed); }

void SetOpener(Opener opener) noexcept { g_opener.store(opener, std::memory_order_relaxed); }

FaultScope::FaultScope(void* native_context, uint64_t pc, uint64_t vaddr) noexcept {
	auto* session = g_session.load(std::memory_order_acquire);
	if (session == nullptr) [[likely]] {
		return;
	}
	m_pc             = pc;
	const Live* own  = nullptr;
	const auto* copy = FindCopy(*session, pc);
	if (copy != nullptr) {
		own = session->live[copy->live].get();
	}
	NoteFaultBehind(vaddr, own);
	if (copy != nullptr) {
		auto& live = *session->live[copy->live];
		m_pc       = live.address;
		if (copy->slow && session->mode == Mode::Check) {
			Compare(native_context, vaddr, live);
		}
	}
}

FaultScope::~FaultScope() {
	if (m_pc == 0) [[likely]] {
		return;
	}
	if (auto* session = g_session.load(std::memory_order_acquire);
	    session != nullptr && InCode(*session, m_pc, 1)) {
		session->faults.Note(m_pc, Common::LongFrames::IsWatched(Common::LongFrames::Who::Game), m_opened);
	}
}

} // namespace Loader::StoreSites
