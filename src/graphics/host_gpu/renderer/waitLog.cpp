#include "graphics/host_gpu/renderer/waitLog.h"

#include "common/threads.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace Libs::Graphics::WaitLog {
namespace {

struct Range {
	uint64_t end = 0;
	Writer   writer;
};

struct Submitted {
	uint64_t tick  = 0;
	uint64_t items = 0; // Begun before the submission was made.
};

constexpr size_t   Queues = 128;
constexpr uint64_t Page   = 4096;

// The addresses a shader of the watched queues wrote through one binding, by frame.
struct Output {
	struct Seen {
		uint64_t size  = 0;
		uint64_t frame = 0;
	};
	std::map<uint64_t, Seen> addresses;
	std::set<uint64_t>       now, last; // In the current frame and in the one before it with any.
	uint64_t                 frames = 0, changed = 0;
};

struct State {
	std::mutex                            mutex;
	std::FILE*                            file = nullptr;
	std::string                           buffer;
	uint32_t                              lines = 0;
	const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
	uint64_t                              frame = 0; // SuspendPoints so far.
	int                                   main_thread = 0;
	uint64_t                              items = 0;
	std::map<uint64_t, Range>             writes; // By first byte, apart from each other.
	std::array<Submitted, 8192>           submitted {};
	MasterSemaphore*                      master = nullptr;
	// The rest is for KYTY_WAIT_LOG_TOUCH.
	std::bitset<Queues>                   watched;
	std::array<uint32_t, Queues>          releases {}, given {};
	std::map<std::pair<uint64_t, uint32_t>, Output> outputs; // By shader and binding.
	std::map<uint64_t, std::array<uint64_t, 2>>     beside_bytes;    // Loads, stores by 64 KB block.
	std::array<uint64_t, 4>               pages {}; // Output pages at frame ends, by WatchKind.
	std::array<uint64_t, 2>               touches {};

	State() {
		if (const char* list = std::getenv("KYTY_WAIT_LOG_TOUCH"); list != nullptr) {
			while (*list != '\0') {
				char*      end   = nullptr;
				const auto queue = std::strtoul(list, &end, 10);
				if (end == list || queue >= Queues) {
					std::fprintf(stderr, "KYTY_WAIT_LOG_TOUCH: ignored '%s'\n", list);
					break;
				}
				watched.set(queue);
				list = *end == ',' ? end + 1 : end;
			}
		}
		file = std::fopen(std::getenv("KYTY_WAIT_LOG"), "wb");
		if (file == nullptr) {
			std::fprintf(stderr, "KYTY_WAIT_LOG: cannot open the file\n");
			return;
		}
		buffer = "ns,frame,thread,name,main,source,pc,address,size,wait_ns,serve_ns,request_ns,"
		         "card_ns,copy_ns,submitted,tick,writer,shader,kind,queue,before,after,age_ns,finished,"
		         "labelled,old,new\n";
	}
	// Under the mutex.
	void Write() {
		if (file != nullptr && !buffer.empty()) {
			std::fwrite(buffer.data(), 1, buffer.size(), file);
			std::fflush(file);
		}
		buffer.clear();
		lines = 0;
	}
	// Under the mutex. All of it so far, over the last one.
	void Summarize() const {
		if (!g_touch) {
			return;
		}
		std::FILE* out = std::fopen((std::string(std::getenv("KYTY_WAIT_LOG")) + ".summary.txt").c_str(), "wb");
		if (out == nullptr) {
			return;
		}
		const auto all = pages[0] + pages[1] + pages[2] + pages[3];
		const auto share = [all](uint64_t n) { return all != 0 ? 100.0 * static_cast<double>(n) / static_cast<double>(all) : 0.0; };
		std::fprintf(out, "frames %" PRIu64 ", loads logged %" PRIu64 ", stores logged %" PRIu64 "\n", frame,
		             touches[0], touches[1]);
		std::fprintf(out,
		             "output pages at frame ends: %" PRIu64 " sampled, %.1f%% open (loads and stores unseen), "
		             "%.1f%% readable (loads unseen)\n",
		             all, share(pages[0]), share(pages[1]));
		std::map<uint64_t, std::string> shaders;
		for (const auto& [key, output]: outputs) {
			auto& line = shaders[key.first];
			char  text[96];
			std::snprintf(text, sizeof(text), " | binding %u: %zu addresses, changed in %" PRIu64 " of %" PRIu64 " frames:",
			              key.second, output.addresses.size(), output.changed, output.frames);
			line += text;
			uint32_t listed = 0;
			for (const auto& [address, seen]: output.addresses) {
				if (frame - seen.frame > 8 || listed++ == 8) {
					continue;
				}
				std::snprintf(text, sizeof(text), " 0x%" PRIx64 "+0x%" PRIx64, address, seen.size);
				line += text;
			}
		}
		for (const auto& [shader, line]: shaders) {
			std::fprintf(out, "shader 0x%016" PRIx64 "%s\n", shader, line.c_str());
		}
		for (const auto& [block, count]: beside_bytes) {
			std::fprintf(out, "other bytes on written pages, block 0x%" PRIx64 ": %" PRIu64 " loads, %" PRIu64 " stores\n",
			             block, count[0], count[1]);
		}
		std::fclose(out);
	}
	~State() {
		Summarize();
		Write();
		if (file != nullptr) {
			std::fclose(file);
			file = nullptr;
		}
	}
	State(const State&)            = delete;
	State& operator=(const State&) = delete;
};

State& Get() {
	static State state;
	return state;
}

// The guest's name of this thread, empty for the emulator's own.
const std::string& ThreadName() {
	static thread_local std::string name;
	if (name.empty()) {
		if (auto self = LibKernel::PthreadSelfOrNull(); self != nullptr) {
			char text[64] {};
			if (LibKernel::PthreadGetname(self, text) == 0) {
				name = text;
				std::ranges::replace_if(name, [](char c) { return c == ',' || c == '"' || c == '\n'; }, '_');
			}
		}
	}
	return name;
}

bool IsDispatchOfWatched(const State& state, const Writer& writer) {
	return writer.compute && writer.kind == static_cast<uint8_t>(PerfDiag::Writer::Shader) &&
	       writer.queue < Queues && state.watched.test(writer.queue);
}

// Under the mutex: the noted writes over [begin, end).
template <typename Function>
void ForWrites(const State& state, uint64_t begin, uint64_t end, Function&& function) {
	const auto& map = state.writes;
	auto        it  = map.upper_bound(begin);
	if (it != map.begin() && std::prev(it)->second.end > begin) {
		--it;
	}
	for (; it != map.end() && it->first < end; ++it) {
		function(it->second.writer);
	}
}

std::optional<Writer> LatestWatched(const State& state, uint64_t begin, uint64_t end) {
	std::optional<Writer> last;
	ForWrites(state, begin, end, [&](const Writer& writer) {
		if (IsDispatchOfWatched(state, writer) && (!last || writer.item >= last->item)) {
			last = writer;
		}
	});
	return last;
}

} // namespace

void NoteSuspendPoint() {
	auto&           state = Get();
	std::lock_guard lock(state.mutex);
	state.main_thread = Common::Thread::GetThreadIdUnique();
	if (g_touch) [[unlikely]] {
		// Where the outputs of the last frames are open, accesses go unseen.
		std::set<uint64_t> pages;
		for (auto& [key, output]: state.outputs) {
			if (!output.now.empty()) {
				output.changed += !output.last.empty() && output.now != output.last ? 1 : 0;
				++output.frames;
				output.last = std::exchange(output.now, {});
			}
			for (const auto& [address, seen]: output.addresses) {
				if (state.frame - seen.frame <= 8) {
					for (auto page = address & ~(Page - 1); page < address + seen.size; page += Page) {
						pages.insert(page);
					}
				}
			}
		}
		for (const auto page: pages) {
			++state.pages[static_cast<size_t>(LibKernel::Memory::PageWatchState(page, Page))];
		}
	}
	++state.frame;
	state.Write();
	if (state.frame % 512 == 0) {
		state.Summarize(); // The game may be closed without an exit.
	}
}

void NoteItem() {
	auto&           state = Get();
	std::lock_guard lock(state.mutex);
	++state.items;
}

void NoteSubmit(uint64_t tick, MasterSemaphore& master) {
	auto&           state = Get();
	std::lock_guard lock(state.mutex);
	state.master = &master;
	state.submitted[tick % state.submitted.size()] = {tick, state.items};
}

void NoteWrite(uint64_t vaddr, uint64_t size, uint64_t tick, uint32_t queue) {
	if (size == 0) {
		return;
	}
	auto&           state = Get();
	std::lock_guard lock(state.mutex);
	const bool      shader = PerfDiag::g_writer == PerfDiag::Writer::Shader;
	const Writer    writer {.shader  = shader ? PerfDiag::g_writer_hash : 0,
	                        .item    = state.items,
	                        .tick    = tick,
	                        .queue   = queue,
	                        .kind    = static_cast<uint8_t>(PerfDiag::g_writer),
	                        .compute = t_compute,
	                        .release  = queue < Queues ? state.releases[queue] : 0,
	                        .recorded = g_touch ? std::chrono::steady_clock::now()
	                                            : std::chrono::steady_clock::time_point {}};
	if (g_touch && IsDispatchOfWatched(state, writer)) [[unlikely]] {
		auto& output = state.outputs[{writer.shader, t_binding}];
		auto& seen   = output.addresses[vaddr];
		seen         = {std::max(seen.size, size), state.frame};
		output.now.insert(vaddr);
	}
	const auto      end = vaddr + size;
	auto&           map = state.writes;
	// Cut what this write covers out of the earlier ones.
	auto it = map.lower_bound(vaddr);
	if (it != map.begin()) {
		auto& [begin, before] = *std::prev(it);
		if (before.end > vaddr) {
			if (before.end > end) {
				map.emplace(end, before);
			}
			before.end = vaddr;
		}
	}
	it = map.lower_bound(vaddr);
	while (it != map.end() && it->first < end) {
		if (it->second.end > end) {
			map.emplace(end, it->second);
		}
		it = map.erase(it);
	}
	map.emplace(vaddr, Range {end, writer});
}

std::optional<Writer> Find(uint64_t vaddr, uint64_t size) {
	auto&                 state = Get();
	std::lock_guard       lock(state.mutex);
	std::optional<Writer> last;
	ForWrites(state, vaddr, vaddr + std::max<uint64_t>(size, 1), [&](const Writer& writer) {
		if (!last || writer.item >= last->item) {
			last = writer;
		}
	});
	return last;
}

bool Watches(uint64_t vaddr, uint64_t size) {
	auto&           state = Get();
	std::lock_guard lock(state.mutex);
	const auto      end = (vaddr + std::max<uint64_t>(size, 1) + Page - 1) & ~(Page - 1);
	return LatestWatched(state, vaddr & ~(Page - 1), end).has_value();
}

void NoteRelease(uint32_t queue) {
	auto&           state = Get();
	std::lock_guard lock(state.mutex);
	if (queue < Queues) {
		++state.releases[queue];
	}
}

void NoteGiven(uint32_t queue) {
	auto&           state = Get();
	std::lock_guard lock(state.mutex);
	if (queue < Queues) {
		++state.given[queue];
	}
}

Touch::Touch(bool store, uint64_t vaddr, const void* data) noexcept
    : m_store(store), m_address(vaddr), m_data(data) {
	t_touching[m_store] = true;
	if (uint32_t old = 0; m_store && LibKernel::Memory::TryReadBacking(vaddr, &old, sizeof(old))) {
		m_old = old;
	}
}

void Touch::Done(uint64_t size) const {
	if (size == 0 || GuestGpu::IsGpuThread() || LibKernel::PthreadSelfOrNull() == nullptr) {
		return;
	}
	Wait wait {.start   = std::chrono::steady_clock::now(),
	           .source  = m_store ? "touch_store" : "touch_load",
	           .address = m_address,
	           .size    = size};
	MasterSemaphore* master = nullptr;
	{
		auto&           state = Get();
		std::lock_guard lock(state.mutex);
		wait.writer = LatestWatched(state, m_address, m_address + size);
		if (!wait.writer) {
			if (LatestWatched(state, m_address & ~(Page - 1), (m_address & ~(Page - 1)) + Page)) {
				++state.beside_bytes[m_address & ~uint64_t {0xffff}][m_store];
			}
			return;
		}
		++state.touches[m_store];
		master        = state.master;
		wait.labelled = state.given[wait.writer->queue] > wait.writer->release;
	}
	wait.age_ns = NsBetween(wait.writer->recorded, wait.start);
	if (master != nullptr) {
		master->Refresh();
		wait.finished = master->IsFinished(wait.writer->tick);
	}
	wait.old_value = m_old;
	if (m_data != nullptr) {
		// A shorter store leaves the rest of the old bytes.
		uint32_t value = m_old.value_or(0);
		std::memcpy(&value, m_data, std::min<uint64_t>(size, sizeof(value)));
		wait.new_value = value;
	}
	Log(wait);
}

void Log(const Wait& wait) {
	const auto now    = std::chrono::steady_clock::now();
	const auto thread = Common::Thread::GetThreadIdUnique();
	const auto& name  = ThreadName();
	auto&       state = Get();
	std::lock_guard lock(state.mutex);

	const auto number = [](const std::optional<uint64_t>& value) {
		return value ? std::to_string(*value) : std::string {};
	};
	const auto flag = [](const std::optional<bool>& value) {
		return std::string(value ? (*value ? "1" : "0") : "");
	};
	const auto bytes = [](const std::optional<uint32_t>& value) {
		char text[16] {};
		if (value) {
			std::snprintf(text, sizeof(text), "0x%08" PRIx32, *value);
		}
		return std::string(text);
	};
	std::string writer_columns = ",,,,,"; // tick,writer,shader,kind,queue
	std::optional<uint64_t> before, after;
	if (const auto& writer = wait.writer; writer) {
		constexpr std::array Names {"unknown", "shader", "fill", "copy", "image", "merge"};
		const bool           shader = writer->kind == static_cast<uint8_t>(PerfDiag::Writer::Shader);
		char                 hash[24] {};
		if (shader) {
			std::snprintf(hash, sizeof(hash), "0x%016" PRIx64, writer->shader);
		}
		writer_columns = std::to_string(writer->tick) + ',' +
		                 (writer->kind < Names.size() ? Names[writer->kind] : "unknown") + ',' + hash +
		                 ',' + (shader ? (writer->compute ? "dispatch" : "draw") : "") + ',' +
		                 std::to_string(writer->queue) + ',';
		const auto at = [&](uint64_t tick) -> const Submitted* {
			const auto& entry = state.submitted[tick % state.submitted.size()];
			return tick != 0 && entry.tick == tick ? &entry : nullptr;
		};
		if (const auto* own = at(writer->tick); own != nullptr && own->items >= writer->item) {
			after = own->items - writer->item;
			// A shader's write belongs to the item itself, a fill or copy comes behind it.
			if (const auto* last = at(writer->tick - 1);
			    last != nullptr && writer->item >= last->items + (shader ? 1 : 0)) {
				before = writer->item - last->items - (shader ? 1 : 0);
			}
		}
	}
	char      line[512];
	const int len = std::snprintf(
	    line, sizeof(line),
	    "%" PRIu64 ",%" PRIu64 ",%d,%s,%s,%s,", NsBetween(state.start, wait.start), state.frame, thread,
	    name.c_str(), state.main_thread == 0 ? "" : (thread == state.main_thread ? "1" : "0"),
	    wait.source);
	state.buffer.append(line, static_cast<size_t>(std::clamp(len, 0, static_cast<int>(sizeof(line)) - 1)));
	if (t_pc != 0) {
		std::snprintf(line, sizeof(line), "0x%" PRIx64, t_pc);
		state.buffer += line;
	}
	std::snprintf(line, sizeof(line), ",0x%" PRIx64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",",
	              wait.address, wait.size, NsBetween(wait.start, now), wait.serve_ns, wait.request_ns);
	state.buffer += line;
	state.buffer += number(wait.card_ns) + ',' + number(wait.copy_ns) + ',' +
	                flag(wait.submitted) + ',' + writer_columns +
	                number(before) + ',' + number(after) + ',' + number(wait.age_ns) + ',' + flag(wait.finished) +
	                ',' + flag(wait.labelled) + ',' + bytes(wait.old_value) + ',' + bytes(wait.new_value) + '\n';
	if (++state.lines >= 64) {
		state.Write();
	}
}

void Flush() {
	auto&           state = Get();
	std::lock_guard lock(state.mutex);
	state.Summarize();
	state.Write();
}

} // namespace Libs::Graphics::WaitLog
