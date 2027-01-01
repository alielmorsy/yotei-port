#include "graphics/host_gpu/renderer/dispatchRepeats.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/drawStats.h"
#include "graphics/host_gpu/renderer/gpuTimer.h"
#include "graphics/host_gpu/renderer/perfLog.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics::DispatchRepeats {

namespace {

constexpr uint32_t Slots       = 1u << 14u; // Two frames of dispatches that all differ.
constexpr uint32_t Probes      = 8;
constexpr uint32_t ShaderSlots = 512;
constexpr size_t   MaxShaders  = 10; // Printed.
// What an earlier dispatch read is kept up to here, which bounds the memory.
constexpr size_t   MaxRanges = 32, MaxWords = 64;
// Odd, so that lists which repeat a few dispatches are not always timed at the same one.
constexpr uint32_t TimedInterval = 17;
constexpr double   LongestNs     = 250'000; // Beyond, the thread waited or was off its core.
constexpr size_t   Parts         = static_cast<size_t>(Part::Count);
using Clock                      = std::chrono::steady_clock;
constexpr std::array<const char*, Parts - 1u> PartNames {
    "run",     "thread",     "requests", "submit",   "finished", "tables", "images",
    "buffers", "page table", "writes",   "barriers", "commands", "rest"};
static_assert(static_cast<size_t>(Part::Own) == PartNames.size());
constexpr double SlowNs = 300'000;

struct Earlier {
	uint64_t               key     = 0;
	uint64_t               content = 0;
	uint32_t               frame   = 0; // 0 if the slot is free.
	bool                   known   = false; // Whether read holds all it read.
	TableReadAhead::Origin read;
};

struct ShaderCounts {
	uint64_t hash = 0;
	Counts   counts;
};

// Of one shader, by whether another thread had prepared the dispatch.
struct Cost {
	std::array<uint32_t, 2>                    times {};
	std::array<std::array<uint64_t, Parts>, 2> ticks {};

	void Add(const Cost& other) {
		for (size_t way = 0; way < times.size(); ++way) {
			times[way] += other.times[way];
			for (size_t i = 0; i < Parts; ++i) ticks[way][i] += other.ticks[way][i];
		}
	}
	[[nodiscard]] uint32_t Times() const { return times[0] + times[1]; }
	[[nodiscard]] uint64_t Of(Part part) const {
		return ticks[0][static_cast<size_t>(part)] + ticks[1][static_cast<size_t>(part)];
	}
	// Without what COMMAND_THREAD counts elsewhere.
	[[nodiscard]] uint64_t Sum(size_t way) const {
		uint64_t sum = 0;
		for (size_t i = 0; i < Parts; ++i) {
			const auto part = static_cast<Part>(i);
			if (part != Part::Thread && part != Part::Requests && part != Part::PageTable) sum += ticks[way][i];
		}
		return sum;
	}
	[[nodiscard]] uint64_t Sum() const { return Sum(0) + Sum(1); }
};

struct State {
	std::vector<Earlier>                                     earlier = std::vector<Earlier>(Slots);
	std::array<ShaderCounts, ShaderSlots>                    shaders {};
	ShaderCounts                                             other_shaders; // Without a place above.
	Counts                                                   total;
	std::array<uint64_t, static_cast<size_t>(NotNoted::Count)> not_noted {};
	std::vector<uint32_t>                                    words; // Scratch.
	uint32_t                                                 frame  = 2;
	uint32_t                                                 frames = 0; // Since the last print.
	uint32_t                                                 lost   = 0; // Dropped while they still counted.
	// Of the timed ones.
	std::array<uint64_t, Parts>                              ticks {};
	uint64_t                                                 marks = 0;
	uint32_t                                                 timed = 0, too_long = 0, calls = 0;
	std::unordered_map<uint64_t, Cost>                       costs; // While slow ones are logged.
	std::map<std::pair<std::string_view, uint64_t>, Cost>    misses; // Those not prepared, by reason and shader.
	uint64_t                                                 first_ticks = Common::LongFrames::Detail::Ticks();
	Clock::time_point                                        first_time  = Clock::now();
};

State& GetState() {
	static State state;
	return state;
}

double NsPerTick(const State& state) {
	const auto ticks = Common::LongFrames::Detail::Ticks() - state.first_ticks;
	const auto ns    = std::chrono::duration<double, std::nano>(Clock::now() - state.first_time).count();
	return ticks != 0 ? ns / static_cast<double>(ticks) : 0.0;
}

std::atomic<uint32_t> g_slow_lines {0};

// Some lines for each name and shader, so that a frequent one does not crowd out a rare one. Of the others the
// next span tells how many there were and how long they took: "SLOW left out: name shader times us | ...".
void WriteSlow(const char* name, uint64_t shader, double ns, std::string line) {
	constexpr uint32_t LinesPerSpan = 16;
	constexpr auto     Span         = std::chrono::seconds(2);
	struct Left {
		uint32_t lines = 0;
		double   ns    = 0;
	};
	static std::mutex                                             mutex;
	static Clock::time_point                                      since {};
	static std::map<std::pair<std::string_view, uint64_t>, Left> all; // The names are literals.
	const std::lock_guard                                         lock(mutex);
	if (const auto now = Clock::now(); now - since > Span) {
		std::string text;
		for (const auto& [key, left]: all) {
			if (left.lines > LinesPerSpan) {
				text += std::format("{} {} {:x} {} {:.0f}", text.empty() ? "SLOW left out:" : " |", key.first,
				                    key.second, left.lines - LinesPerSpan, left.ns / 1e3);
			}
		}
		if (!text.empty()) {
			PerfLog::WriteLater([text = text + '\n'] { return text; });
		}
		all.clear();
		since = now;
	}
	auto& left = all[{name, shader}];
	if (++left.lines > LinesPerSpan) {
		left.ns += ns;
		return;
	}
	g_slow_lines.fetch_add(1, std::memory_order_relaxed);
	PerfLog::WriteLater([line = std::move(line)] { return line; });
}

// Whether to look at so many ticks closely: no clock runs below 1 GHz, and where there is none they are ns.
bool MayBeSlow(uint64_t ticks) {
	return static_cast<double>(ticks) >= SlowNs;
}

// GPU thread.
void LogSlow(const Timer& timer) {
	constexpr double ShownNs = 30'000;
	static uint64_t  last_shader = 0, last_end = 0;
	static uint32_t  place = 0;
	if (timer.shader != 0) {
		place       = timer.shader == last_shader ? place + 1u : 1u;
		last_shader = timer.shader;
	}
	// Before the first of its kind anything can lie, also a wait for the game.
	const auto between = timer.shader != 0 && place > 1 && timer.begun > last_end ? timer.begun - last_end : 0;
	last_end           = timer.since;
	const auto part    = std::ranges::max_element(timer.ticks);
	const auto longest = std::max(between, *part);
	if (!MayBeSlow(longest)) [[likely]] {
		return;
	}
	const auto scale = NsPerTick(GetState());
	if (static_cast<double>(longest) * scale < SlowNs) {
		return;
	}
	auto       line = std::format("SLOW_DISPATCH tick {} shader {:x} no. {} in a row, us:", timer.tick, timer.shader, place);
	const auto add  = [&](const char* name, uint64_t ticks) {
		if (const auto ns = static_cast<double>(ticks) * scale; ns >= ShownNs) {
			line += std::format(" {} {:.0f}", name, ns / 1e3);
		}
	};
	constexpr const char* Between = "since the last one";
	add(Between, between);
	for (size_t i = 0; i < PartNames.size(); ++i) add(PartNames[i], timer.ticks[i]);
	const auto index = static_cast<size_t>(part - timer.ticks.begin());
	WriteSlow(between > *part ? Between : index < PartNames.size() ? PartNames[index] : "own", timer.shader,
	          static_cast<double>(longest) * scale, line + '\n');
	last_end = Common::LongFrames::Detail::Ticks();
}

template <typename T>
void HashValues(uint64_t& hash, const T* values, size_t count) {
	static_assert(std::has_unique_object_representations_v<T>);
	DrawStats::HashCombine(hash, count);
	DrawStats::HashCombine(hash, XXH3_64bits(values, count * sizeof(T)));
}

uint64_t HashKey(const HW::ComputeShaderInfo& regs, const ShaderStageRuntime& stage,
                 const uint32_t (&groups)[3], uint32_t mode) {
	const auto& user_data = regs.cs_user_sgpr.value;
	uint64_t    hash      = reinterpret_cast<uintptr_t>(stage.module);
	HashValues(hash, groups, std::size(groups));
	HashValues(hash, &mode, 1);
	HashValues(hash, user_data, std::min<size_t>(regs.cs_regs.user_sgpr, std::size(user_data)));
	return hash;
}

// All that was made of the table words, but not the values of words that are left to the GPU.
uint64_t HashInputs(const ShaderRecompiler::IR::ResourceSnapshot& inputs, std::vector<uint32_t>& words) {
	uint64_t hash = 0;
	for (const auto* values: {&inputs.buffers, &inputs.images, &inputs.samplers}) {
		HashValues(hash, values->data(), values->size());
	}
	words.assign(inputs.flattened_srt.begin(), inputs.flattened_srt.end());
	for (const auto& [index, address]: inputs.gpu_srt_words) {
		if (index < words.size()) words[index] = 0;
		DrawStats::HashCombine(hash, index);
		DrawStats::HashCombine(hash, address);
	}
	HashValues(hash, words.data(), words.size());
	HashValues(hash, inputs.table_offsets.data(), inputs.table_offsets.size());
	HashValues(hash, &inputs.uniform_fill, 1);
	return hash;
}

Counts& CountsOf(State& state, uint64_t shader) {
	for (uint32_t probe = 0; probe < ShaderSlots; ++probe) {
		auto& entry = state.shaders[(shader + probe) % ShaderSlots];
		if (entry.counts.dispatches == 0) {
			entry.hash = shader;
		}
		if (entry.hash == shader) {
			return entry.counts;
		}
	}
	return state.other_shaders.counts;
}

// The place of the latest dispatch with the key, or of the oldest one there.
Earlier& FindEarlier(State& state, uint64_t key) {
	auto* oldest = &state.earlier[key % Slots];
	for (uint32_t probe = 0; probe < Probes; ++probe) {
		auto& slot = state.earlier[(key + probe) % Slots];
		if (slot.key == key && slot.frame != 0) {
			return slot;
		}
		if (slot.frame < oldest->frame) {
			oldest = &slot;
		}
	}
	state.lost += oldest->frame + 1u >= state.frame ? 1u : 0u;
	oldest->frame = 0;
	return *oldest;
}

void PrintCounts(std::FILE* out, const Counts& counts, double frames) {
	std::fprintf(out, "x%.1f prepared %.0f%%", counts.dispatches / frames,
	             100.0 * counts.prepared / std::max(counts.dispatches, 1u));
	for (size_t i = 0; i < counts.repeats.size(); ++i) {
		const auto& repeat = counts.repeats[i];
		std::fprintf(out,
		             " | %s: same %.1f, inputs unchanged %.1f (GPU words or heap %.1f), stamps hold %.1f, with "
		             "words compared %.1f (wrong %u), reads unknown %.1f",
		             i == 0 ? "same frame" : "frame before", repeat.same / frames, repeat.unchanged / frames,
		             repeat.special / frames, repeat.stamped / frames, repeat.held / frames, repeat.wrong,
		             repeat.unread / frames);
	}
	std::fprintf(out, "\n");
}

} // namespace

const char* Name(NotNoted why) noexcept {
	constexpr std::array<const char*, static_cast<size_t>(NotNoted::Count)> names {
	    "off or counts from memory", "program not known", "waits for GPU words", "skipped or calls"};
	return names[static_cast<size_t>(why)];
}

void CountNotNoted(NotNoted why) {
	GetState().not_noted[static_cast<size_t>(why)]++;
}

void Note(TableReadAhead* ahead, const HW::ComputeShaderInfo& regs, const ShaderStageRuntime& stage,
          const uint32_t (&groups)[3], uint32_t mode, const TableReadAhead::Origin* read) {
	auto&       state   = GetState();
	const auto& program = stage.module->info;
	const auto  key     = HashKey(regs, stage, groups, mode);
	const auto  content = HashInputs(*stage.resources, state.words);
	auto&       earlier = FindEarlier(state, key);
	auto&       before  = earlier.read;

	Counts::Repeat repeat;
	if (earlier.frame + 1u >= state.frame) {
		repeat.same      = 1;
		repeat.unchanged = earlier.content == content ? 1u : 0u;
		repeat.special   = repeat.unchanged != 0 &&
		                         (!stage.resources->gpu_srt_words.empty() || program.info.uses_image_heap)
		                       ? 1u
		                       : 0u;
		repeat.unread    = earlier.known ? 0u : 1u;
		const bool stamps = earlier.known && before.mappings == LibKernel::Memory::MappingEpoch() &&
		                    std::ranges::all_of(before.held, [](const auto& range) {
			                    return LibKernel::Memory::HasPageStamp(range.address, range.stamp);
		                    });
		const bool compares = !before.open.empty() || !before.assumed.empty();
		repeat.stamped      = stamps && !compares ? 1u : 0u;
		repeat.held  = stamps && (!compares || (ahead != nullptr && ahead->Holds(before))) ? 1u : 0u;
		repeat.wrong = repeat.held != 0 && repeat.unchanged == 0 ? 1u : 0u;
	}
	const size_t when = earlier.frame == state.frame ? 0 : 1;
	for (auto* counts: {&state.total, &CountsOf(state, program.shader_hash)}) {
		counts->dispatches++;
		counts->prepared += read != nullptr ? 1u : 0u;
		auto& sum = counts->repeats[when];
		sum.same += repeat.same;
		sum.unchanged += repeat.unchanged;
		sum.special += repeat.special;
		sum.stamped += repeat.stamped;
		sum.held += repeat.held;
		sum.wrong += repeat.wrong;
		sum.unread += repeat.unread;
	}

	earlier.key     = key;
	earlier.content = content;
	earlier.frame   = state.frame;
	earlier.known   = read != nullptr && read->held.size() <= MaxRanges && read->open.size() <= MaxRanges &&
	                read->open_words.size() <= MaxWords && read->assumed.size() <= MaxWords;
	if (earlier.known) {
		before.held       = read->held;
		before.open       = read->open;
		before.open_words = read->open_words;
		before.assumed    = read->assumed;
		before.mappings   = read->mappings;
	}
	g_timer.noted = true;
}

void EndFrame() {
	auto& state = GetState();
	state.frame++;
	state.frames++;
}

Counts Take() {
	auto& state   = GetState();
	state.shaders = {};
	state.other_shaders = {};
	return std::exchange(state.total, {});
}

bool LogsSlow() noexcept {
	return GpuTimer::Setting() == GpuTimer::Mode::Groups;
}

void PrintShort(std::FILE* out, double frames) {
	constexpr std::array<const char*, static_cast<size_t>(Long::Count)> names {
	    "", "not prepared", "compute queue", "first of a row", "other shader",
	    "a submission", "a buffer came or went", "written bytes taken back", "more ranges moved"};
	const auto per_frame = [&](uint64_t count) { return static_cast<double>(count) / frames; };
	std::fprintf(out,
	             "  REPEAT_DISPATCHES per frame: %.1f dispatches, %.1f took the short way (%.1f written ranges repeated, "
	             "%.1f compared by one range) | not:",
	             per_frame(g_short.dispatches), per_frame(g_short.why[0]), per_frame(g_short.writes),
	             per_frame(g_short.grouped));
	for (size_t i = 1; i < names.size(); ++i) {
		std::fprintf(out, " %s %.1f,", names[i], per_frame(g_short.why[i]));
	}
	std::fprintf(out, " | notes joined %.1f, late %.1f | wrong since the start %llu\n", per_frame(g_short.kept),
	             per_frame(g_short.late), static_cast<unsigned long long>(g_short.wrong));
	g_short = {.wrong = g_short.wrong};
}

void PrintCosts(std::FILE* out, double frames) {
	constexpr size_t MaxCosts = 24;
	auto&            state    = GetState();
	if (state.costs.empty()) {
		return;
	}
	Cost                                             all;
	std::vector<std::pair<uint64_t, const Cost*>> top;
	for (const auto& [shader, cost]: state.costs) {
		all.Add(cost);
		top.emplace_back(shader, &cost);
	}
	std::ranges::sort(top, std::greater {}, [](const auto& entry) { return entry.second->Sum(); });
	top.resize(std::min(top.size(), MaxCosts));
	const auto us    = NsPerTick(state) / 1e3;
	const auto each  = [&](uint64_t ticks, uint32_t times) { return static_cast<double>(ticks) * us / std::max(times, 1u); };
	const auto parts = [&](const Cost& cost) {
		for (size_t i = 0; i < PartNames.size(); ++i) {
			const auto one = each(cost.Of(static_cast<Part>(i)), cost.Times());
			if (one >= 0.05) std::fprintf(out, " %s %.2f", PartNames[i], one);
		}
		std::fprintf(out, "\n");
	};
	const auto per_frame = [&](uint64_t ticks) { return static_cast<double>(ticks) * us / 1e3 / std::max(frames, 1.0); };
	std::fprintf(out,
	             "  DISPATCH_COSTS per frame, without waits, requests and the page table: %.2f ms | prepared ahead %.1f "
	             "at %.2f us, by the GPU thread %.1f at %.2f us | us each:",
	             per_frame(all.Sum()), all.times[1] / std::max(frames, 1.0), each(all.Sum(1), all.times[1]),
	             all.times[0] / std::max(frames, 1.0), each(all.Sum(0), all.times[0]));
	parts(all);
	for (const auto& [shader, cost]: top) {
		std::fprintf(out, "    0x%016llx %.3f ms, %.1f at %.2f us, %.0f%% ahead | us each:",
		             static_cast<unsigned long long>(shader), per_frame(cost->Sum()),
		             cost->Times() / std::max(frames, 1.0), each(cost->Sum(), cost->Times()),
		             100.0 * cost->times[1] / std::max(cost->Times(), 1u));
		parts(*cost);
	}
	state.costs.clear();
	std::fprintf(out, "    not prepared ahead, times and ms per frame, with the dearest shaders:");
	for (auto next = state.misses.begin(); next != state.misses.end();) {
		const auto                                    why = next->first.first;
		Cost                                          sum;
		std::vector<std::pair<uint64_t, const Cost*>> shaders;
		for (; next != state.misses.end() && next->first.first == why; ++next) {
			sum.Add(next->second);
			shaders.emplace_back(next->first.second, &next->second);
		}
		std::ranges::sort(shaders, std::greater {}, [](const auto& entry) { return entry.second->Sum(); });
		std::fprintf(out, " [%s %.1f, %.2f:", why.data(), sum.Times() / std::max(frames, 1.0), per_frame(sum.Sum()));
		for (size_t i = 0; i < std::min<size_t>(shaders.size(), 5); ++i) {
			std::fprintf(out, " %016llx x%.1f %.2f", static_cast<unsigned long long>(shaders[i].first),
			             shaders[i].second->Times() / std::max(frames, 1.0), per_frame(shaders[i].second->Sum()));
		}
		std::fprintf(out, "]");
	}
	std::fprintf(out, "\n");
	state.misses.clear();
}

uint32_t MissesOf(const char* why, uint64_t shader) {
	const auto& misses = GetState().misses;
	const auto  found  = misses.find({why, shader});
	return found == misses.end() ? 0u : found->second.Times();
}

std::pair<uint32_t, uint32_t> CostsOf(uint64_t shader) {
	const auto& costs = GetState().costs;
	const auto  found = costs.find(shader);
	return found == costs.end() ? std::pair {0u, 0u} : std::pair {found->second.Times(), found->second.times[1]};
}

uint32_t SlowLines() noexcept {
	return g_slow_lines.load(std::memory_order_relaxed);
}

void SlowScope::End() const noexcept {
	const auto ticks = Common::LongFrames::Detail::Ticks() - m_start;
	if (!MayBeSlow(ticks)) [[likely]] {
		return;
	}
	if (const auto ns = static_cast<double>(ticks) * NsPerTick(GetState()); ns >= SlowNs) {
		WriteSlow(m_name, 0, ns, std::format("SLOW tick {} {}, us: {:.0f}\n", m_tick, m_name, ns / 1e3));
	}
}

bool TimedDispatch::Begin() noexcept {
	if (g_timer.on) {
		return false;
	}
	auto&      state  = GetState(); // Also begins to count the ticks for NsPerTick.
	const bool counts = g_enabled && ++state.calls % TimedInterval == 0;
	if (!counts && !LogsSlow()) {
		return false;
	}
	const auto now = Common::LongFrames::Detail::Ticks();
	g_timer        = {.on = true, .counts = counts, .begun = now, .since = now};
	return true;
}

void TimedDispatch::End() noexcept {
	Enter(Part::Run);
	auto& timer = g_timer;
	timer.on    = false;
	if (LogsSlow()) {
		auto&        cost = GetState().costs[timer.shader];
		const size_t way  = timer.prepared ? 1 : 0;
		cost.times[way]++;
		for (size_t i = 0; i < Parts; ++i) cost.ticks[way][i] += timer.ticks[i];
		if (way == 0 && timer.why != nullptr) {
			auto& miss = GetState().misses[{timer.why, timer.shader}];
			miss.times[0]++;
			for (size_t i = 0; i < Parts; ++i) miss.ticks[0][i] += timer.ticks[i];
		}
		LogSlow(timer);
	}
	if (!timer.counts || !timer.noted) {
		return; // Skipped, or it goes on when words were read back.
	}
	auto&    state = GetState();
	uint64_t sum   = 0;
	for (const auto ticks: timer.ticks) sum += ticks;
	if (static_cast<double>(sum) * NsPerTick(state) > LongestNs) [[unlikely]] {
		state.too_long++;
		return;
	}
	for (size_t i = 0; i < Parts; ++i) state.ticks[i] += timer.ticks[i];
	state.marks += timer.marks;
	state.timed++;
}

void Print(std::FILE* out) {
	auto&      state  = GetState();
	const auto frames = static_cast<double>(std::max(std::exchange(state.frames, 0u), 1u));
	std::fprintf(out, "  DISPATCH_REPEATS per frame, not noted:");
	for (size_t i = 0; i < state.not_noted.size(); ++i) {
		std::fprintf(out, "%s %s %.1f", i == 0 ? "" : " |", Name(static_cast<NotNoted>(i)),
		             std::exchange(state.not_noted[i], 0) / frames);
	}
	std::fprintf(out, " | earlier ones without a place %.1f\n    all ", std::exchange(state.lost, 0u) / frames);
	PrintCounts(out, state.total, frames);
	std::vector<const ShaderCounts*> top;
	for (const auto& shader: state.shaders) {
		if (shader.counts.dispatches != 0) top.push_back(&shader);
	}
	std::ranges::sort(top, std::greater {}, [](const auto* shader) { return shader->counts.dispatches; });
	top.resize(std::min(top.size(), MaxShaders));
	for (const auto* shader: top) {
		std::fprintf(out, "    0x%016llx ", static_cast<unsigned long long>(shader->hash));
		PrintCounts(out, shader->counts, frames);
	}
	const auto dispatches = Take().dispatches;

	static const double mark = [] {
		constexpr uint32_t Calls = 4096;
		uint64_t           last  = 0;
		const auto         start = Clock::now();
		for (uint32_t i = 0; i < Calls; ++i) last = std::max(last, Common::LongFrames::Detail::Ticks());
		const auto ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
		return last != 0 ? ns / Calls : 0.0;
	}();
	const auto timed = static_cast<double>(std::max(state.timed, 1u));
	const auto ns    = [&, scale = NsPerTick(state) / timed](Part part) {
		return static_cast<double>(state.ticks[static_cast<size_t>(part)]) * scale;
	};
	std::fprintf(out, "  DISPATCH_TIMES in ns each, of %u timed (%u longer than %.0f us left out):", state.timed,
	             state.too_long, LongestNs / 1e3);
	double sum = 0;
	for (size_t i = 0; i < PartNames.size(); ++i) {
		const auto time = ns(static_cast<Part>(i));
		std::fprintf(out, " %s %.0f |", PartNames[i], time);
		sum += time;
	}
	std::fprintf(out,
	             " together %.0f, %.2f ms per frame | not in it: counting repeats %.0f, %.2f ms per frame | in it: "
	             "%.1f marks of %.0f ns\n",
	             sum, sum * dispatches / 1e6 / frames, ns(Part::Own), ns(Part::Own) * dispatches / 1e6 / frames,
	             static_cast<double>(state.marks) / timed, mark);
	state.ticks    = {};
	state.marks    = 0;
	state.timed    = 0;
	state.too_long = 0;
}

} // namespace Libs::Graphics::DispatchRepeats
