#include "loader/gameDrawHooks.h"

#include "common/abi.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>
#include <xbyak/xbyak.h>

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

namespace Loader::GameDrawHooks {

namespace {

using namespace Xbyak::util;

constexpr size_t   MaxSites    = 96;
constexpr size_t   MaxThreads  = 64;
constexpr size_t   Passes      = 88;
constexpr size_t   JumpSize    = 14; // jmp [rip], with the address behind it. Changes no register.
constexpr size_t   MaxMoved    = 32;
constexpr uint64_t MaxTable    = 4096;
constexpr uint32_t ReadOneIn   = 8; // Of the noted draws, those whose tables are read again at the card's turn.
constexpr uint32_t DrawPacket  = 0xc0042700, IndirectPacket = 0xc0032500;

// Found in the program of 02.002.000: those without '?' by their calls of the graphics library and the names the
// game itself puts around them, the others only by their place among these.
constexpr auto Known2002 = std::to_array<Site>({
	{0xf3e2c0, "554889e54157415641554154534883e4e0", "frame: render thread's work"},
	{0xddf8c0, "554889e54157415641554154534881ece8010000", "frame: begin?"},
	{0x1365ba0, "554889e54157415641554154534881eca8000000", "frame: lists before the passes?"},
	{0x13671e0, "554889e54157415641554154534881ec98010000", "frame: lists of the passes"},
	{0xde0fe0, "554889e54157415641554154534881ece8180000", "frame: join the lists and submit"},
	{0xc419d0, "554889e54157415641554154534881ecf8000000", "passes of a view"},
	{0xc40ef0, "554889e54157415641554154534881ecd8000000", "pass: cut its draws into jobs"},
	{0xc41900, "554889e54157415653504c63b7102a0000", "pass: job"},
	{0xc335e0, "554889e5415741564154534883ec60", "pass: clear the G-buffer"},
	{0x13b69a0, "554889e54157415641554154534883ec58", "shadow map: start"},
	{0x13ccc20, "554889e54157415641554154534881ecb8000000", "shadow map: job", Kind::Shadow},
	{0x13cdb50, "554889e54157415641554154534881ec480e0000", "shadow map: draws and finish", Kind::Shadow},
	{0x13c6430, "554889e54157415641554154534883ec48", "pass 39: draws of a light?"},
	{0x13bc380, "554889e54157415641554154534881ecd8040000", "shadow resolve: enqueue"},
	{0x13ab110, "554889e54157415641554154534881ec780e0000", "shadow resolve: dispatches?"},
	{0x13bdf70, "554889e54157415641554154534881ec881a0000", "screen space shadows"},
	{0x13bfe20, "554889e54157415641554154534881ec88000000", "directional shadow: combine"},
	{0x1635700, "554889e54157415641554154534881ece8000000", "directional shadow: occlusion"},
	{0x13da240, "554889e541574156415541545350", "draw range of one material"},
	{0xc545f0, "554889e54157415641554154534881ecb8030000", "material draws A (24 classes)"},
	{0xc47bb0, "554889e54157415641554154534881ec88030000", "material draws B (13 classes)"},
	{0xc4ec20, "554889e54157415641554154534881ecc8010000", "material draws C (1 class)"},
	{0x13c6850, "554889e54157415641554154534881ecd8020000", "material draws D (1 class)"},
	{0x15d4300, "554889e54157415641554154534881ecd8020000", "material draws E (3 classes)"},
	{0xb9ecc0, "554889e54157415641554154534881ec18010000", "material draws F (1 class)"},
	{0xc51d40, "554889e541574156415541545350", "mesh draw: indexed", Kind::Draw},
	{0xc52010, "554889e54157415641554154534883ec28", "mesh draw: indexed or indirect", Kind::Draw},
	{0xc53710, "554889e54157415641554154534881ec28020000", "mesh draw: part of a mesh", Kind::DrawPart},
	{0xac5b50, "554889e54157415641554154534881ec18010000", "flush: shaders and their inputs"},
	{0xac55c0, "554889e5415741564154534883ec20", "flush: changed registers"},
	{0xdf9e60, "554889e54157415641554154534881ec38040000", "grass draws"},
	{0xdfb200, "554889e54157415641554154534881ec38030000", "grass draws, second kind?"},
	{0x1257030, "554889e54157415641554154534881eca8000000", "particle draws?"},
	{0x1579220, "554889e54157415641554154534881ecd8070000", "terrain draws?"},
	{0x13dbac0, "554889e5415741564154534883ec30", "auto draw A (full screen?)"},
	{0x13db610, "554889e54157415641554154534883ec58", "auto draw B (full screen?)"},
	{0x13dbec0, "554889e5415741564154534883ec40", "auto draw C (full screen?)"},
	{0xac42d0, "554889e54157415641554154534881ece8000000", "bind render targets"},
	{0x1103d10, "554889e54157415641554154534883ec28", "clear targets?"},
	{0x172e0b0, "554889e54157415641554154534881eca8040000", "barrier or cache flush"},
	{0xb81270, "554889e54157415641554154534883ec18", "dispatch wrapper"},
	{0x157d5d0, "554889e54157415641554154534881ec18030000", "compute: terrain index buffers"},
	{0x157bb30, "554889e54157415641554154534881ec08010000", "compute: terrain deformation"},
	{0x124cf80, "554889e54157415641554154534881ec08020000", "compute: particles"},
	{0x1413d20, "554889e54157415641554154534881ecb8010000", "compute: sky tables"},
	{0xb88ac0, "554889e54157415641554154534881eca8000000", "compute: update lights"},
	{0xb87800, "554889e54157415641554154534883ec68", "compute: cull lights"},
	{0x1237870, "554889e54157415641554154534881ecc8030000", "compute: proxy sets"},
	{0xaf18e0, "554889e54157415641554154534881ecd8220000", "compute: cloth and skinning?"},
	{0xac62f0, "554889e54157415641554154534883ec38", "compute: cloth step?"},
	{0x946c90, "554889e54157415653504889f3488b37", "compute: clouds and lights?"},
	{0xb03d10, "554889e54157415641554154534881ec88000000", "compute: b03d10?"},
	{0xb069e0, "554889e54157415641554154534881ec681c0000", "compute: b069e0?"},
	{0x13f0aa0, "554889e54157415641554154534881eca8050000", "compute: clouds?"},
	{0x13f48a0, "554889e54157415641554154534881ec18010000", "compute: ambient 1?"},
	{0x13f6ae0, "554889e54157415641554154534881ecf8010000", "compute: ambient 2?"},
	{0x16349a0, "554889e54157415641554154534881ec18010000", "compute: occlusion depth"},
	{0xbac3d0, "554889e54157415641554154534881ec68010000", "lighting after the G-buffer?"},
	{0xc212c0, "554889e54157415641554154534881ec98000000", "pass 38 end: wetness and SSR"},
	{0xc23120, "554889e54157415641554154534883ec18", "pass 45: deferred ambient"},
	{0xc24150, "554889e54157415641554154534881ec08100000", "pass 53: postprocessing"},
	{0xc26810, "554889e54157415641554154534881ec08020000", "pass 66: volumetric lights"},
	{0xc28ee0, "554889e54157415641554154534881ecd80f0000", "pass 75: TAA to motion blur"},
	{0xc2f170, "554889e54157415641554154534881ec48010000", "pass 75 end: bloom"},
	{0xc31540, "554889e54157415641554154534881ec480e0000", "pass 77: tone mapping"},
	{0x13da590, "554889e54157415641554154534883ec18", "bind: shaders of a material?", Kind::Plain, 2},
	{0x13d7150, "554889e54157415641554154534883ec48", "bind: 13d7150?", Kind::Plain, 2},
	{0x13d9bd0, "554889e54157415641554154534883ec38", "bind: resource of a material?", Kind::Plain, 2},
	{0x13d9f80, "554889e5415741564154534883ec30", "bind: 13d9f80?", Kind::Plain, 2},
	{0xac3390, "554889e54157415641554154534883ec18", "bind: view?", Kind::Plain, 2},
	{0x13daa30, "554889e54156538b47504889f34989fe", "bind: tables of a mesh?", Kind::Plain, 2},
	{0x13db4d0, "554889e541574156534881ec18010000", "bind: vertex streams", Kind::Plain, 2},
	{0xc598f0, "554889e54157415641554154534883ec48", "item: c598f0?", Kind::Plain, 2},
	{0xabe600, "554889e54157415641554154534881ec98000000", "item: matrices?", Kind::Plain, 2},
	{0xac60b0, "554889e54157415653504c63b770180000", "bind: copy of the constants", Kind::Plain, 2},
	{0x1727490, "554889e541574156415541545350", "table entry", Kind::Plain, 2},
	{0x17264f0, "554889e541574156415453448b6734", "table memory", Kind::Plain, 2},
	{0x17265f0, "554889e54157415641554154534883ec18", "user registers packet", Kind::Plain, 2},
	{0x172c4d0, "554889e541574156534883e4e04883ec20", "context registers packet", Kind::Plain, 2},
});
static_assert(Known2002.size() <= MaxSites);

// By the names the game gives them, from the pass that begins with one to the pass that ends it.
constexpr const char* PassName(size_t pass) noexcept {
	struct Range {
		size_t      last;
		const char* name;
	};
	constexpr auto ranges = std::to_array<Range>({{1, "Displacement"},
	                                              {2, "ParticleWind"},
	                                              {4, "terrain deformation?"},
	                                              {10, "Depth-only"},
	                                              {13, "before Deferred"},
	                                              {26, "Deferred"},
	                                              {27, "Deferred Emissive Particles"},
	                                              {28, "Deferred Particles"},
	                                              {29, "Water Ripple"},
	                                              {30, "Velocity"},
	                                              {31, "Fur Stipple"},
	                                              {33, "Depth Dither"},
	                                              {37, "Water Deferred"},
	                                              {38, "Water Particles"},
	                                              {40, "shadow resolve"},
	                                              {41, "Forward Pre Water"},
	                                              {42, "PS Lights"},
	                                              {44, "DebugBuffers"},
	                                              {45, "Deferred Ambient"},
	                                              {47, "Sky"},
	                                              {48, "Separable Scattering"},
	                                              {49, "Forward-shaded Opaque"},
	                                              {50, "Diagnostic"},
	                                              {52, "Translucent"},
	                                              {53, "Postprocessing"},
	                                              {56, "Hair"},
	                                              {57, "pass 57"},
	                                              {61, "Fur Postprocess"},
	                                              {65, "Ghost and High Contrast Color"},
	                                              {66, "Volumetric Lights"},
	                                              {68, "Outline"},
	                                              {70, "Translucent Particles"},
	                                              {71, "Ghost Color No Depth"},
	                                              {72, "pass 72"},
	                                              {74, "CutHeight"},
	                                              {75, "TAA, DoF, Bloom"},
	                                              {76, "Distort"},
	                                              {77, "Tonemap, UI World"}});
	for (const auto& range: ranges) {
		if (pass <= range.last) {
			return range.name;
		}
	}
	return "UI and after";
}

// What a stub saves, from the top of the stack. At the start of a function `ra` is the address it returns to. The
// stub calls the moved start itself, so that returns are predicted as before, and keeps the address in a Running.
struct Saved {
	uint64_t rbx, r11, r10, r9, r8, rdi, rsi, rdx, rcx, flags, rax;
	uint64_t stub; // Where the stub goes on.
	uint64_t id;
	uint64_t ra;
};
static_assert(sizeof(Saved) == 14 * sizeof(uint64_t));

// A hooked function that has not returned. Found by the place of its return address, whatever thread or order it
// returns in, and by its site: a function that ends with a jump to another one shares its place with it.
struct alignas(64) Running {
	std::atomic<uint64_t> key {0}; // 0 = free.
	uint64_t              ra = 0, start = 0;
	uint64_t              children = 0; // Time of hooked functions in it,
	uint64_t              hidden   = 0; // and of their hooks.
	Running*              parent   = nullptr;
	uint64_t              context = 0, mesh = 0;
	uint32_t              site   = 0;
	bool                  shadow = false;
};
constexpr uint32_t                     RunningBits = 12;
std::array<Running, 1u << RunningBits> g_running;

using Counter = std::atomic<uint64_t>;
// Written by one thread only, so this loses nothing and locks nothing.
void Add(Counter& counter, uint64_t value) noexcept {
	counter.store(counter.load(std::memory_order_relaxed) + value, std::memory_order_relaxed);
}

struct Times {
	Counter calls {0}, own {0}, all {0};
};
enum Set : size_t { Shaders, States, Meshes, Tables, Constants, SetCount };
struct alignas(64) ThreadTimes {
	std::array<Times, MaxSites>                       sites;
	std::array<std::array<Times, Passes>, 2>          passes; // Of mesh draws: [in a shadow map][pass].
	std::array<Counter, SetCount>                     distinct {};
	Counter                                           note_time {0}, no_draw {0};
	std::string                                       name; // Before `used`.
	std::atomic<bool>                                 used {false};
};

// What a mesh draw knew.
struct Registers {
	uint32_t first = 0, count = 0;
	uint64_t hash = 0;
};
struct Table {
	uint64_t address = 0, bytes = 0, hash = 0;
};
struct Note {
	uint64_t                 geometry = 0, pixel = 0;
	std::array<Registers, 2> registers;
	std::array<Table, 3>     tables; // Of both stages, and the constants.
	uint64_t                 time = 0, shadow = 0;
};
static_assert(std::is_trivially_copyable_v<Note> && sizeof(Note) % sizeof(uint64_t) == 0);
struct alignas(64) Slot {
	Counter                                                 packet_end {0}; // 0 while it is written.
	std::array<Counter, sizeof(Note) / sizeof(uint64_t)>    words {};
};
constexpr uint32_t NoteBits = 14;

// The keys seen in the frame: 40 bits of the key and 24 of the frame. Those of earlier frames count as free.
constexpr uint32_t SeenBits = 14;
using Seen                  = std::array<Counter, 1u << SeenBits>;

struct Data {
	std::array<Site, MaxSites>        sites {};
	std::array<uint64_t, MaxSites>    untimed {}; // Where its stub goes on without a Running.
	size_t                            count = 0;
	std::array<ThreadTimes, MaxThreads> threads;
	std::atomic<uint32_t>             thread_count {0};
	std::array<Slot, 1u << NoteBits>  notes;
	std::array<Seen, SetCount>        seen {};
	std::atomic<uint64_t>             frame {1};
	uint64_t                          stubs = 0, stubs_size = 0;
	std::atomic<uint64_t>             refused {0}; // Calls without a Running, counted but not timed.
	// Ticks a hooked call costs its caller, and the part that the call itself would count.
	uint64_t                          cost = 0, cost_inside = 0;
	Host                              host;
	// Of the command thread and of NoteDraw.
	std::atomic<uint64_t>             noted {0}, found {0}, shaders {0}, registers {0}, tables_read {0}, tables {0};
	std::atomic<uint64_t>             lead {0};
	std::array<std::array<std::atomic<uint64_t>, 2>, 2> shadow {};
};
Data* g_data = nullptr; // Stays until the program ends.

thread_local Running*     t_running = nullptr;
thread_local ThreadTimes* t_times   = nullptr;

uint64_t Mix(uint64_t hash, uint64_t word) noexcept {
	hash = (hash ^ word) * 0x9e3779b97f4a7c15;
	return hash ^ (hash >> 32);
}

uint64_t Hash(const void* data, size_t bytes) noexcept {
	const auto* from = static_cast<const uint8_t*>(data);
	uint64_t    hash = bytes;
	for (; bytes >= sizeof(uint64_t); bytes -= sizeof(uint64_t), from += sizeof(uint64_t)) {
		uint64_t word = 0;
		std::memcpy(&word, from, sizeof(word));
		hash = Mix(hash, word);
	}
	uint64_t rest = 0;
	std::memcpy(&rest, from, bytes);
	return Mix(hash, rest);
}

template <typename T>
T At(uint64_t address) noexcept {
	T value;
	std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
	return value;
}

[[gnu::noinline]] ThreadTimes& NewThread() {
	// shortcut: threads beyond the last share its entry and may lose counts, raise MaxThreads when a report shows it.
	const auto index = std::min<uint32_t>(g_data->thread_count.fetch_add(1), MaxThreads - 1);
	auto&      times = g_data->threads[index];
	if (index < MaxThreads - 1 || !times.used.load()) {
		times.name = g_data->host.thread_name != nullptr ? g_data->host.thread_name() : std::string {};
		times.used.store(true, std::memory_order_release);
	}
	t_times = &times;
	return times;
}

uint64_t KeyOf(const Saved* saved) noexcept {
	return reinterpret_cast<uint64_t>(&saved->ra) | ((saved->id + 1) << 48); // No address has these bits.
}
uint32_t RunningIndex(uint64_t key) noexcept {
	return static_cast<uint32_t>(Mix(1, key) >> (64 - RunningBits));
}
constexpr uint32_t RunningTries = 16;

// Null if there is no room, or if the function is already running at this very place: then some function it jumped to
// has jumped to it again. Such a call returns to the stub of that one.
Running* Claim(uint64_t key, uint64_t ra) noexcept {
	for (uint32_t i = 0; i < RunningTries; ++i) {
		auto& entry = g_running[(RunningIndex(key) + i) % g_running.size()];
		auto  held  = entry.key.load(std::memory_order_relaxed);
		if (held == 0 && entry.key.compare_exchange_strong(held, key, std::memory_order_acquire)) [[likely]] {
			return &entry;
		}
		// Called by no stub, it is left from a function that was given up, as with a longjmp.
		if (held == key) [[unlikely]] {
			return ra - g_data->stubs >= g_data->stubs_size ? &entry : nullptr;
		}
	}
	return nullptr;
}

// Claim takes the first free or equal one, so the first equal one is right.
Running* Find(uint64_t key) noexcept {
	for (uint32_t i = 0; i < RunningTries; ++i) {
		auto& entry = g_running[(RunningIndex(key) + i) % g_running.size()];
		if (entry.key.load(std::memory_order_relaxed) == key) [[likely]] {
			return &entry;
		}
	}
	return nullptr;
}

// Whether the key is new in this frame.
bool IsNew(Set set, uint64_t key) noexcept {
	constexpr uint64_t FrameMask = 0xffffff;
	auto&              seen      = g_data->seen[set];
	const auto         frame     = g_data->frame.load(std::memory_order_relaxed) & FrameMask;
	const auto         wanted    = (key & ~FrameMask) | frame;
	for (uint32_t i = 0; i < 16; ++i) {
		auto& entry = seen[((key >> 24) + i) % seen.size()];
		auto  held  = entry.load(std::memory_order_relaxed);
		if (held == wanted) {
			return false;
		}
		if ((held & FrameMask) != frame) {
			if (entry.compare_exchange_strong(held, wanted, std::memory_order_relaxed)) [[likely]] {
				return true;
			}
			if (held == wanted) {
				return false;
			}
		}
	}
	return true; // shortcut: a full neighbourhood counts as new, raise SeenBits above 10,000 keys a frame.
}

// Right behind the draw packet of a mesh draw. Reads only what the function itself has just read or written.
void NoteDraw(ThreadTimes& times, const Running& draw) noexcept {
	const auto context = draw.context;
	const auto bottom  = At<uint64_t>(context + Context::Bottom);
	const auto top     = At<uint64_t>(context + Context::Top);
	const auto end     = At<uint64_t>(context + Context::Cursor);
	// The function leaves the draw out for some shaders.
	if (end < bottom + 24 || end > top ||
	    (At<uint32_t>(end - 24) != DrawPacket && At<uint32_t>(end - 20) != IndirectPacket)) [[unlikely]] {
		Add(times.no_draw, 1);
		return;
	}
	const auto inside = [&](uint64_t address, uint64_t bytes) {
		return address >= bottom && address < top && bytes <= top - address;
	};

	Note note;
	note.shadow = draw.shadow ? 1 : 0;
	std::array<uint64_t, 2> code {};
	size_t                  stage = 0;
	for (const auto at: {context + Context::Geometry, context + Context::Pixel}) {
		if (const auto shader = At<uint64_t>(at); shader != 0) {
			code[stage]      = At<uint64_t>(shader + Context::ShaderCode);
			const auto first = At<uint32_t>(at + Context::StageFirstRegister);
			const auto count = At<uint32_t>(at + Context::StageRegisterCount);
			const auto from  = At<uint64_t>(at + Context::StageRegisters) + uint64_t {first} * 4;
			if (count != 0 && count <= 32 && first <= 32 - count && inside(from, uint64_t {count} * 4)) [[likely]] {
				note.registers[stage] = {first, count, Hash(reinterpret_cast<const void*>(from), size_t {count} * 4)};
			}
			const auto table = At<uint64_t>(at + Context::StageTable);
			const auto bytes = uint64_t {At<uint32_t>(at + Context::StageTableDwords)} * 4;
			if (bytes != 0 && bytes <= MaxTable && inside(table, bytes)) {
				note.tables[stage] = {table, bytes, Hash(reinterpret_cast<const void*>(table), bytes)};
			}
		}
		stage++;
	}
	note.geometry        = code[0];
	note.pixel           = code[1];
	const auto constants = At<uint64_t>(context + Context::Constants);
	const auto bytes     = uint64_t {At<uint32_t>(context + Context::ConstantBytes)};
	if (bytes != 0 && bytes <= MaxTable && inside(constants, bytes)) {
		note.tables[2] = {constants, bytes, Hash(reinterpret_cast<const void*>(constants), bytes)};
	}

	const std::array<uint64_t, SetCount> keys {
	    Mix(Mix(1, note.geometry), note.pixel),
	    Hash(reinterpret_cast<const void*>(context + Context::State), Context::StateBytes),
	    Mix(Mix(1, At<uint64_t>(draw.mesh + Context::MeshIndices)), At<uint64_t>(draw.mesh + Context::MeshStreams)),
	    Mix(Mix(1, note.tables[0].hash), note.tables[1].hash), note.tables[2].hash};
	for (size_t set = 0; set < SetCount; ++set) {
		if (IsNew(static_cast<Set>(set), keys[set])) {
			Add(times.distinct[set], 1);
		}
	}

	note.time  = __rdtsc();
	auto& slot = g_data->notes[Mix(1, end) >> (64 - NoteBits)];
	std::array<uint64_t, sizeof(Note) / sizeof(uint64_t)> words;
	std::memcpy(words.data(), &note, sizeof(note));
	slot.packet_end.store(0, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	for (size_t i = 0; i < words.size(); ++i) {
		slot.words[i].store(words[i], std::memory_order_relaxed);
	}
	slot.packet_end.store(end, std::memory_order_release);
	g_data->noted.fetch_add(1, std::memory_order_relaxed);
}

void KYTY_SYSV_ABI Enter(Saved* saved) noexcept {
	auto* running = Claim(KeyOf(saved), saved->ra);
	if (running == nullptr) [[unlikely]] {
		g_data->refused.fetch_add(1, std::memory_order_relaxed);
		Add((t_times != nullptr ? *t_times : NewThread()).sites[saved->id].calls, 1);
		saved->stub = g_data->untimed[saved->id];
		return;
	}
	const auto kind   = g_data->sites[saved->id].kind;
	running->ra       = saved->ra;
	running->children = 0;
	running->hidden   = 0;
	running->parent   = t_running;
	running->site     = static_cast<uint32_t>(saved->id);
	running->shadow   = kind == Kind::Shadow || (t_running != nullptr && t_running->shadow);
	running->context  = saved->rsi;
	// Places that the function itself reads first.
	running->mesh = kind == Kind::Draw       ? saved->rcx
	                : kind == Kind::DrawPart ? At<uint64_t>(At<uint64_t>(saved->rdx + 0x18))
	                                         : 0;
	t_running      = running;
	running->start = __rdtsc();
}

void KYTY_SYSV_ABI Leave(Saved* saved) noexcept {
	const auto end     = __rdtsc();
	auto*      running = Find(KeyOf(saved));
	if (running == nullptr) [[unlikely]] {
		std::fprintf(stderr, "KYTY_GAME_DRAWS: lost the address that %s returns to\n", g_data->sites[saved->id].name);
		std::abort();
	}
	saved->ra = running->ra;

	auto&      data  = *g_data;
	auto&      times = t_times != nullptr ? *t_times : NewThread();
	const auto less  = [](uint64_t from, uint64_t what) { return from > what ? from - what : 0; };
	const auto all   = less(end - running->start, data.cost_inside + running->hidden);
	const auto own   = less(all, running->children);
	auto&      site  = times.sites[running->site];
	Add(site.calls, 1);
	Add(site.own, own);
	Add(site.all, all);

	uint64_t   extra = 0;
	const auto kind  = data.sites[running->site].kind;
	if (kind == Kind::Draw || kind == Kind::DrawPart) {
		const auto pass = At<uint32_t>(running->context + Context::Pass);
		auto&      sum  = times.passes[running->shadow ? 1 : 0][std::min<size_t>(pass, Passes - 1)];
		Add(sum.calls, 1);
		Add(sum.own, own);
		Add(sum.all, all);
		NoteDraw(times, *running);
		extra = __rdtsc() - end;
		Add(times.note_time, extra);
	}
	if (auto* parent = running->parent; parent != nullptr) {
		parent->children += all;
		parent->hidden += running->hidden + data.cost + extra;
	}
	t_running = running->parent;
	running->key.store(0, std::memory_order_release);
}

// Calls `function` with the address of a Saved, and leaves every register, flag and vector as it was.
void GenerateSaving(Xbyak::CodeGenerator& gen, uint64_t function) {
	const std::array saved {rcx, rdx, rsi, rdi, r8, r9, r10, r11, rbx};
	gen.push(rax);
	gen.lahf();
	gen.seto(al);
	gen.push(rax);
	for (const auto& reg: saved) {
		gen.push(reg);
	}
	gen.mov(rbx, rsp);
	gen.sub(rsp, 16 * 32);
	gen.and_(rsp, -32);
	for (int i = 0; i < 16; ++i) {
		gen.vmovaps(gen.ptr[rsp + i * 32], Xbyak::Ymm(i));
	}
	gen.mov(rdi, rbx);
	gen.mov(rax, function);
	gen.call(rax);
	for (int i = 0; i < 16; ++i) {
		gen.vmovaps(Xbyak::Ymm(i), gen.ptr[rsp + i * 32]);
	}
	gen.mov(rsp, rbx);
	for (size_t i = saved.size(); i-- != 0;) {
		gen.pop(saved[i]);
	}
	gen.pop(rax);
	gen.add(al, 0x7f); // Overflows if it did before.
	gen.sahf();
	gen.pop(rax);
	gen.ret();
}

void JumpTo(Xbyak::CodeGenerator& gen, uint64_t address) {
	gen.db(0xff);
	gen.db(0x25);
	gen.dd(0);
	gen.dq(address);
}

void HookFunction(Xbyak::CodeGenerator& gen, const uint8_t* enter, const uint8_t* leave, uint8_t* function,
                  size_t moved, uint32_t id) {
	const auto* stub = gen.getCurr();
	const auto  push = [&] {
		gen.db(0x68);
		gen.dd(id);
	};
	Xbyak::Label start;
	push();
	gen.call(enter);
	gen.lea(rsp, gen.ptr[rsp + 16]); // The id, and the address to return to, which the call puts there again.
	gen.call(start);
	gen.lea(rsp, gen.ptr[rsp - 8]);
	push();
	gen.call(leave);
	gen.lea(rsp, gen.ptr[rsp + 8]);
	gen.ret();
	g_data->untimed[id] = reinterpret_cast<uint64_t>(gen.getCurr());
	gen.lea(rsp, gen.ptr[rsp + 8]);
	gen.L(start);
	for (size_t i = 0; i < moved; ++i) {
		gen.db(function[i]);
	}
	JumpTo(gen, reinterpret_cast<uint64_t>(function + moved));

	std::memset(function, 0xcc, moved);
	Xbyak::CodeGenerator jump(JumpSize, function);
	JumpTo(jump, reinterpret_cast<uint64_t>(stub));
}

std::vector<uint8_t> FromHex(std::string_view hex) {
	std::vector<uint8_t> bytes(hex.size() / 2);
	for (size_t i = 0; i < bytes.size(); ++i) {
		bytes[i] = static_cast<uint8_t>(std::stoul(std::string(hex.substr(i * 2, 2)), nullptr, 16));
	}
	return bytes;
}

// What a hooked call costs, from calls of a function that does nothing.
void Calibrate(void(KYTY_SYSV_ABI* plain)(), void(KYTY_SYSV_ABI* hooked)(), uint32_t id) {
	constexpr uint64_t Calls = 1000;
	const auto         run   = [](void(KYTY_SYSV_ABI * function)()) {
		const auto start = __rdtsc();
		for (uint64_t i = 0; i < Calls; ++i) {
			function();
		}
		return __rdtsc() - start;
	};
	uint64_t best = std::numeric_limits<uint64_t>::max(), inside = 0;
	for (int i = 0; i < 20; ++i) {
		const auto usual  = run(plain);
		const auto before = t_times != nullptr ? t_times->sites[id].all.load() : 0;
		const auto with   = run(hooked);
		if (const auto more = with > usual ? with - usual : 0; more < best) {
			best   = more;
			inside = t_times->sites[id].all.load() - before;
		}
	}
	g_data->cost        = best / Calls;
	g_data->cost_inside = std::min(inside / Calls, g_data->cost);
	auto& site          = t_times->sites[id];
	site.calls          = 0;
	site.own            = 0;
	site.all            = 0;
}

struct Sum {
	uint64_t calls = 0, own = 0, all = 0;
	Sum&     operator+=(const Times& times) {
		calls += times.calls.load(std::memory_order_relaxed);
		own += times.own.load(std::memory_order_relaxed);
		all += times.all.load(std::memory_order_relaxed);
		return *this;
	}
	Sum operator-(const Sum& other) const { return {calls - other.calls, own - other.own, all - other.all}; }
};
struct Totals {
	std::array<std::array<Sum, MaxSites>, MaxThreads> sites {};
	std::array<std::array<Sum, Passes>, 2>            passes {};
	std::array<uint64_t, SetCount>                    distinct {};
	uint64_t    note_time = 0, no_draw = 0, refused = 0, lead = 0, frame = 0, ticks = 0;
	CheckCounts checks;
	std::chrono::steady_clock::time_point time;
};

Totals Collect() {
	Totals totals;
	totals.time  = std::chrono::steady_clock::now();
	totals.ticks = __rdtsc();
	totals.frame = g_data->frame.load();
	for (size_t t = 0; t < MaxThreads; ++t) {
		const auto& times = g_data->threads[t];
		if (!times.used.load(std::memory_order_acquire)) {
			continue;
		}
		for (size_t i = 0; i < g_data->count; ++i) {
			totals.sites[t][i] += times.sites[i];
		}
		for (size_t shadow = 0; shadow < 2; ++shadow) {
			for (size_t pass = 0; pass < Passes; ++pass) {
				totals.passes[shadow][pass] += times.passes[shadow][pass];
			}
		}
		for (size_t set = 0; set < SetCount; ++set) {
			totals.distinct[set] += times.distinct[set].load(std::memory_order_relaxed);
		}
		totals.note_time += times.note_time.load(std::memory_order_relaxed);
		totals.no_draw += times.no_draw.load(std::memory_order_relaxed);
	}
	totals.refused = g_data->refused.load();
	totals.lead    = g_data->lead.load();
	totals.checks  = Checks();
	return totals;
}

std::mutex g_report_mutex;
Totals     g_last;

} // namespace

int Level() noexcept {
	static const int level = [] {
		const char* value = std::getenv("KYTY_GAME_DRAWS");
		return value == nullptr ? 0 : std::clamp(std::atoi(value), 0, 2);
	}();
	return level;
}

std::span<const Site> Sites2002() noexcept {
	return Known2002;
}

size_t Install(uint8_t* program, uint64_t size, std::span<const Site> sites, int level, uint8_t* area,
               size_t area_size, const Host& host) {
	if (level <= 0 || area_size < AreaSize(sites.size()) || sites.size() > MaxSites - 1) {
		return 0;
	}
	if (g_data == nullptr) {
		g_data = new Data;
	}
	g_data->host       = host;
	g_data->stubs      = reinterpret_cast<uint64_t>(area);
	g_data->stubs_size = area_size;

	Xbyak::CodeGenerator gen(area_size, area);
	const auto*          enter = gen.getCurr();
	GenerateSaving(gen, reinterpret_cast<uint64_t>(&Enter));
	const auto* leave = gen.getCurr();
	GenerateSaving(gen, reinterpret_cast<uint64_t>(&Leave));
	std::array<uint8_t*, 2> nothing {};
	for (auto& function: nothing) { // push rbp; mov rbp, rsp; 10 bytes of nop; pop rbp; ret
		function = const_cast<uint8_t*>(gen.getCurr());
		gen.push(rbp);
		gen.mov(rbp, rsp);
		gen.nop(10);
		gen.pop(rbp);
		gen.ret();
	}

	size_t count = 0;
	for (const auto& site: sites) {
		if (site.level > level) {
			continue;
		}
		const auto code = FromHex(site.code);
		if (code.size() < JumpSize || code.size() > MaxMoved || site.offset > size || code.size() > size - site.offset ||
		    std::memcmp(program + site.offset, code.data(), code.size()) != 0) [[unlikely]] {
			if (host.log != nullptr) {
				host.log(fmt::format("KYTY_GAME_DRAWS: other code at 0x{:x} ({}), not hooked.\n", site.offset, site.name));
			}
			continue;
		}
		g_data->sites[count] = site;
		HookFunction(gen, enter, leave, program + site.offset, code.size(), static_cast<uint32_t>(count));
		count++;
	}
	// Last, as the ones above stand in the report.
	g_data->sites[count] = {};
	HookFunction(gen, enter, leave, nothing[1], JumpSize, static_cast<uint32_t>(count));
	g_data->count = count;
	using Function = void(KYTY_SYSV_ABI*)();
	Calibrate(reinterpret_cast<Function>(nothing[0]), reinterpret_cast<Function>(nothing[1]),
	          static_cast<uint32_t>(count));
	g_last = Collect();
	g_on   = count != 0;
	return count;
}

void Frame() {
	static std::atomic<int64_t> next {0};
	g_data->frame.fetch_add(1, std::memory_order_relaxed);
	const auto now = std::chrono::duration_cast<std::chrono::seconds>(
	                     std::chrono::steady_clock::now().time_since_epoch()).count();
	auto       due = next.load(std::memory_order_relaxed);
	if (now >= due && next.compare_exchange_strong(due, now + 20) && due != 0) [[unlikely]] {
		g_data->host.report([] { return Report(); });
	}
}

CheckCounts Checks() noexcept {
	CheckCounts counts;
	if (g_data == nullptr) {
		return counts;
	}
	counts.noted       = g_data->noted.load();
	counts.found       = g_data->found.load();
	counts.shaders     = g_data->shaders.load();
	counts.registers   = g_data->registers.load();
	counts.tables_read = g_data->tables_read.load();
	counts.tables      = g_data->tables.load();
	for (size_t i = 0; i < 4; ++i) {
		counts.shadow[i / 2][i % 2] = g_data->shadow[i / 2][i % 2].load();
	}
	return counts;
}

void AtCard(const CardDraw& draw) {
	auto& slot = g_data->notes[Mix(1, draw.packet_end) >> (64 - NoteBits)];
	auto  held = slot.packet_end.load(std::memory_order_acquire);
	if (held != draw.packet_end) {
		return; // Not a mesh draw, or a later one took its place.
	}
	std::array<uint64_t, sizeof(Note) / sizeof(uint64_t)> words;
	for (size_t i = 0; i < words.size(); ++i) {
		words[i] = slot.words[i].load(std::memory_order_relaxed);
	}
	std::atomic_thread_fence(std::memory_order_acquire);
	// Taken, so that a draw that runs again counts once.
	if (!slot.packet_end.compare_exchange_strong(held, 0, std::memory_order_relaxed)) [[unlikely]] {
		return;
	}
	Note note;
	std::memcpy(&note, words.data(), sizeof(note));

	const auto one = [](std::atomic<uint64_t>& counter) { counter.fetch_add(1, std::memory_order_relaxed); };
	const auto now = __rdtsc();
	const auto index = g_data->found.fetch_add(1, std::memory_order_relaxed);
	g_data->lead.fetch_add(now > note.time ? now - note.time : 0, std::memory_order_relaxed);
	one(g_data->shadow[note.shadow][draw.shadow ? 1 : 0]);
	if ((note.pixel != 0 && note.pixel != draw.pixel) ||
	    (note.geometry != 0 && note.geometry != draw.geometry[0] && note.geometry != draw.geometry[1])) [[unlikely]] {
		one(g_data->shaders);
	}
	const auto same = [](const Registers& noted, std::span<const uint32_t, 32> now) {
		return noted.count == 0 || Hash(now.data() + noted.first, size_t {noted.count} * 4) == noted.hash;
	};
	if (!same(note.registers[0], draw.geometry_registers) || !same(note.registers[1], draw.pixel_registers))
	    [[unlikely]] {
		one(g_data->registers);
	}
	if (index % ReadOneIn == 0 && g_data->host.read != nullptr) [[unlikely]] {
		std::array<uint8_t, MaxTable> bytes;
		for (const auto& table: note.tables) {
			if (table.bytes != 0 && g_data->host.read(table.address, bytes.data(), table.bytes)) {
				one(g_data->tables_read);
				if (Hash(bytes.data(), table.bytes) != table.hash) [[unlikely]] {
					one(g_data->tables);
				}
			}
		}
	}
}

std::string Report() {
	std::lock_guard lock(g_report_mutex);
	const auto      now    = Collect();
	const auto&     last   = g_last;
	const auto      frames = std::max<double>(1.0, static_cast<double>(now.frame - last.frame));
	const double    us     = std::chrono::duration<double, std::micro>(now.time - last.time).count() /
	                  static_cast<double>(std::max<uint64_t>(1, now.ticks - last.ticks)); // Of a tick.
	const auto per_frame = [&](uint64_t count) { return static_cast<double>(count) / frames; };
	const auto ms        = [&](uint64_t ticks) { return static_cast<double>(ticks) * us / 1000.0 / frames; };
	const auto each      = [&](uint64_t ticks, uint64_t calls) {
		return calls == 0 ? 0.0 : static_cast<double>(ticks) * us / static_cast<double>(calls);
	};

	struct Line {
		size_t site = 0, threads = 0, most = 0;
		Sum    sum;
	};
	std::vector<Line>           lines(g_data->count);
	std::array<Sum, MaxThreads> threads {};
	uint64_t                    calls = 0;
	for (size_t i = 0; i < lines.size(); ++i) {
		auto&    line = lines[i];
		uint64_t most = 0;
		line.site     = i;
		for (size_t t = 0; t < MaxThreads; ++t) {
			const auto part = now.sites[t][i] - last.sites[t][i];
			line.sum.calls += part.calls;
			line.sum.own += part.own;
			line.sum.all += part.all;
			threads[t].calls += part.calls;
			threads[t].own += part.own;
			line.threads += part.calls != 0 ? 1 : 0;
			if (part.calls > most) {
				most      = part.calls;
				line.most = t;
			}
		}
		calls += line.sum.calls;
	}
	std::ranges::sort(lines, [](const Line& a, const Line& b) { return a.sum.own > b.sum.own; });

	const auto note_time = now.note_time - last.note_time;
	auto       text      = fmt::format(
        "GAME_DRAWS {:.1f} s, {:.0f} frames. Time on the clock, waits included. The hooks cost {:.3f} ms a frame over "
	         "all threads: {:.0f} calls of {:.0f} ns, and {:.3f} ms for notes. Not timed: {}\n"
	         "GAME_DRAWS  {:<40} {:>9} {:>9} {:>9} {:>9} {:>9}  threads (most calls)\n",
        std::chrono::duration<double>(now.time - last.time).count(), frames,
        ms(calls * g_data->cost + note_time), per_frame(calls), static_cast<double>(g_data->cost) * us * 1000.0,
        ms(note_time), now.refused - last.refused, "function ('?' = a guess)", "calls/fr", "own ms/fr", "all ms/fr",
        "own us", "all us");
	for (const auto& line: lines) {
		if (line.sum.calls != 0) {
			const auto& site = g_data->sites[line.site];
			fmt::format_to(std::back_inserter(text),
			               "GAME_DRAWS  {:<7x} {:<32} {:>9.1f} {:>9.3f} {:>9.3f} {:>9.2f} {:>9.2f}  {} ({} {})\n",
			               site.offset, site.name, per_frame(line.sum.calls), ms(line.sum.own), ms(line.sum.all),
			               each(line.sum.own, line.sum.calls), each(line.sum.all, line.sum.calls), line.threads,
			               line.most, g_data->threads[line.most].name);
		}
	}
	text += "GAME_DRAWS threads, own ms and calls a frame:";
	for (size_t t = 0; t < MaxThreads; ++t) {
		if (threads[t].calls != 0) {
			fmt::format_to(std::back_inserter(text), " [{} {}] {:.3f} {:.0f}", t, g_data->threads[t].name,
			               ms(threads[t].own), per_frame(threads[t].calls));
		}
	}

	Sum draws;
	text += "\nGAME_DRAWS mesh draws by pass, draws a frame and ms:";
	for (size_t shadow = 2; shadow-- != 0;) {
		for (size_t pass = 0; pass < Passes; ++pass) {
			const auto part = now.passes[shadow][pass] - last.passes[shadow][pass];
			draws.calls += part.calls;
			draws.all += part.all;
			if (part.calls != 0) {
				fmt::format_to(std::back_inserter(text), " [{}{} {}] {:.1f} {:.3f}", shadow != 0 ? "shadow map, " : "",
				               pass, PassName(pass), per_frame(part.calls), ms(part.all));
			}
		}
	}
	const auto distinct = [&](Set set) { return per_frame(now.distinct[set] - last.distinct[set]); };
	fmt::format_to(std::back_inserter(text),
	               "\nGAME_DRAWS mesh draws a frame: {:.1f} ({:.1f} without a packet), {:.2f} us each. Different ones in "
	               "a frame: shaders {:.1f}, render states {:.1f}, meshes {:.1f}, tables {:.1f}, constants {:.1f}\n",
	               per_frame(draws.calls), per_frame(now.no_draw - last.no_draw), each(draws.all, draws.calls),
	               distinct(Shaders), distinct(States), distinct(Meshes), distinct(Tables), distinct(Constants));

	const auto& a     = last.checks;
	const auto& b     = now.checks;
	const auto  found = b.found - a.found;
	const auto  both  = [&](size_t in, size_t like) { return b.shadow[in][like] - a.shadow[in][like]; };
	fmt::format_to(std::back_inserter(text),
	               "GAME_DRAWS at the card's turn: {} of {} noted draws found, {:.2f} ms later. Different: shaders {}, "
	               "user registers {}, tables {} of {} read. Shadow map for the game / the card: both {}, game only {}, "
	               "card only {}, none {}\n",
	               found, b.noted - a.noted, each(now.lead - last.lead, found) / 1000.0, b.shaders - a.shaders,
	               b.registers - a.registers, b.tables - a.tables, b.tables_read - a.tables_read, both(1, 1), both(1, 0),
	               both(0, 1), both(0, 0));
	g_last = now;
	return text;
}

} // namespace Loader::GameDrawHooks
