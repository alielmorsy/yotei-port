#ifndef KYTY_LOADER_GAME_DRAW_HOOKS_H_
#define KYTY_LOADER_GAME_DRAW_HOOKS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

// KYTY_GAME_DRAWS=1 hooks the rendering functions of Ghost of Yotei 2.002 and only measures: calls, own time and
// threads of each, what its mesh draws have in common, and whether what they know is what the command thread draws
// later. 2 also hooks the small functions that run several times per draw, which costs more. A report goes to stderr
// every 20 s. Unset or 0 = off: nothing is patched.
namespace Loader::GameDrawHooks {

enum class Kind : uint8_t {
	Plain,
	Shadow,  // Draws below it go into a shadow map.
	Draw,    // One mesh draw: rsi the context, rcx the mesh.
	DrawPart // One mesh draw: rsi the context, rdx leads to the mesh.
};

struct Site {
	uint64_t         offset = 0; // From the start of the program.
	std::string_view code;       // The instructions that move, in hex. None depends on its address.
	const char*      name  = ""; // Ends with '?' where what it does is a guess.
	Kind             kind  = Kind::Plain;
	uint8_t          level = 1;
};

// Where the game keeps things in its render context. A command buffer begins it.
struct Context {
	static constexpr uint64_t Bottom = 0x0, Top = 0x8, Cursor = 0x10;
	// Per shader stage: the shader, its user registers and its table, both in the command buffer's memory.
	static constexpr uint64_t Pixel = 0xa8, Geometry = 0x118;
	static constexpr uint64_t StageRegisters = 0x10, StageTable = 0x18, StageTableDwords = 0x34,
	                          StageRegisterCount = 0x38, StageFirstRegister = 0x3c;
	static constexpr uint64_t ShaderCode     = 0x10; // In the shader.
	static constexpr uint64_t ConstantBytes = 0x1870, Constants = 0x1878; // The copy made for the draw.
	static constexpr uint64_t State = 0x18a8, StateBytes = 0xa0;
	static constexpr uint64_t Pass = 0x2a10;
	static constexpr uint64_t MeshIndices = 0x58, MeshStreams = 0x68; // In the mesh.
};

struct Host {
	void (*log)(std::string_view line)                             = nullptr;
	void (*report)(std::function<std::string()> text)              = nullptr; // Prints it, on any thread.
	bool (*read)(uint64_t vaddr, void* data, uint64_t size)        = nullptr; // Never faults.
	std::string (*thread_name)()                                   = nullptr;
};

// Bytes of executable memory that Install needs for that many sites.
[[nodiscard]] constexpr size_t AreaSize(size_t sites) noexcept {
	return 0x1000 + (sites + 1) * 0x80;
}

// 0 to 2, from the environment.
[[nodiscard]] int Level() noexcept;

[[nodiscard]] std::span<const Site> Sites2002() noexcept;

// Hooks what has the expected code and logs what has not. Before any thread runs the program, and once. `program` is
// writable. Returns how many are hooked.
size_t Install(uint8_t* program, uint64_t size, std::span<const Site> sites, int level, uint8_t* area,
               size_t area_size, const Host& host);

// Not atomic, as it changes only in Install.
inline bool g_on = false;

// Between two frames of the game.
void Frame();
// For a test: what the next report would say now, since the last one.
[[nodiscard]] std::string Report();

// What the command thread has in its registers at a draw packet.
struct CardDraw {
	uint64_t                  packet_end = 0;
	std::array<uint64_t, 2>   geometry {}; // Either may hold the program.
	uint64_t                  pixel = 0;
	std::span<const uint32_t, 32> geometry_registers, pixel_registers;
	bool                          shadow = false; // Only depth, square and 512 or more.
};
void AtCard(const CardDraw& draw);

struct CheckCounts {
	uint64_t noted = 0, found = 0, shaders = 0, registers = 0, tables_read = 0, tables = 0;
	// Found ones inside [a shadow function][that the card draws like a shadow].
	std::array<std::array<uint64_t, 2>, 2> shadow {};
};
[[nodiscard]] CheckCounts Checks() noexcept;

} // namespace Loader::GameDrawHooks

#endif // KYTY_LOADER_GAME_DRAW_HOOKS_H_
