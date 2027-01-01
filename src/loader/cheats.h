#ifndef KYTY_LOADER_CHEATS_H_
#define KYTY_LOADER_CHEATS_H_

#include "common/common.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace Loader {

struct Program;

// The cheats of the in-game cheat menu, for Ghost of Yotei PPSA26344 02.002.000.
namespace Cheats {

// In the order of the menu. AddResources is done once each time it is chosen, the others are switches.
enum class Id : uint8_t {
	Health,
	Resolve,
	Stance,
	Concentration,
	Ammo,
	Purchases,
	AddResources,
	Count
};

enum class AddResult : uint8_t { None, Added, Full, NotInGame };

// KYTY_CHEAT_MENU, from cheats.menu in config.json.
[[nodiscard]] bool MenuEnabled() noexcept;

// Puts the switches into the code of the game, all of them off, so that nothing there changes while
// it runs. Only if the game is the one above and every place holds what is expected.
void Install(const Program& game);
// Where Install changed code, with a few bytes around it. Address and size.
[[nodiscard]] const std::vector<std::pair<uint64_t, uint64_t>>& Written();
[[nodiscard]] bool Installed() noexcept;

[[nodiscard]] bool IsOn(Id id) noexcept;
// For AddResources this asks for one refill.
void Toggle(Id id) noexcept;
// Of the last refill. The count goes up with each one.
[[nodiscard]] AddResult LastAddResult() noexcept;
[[nodiscard]] uint32_t  AddCount() noexcept;

} // namespace Cheats

} // namespace Loader

#endif // KYTY_LOADER_CHEATS_H_
