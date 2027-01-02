#ifndef KYTY_LOADER_GAME_PATCH_H_
#define KYTY_LOADER_GAME_PATCH_H_

#include "common/common.h"

#include <filesystem>
#include <utility>
#include <vector>

namespace Loader {

struct Program;

namespace GamePatch {

// Each file changes the first module that it matches.
bool Apply(const std::vector<std::filesystem::path>& plan_paths, Program* main_program,
           const std::vector<Program*>& programs);
bool ApplyPending(Program* program);
void ApplySimplifiedControls(const Program& game);
// Where the applied patches have code: their caves, and what they changed in a module, with a few bytes around it.
[[nodiscard]] const std::vector<std::pair<uint64_t, uint64_t>>& Written(); // Address and size.
void Clear();

} // namespace GamePatch

} // namespace Loader

#endif // KYTY_LOADER_GAME_PATCH_H_
