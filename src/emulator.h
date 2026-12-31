#ifndef EMULATOR_INCLUDE_EMULATOR_EMULATOR_H_
#define EMULATOR_INCLUDE_EMULATOR_EMULATOR_H_

#include "common/additionalContent.h"
#include "common/emulatorConfig.h"
#include "common/stringUtils.h"

#include <filesystem>
#include <vector>

namespace Emulator {

struct RunOptions {
	Config::ConfigOptions                config;
	std::filesystem::path                app0_dir;
	std::filesystem::path                update_dir; // Its files come before those in app0_dir.
	std::filesystem::path                elf;
	std::vector<std::filesystem::path>   game_patches;
	std::filesystem::path                addcont_dir;
	std::vector<Common::AddContentEntry> addcont;
	bool                                 check_frame_generation = false;
};

void Run(const RunOptions& options);
// Whether DLSS frame generation can run on this PC, for the exit code. Starts nothing else.
int  CheckFrameGeneration(const Config::ConfigOptions& config);
int LoadExec(const char* path, const char* const argv[]);

} // namespace Emulator

#endif /* EMULATOR_INCLUDE_EMULATOR_EMULATOR_H_ */
