#ifndef EMULATOR_INCLUDE_EMULATOR_LOADER_SYSTEMCONTENT_H_
#define EMULATOR_INCLUDE_EMULATOR_LOADER_SYSTEMCONTENT_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/stringUtils.h"

#include <cstdint>
#include <filesystem>

namespace Loader {

// The other files come from update_dir or app_dir; without an app_dir, from the folder that
// file_name's sce_sys is in.
void     SystemContentLoadParamSfo(const std::filesystem::path& file_name,
                                   const std::filesystem::path& app_dir    = {},
                                   const std::filesystem::path& update_dir = {});
void     SystemContentSetGameDirs(const std::filesystem::path& app_dir,
                                  const std::filesystem::path& update_dir);
std::filesystem::path SystemContentResolveGameFile(const std::filesystem::path& rel_path);
bool     SystemContentIsTrinityMode();
bool     SystemContentParamSfoGetInt(const char* name, int32_t* value);
bool     SystemContentParamSfoGetString(const char* name, std::string* value);
bool     SystemContentParamSfoGetString(const char* name, char* value, size_t value_size);
// Memory sizes a game's param.json sets, in bytes; 0 where it sets none.
struct MemoryParams {
	uint64_t flexible_size    = 0;
	uint64_t cpu_table_memory = 0;
	uint64_t gpu_table_memory = 0;
	uint64_t amm_table_memory = 0;
};

MemoryParams SystemContentGetMemoryParams();

bool     SystemContentGetIconPath(std::filesystem::path* path);
bool     SystemContentGetChunksNum(uint32_t* num);

} // namespace Loader

#endif /* EMULATOR_INCLUDE_EMULATOR_LOADER_SYSTEMCONTENT_H_ */
