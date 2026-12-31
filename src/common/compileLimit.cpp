#include "common/compileLimit.h"

#include "common/common.h"

#include <algorithm>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
// clang-format off
#include <psapi.h>
// clang-format on
#endif

namespace Common {

uint64_t FreeCommitBytes() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	MEMORYSTATUSEX status {};
	status.dwLength = sizeof(status);
	if (GlobalMemoryStatusEx(&status) != 0) {
		return status.ullAvailPageFile;
	}
#endif
	return UINT64_MAX;
}

uint64_t FreeMemoryBytes() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	MEMORYSTATUSEX status {};
	status.dwLength = sizeof(status);
	if (GlobalMemoryStatusEx(&status) != 0) {
		return std::min(status.ullAvailPageFile, status.ullAvailPhys);
	}
#endif
	return UINT64_MAX;
}

uint64_t ProcessCommitBytes() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	PROCESS_MEMORY_COUNTERS_EX pmc {};
	pmc.cb = sizeof(pmc);
	if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)) !=
	    0) {
		return static_cast<uint64_t>(pmc.PrivateUsage);
	}
#endif
	return 0;
}

} // namespace Common
