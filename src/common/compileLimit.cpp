#include "common/compileLimit.h"

#include "common/common.h"

#include <algorithm>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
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

} // namespace Common
