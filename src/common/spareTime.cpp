#include "common/spareTime.h"

#include "common/common.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#elif defined(__APPLE__)
#include <mach/mach.h>
#else
#include <fstream>
#include <string>
#endif

namespace Common {

namespace {

bool ReadSystemTicks(uint64_t& idle, uint64_t& total) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	FILETIME idle_ft {}, kernel_ft {}, user_ft {};
	if (GetSystemTimes(&idle_ft, &kernel_ft, &user_ft) == 0) {
		return false;
	}
	const auto ticks = [](const FILETIME& time) {
		return static_cast<uint64_t>(time.dwHighDateTime) << 32u | static_cast<uint64_t>(time.dwLowDateTime);
	};
	// Kernel time includes idle time.
	total = ticks(kernel_ft) + ticks(user_ft);
	idle  = ticks(idle_ft);
	return true;
#elif defined(__APPLE__)
	host_cpu_load_info_data_t load {};
	mach_msg_type_number_t    count = HOST_CPU_LOAD_INFO_COUNT;
	const auto                host  = mach_host_self();
	const bool                ok =
	    host_statistics(host, HOST_CPU_LOAD_INFO, reinterpret_cast<host_info_t>(&load), &count) == KERN_SUCCESS;
	mach_port_deallocate(mach_task_self(), host);
	if (!ok) {
		return false;
	}
	const uint64_t busy = static_cast<uint64_t>(load.cpu_ticks[CPU_STATE_USER]) +
	                      load.cpu_ticks[CPU_STATE_SYSTEM] + load.cpu_ticks[CPU_STATE_NICE];
	idle  = static_cast<uint64_t>(load.cpu_ticks[CPU_STATE_IDLE]);
	total = busy + idle;
	return true;
#else
	std::ifstream cpu_file("/proc/stat");
	std::string   label;
	if (!(cpu_file >> label) || label != "cpu") {
		return false;
	}
	uint64_t sum      = 0;
	uint64_t idle_sum = 0;
	uint64_t value    = 0;
	for (int i = 0; i < 8 && cpu_file >> value; i++) {
		sum += value;
		if (i == 3 || i == 4) { // idle, iowait
			idle_sum += value;
		}
	}
	idle  = idle_sum;
	total = sum;
	return sum != 0;
#endif
}

// Whether half of the logical processors had nothing to do lately, so that a whole core is free.
bool IsHalfIdle(SpareTime::Clock::time_point now) {
	static SpareTime::IdleSample sample;
	return sample.IsHalfIdle(now, ReadSystemTicks);
}

} // namespace

bool UsesSpareTime() {
	const char* env = std::getenv("KYTY_SPARE_TIME");
	return env == nullptr || std::strcmp(env, "0") != 0;
}

bool TakeSpareTime(uint64_t words) {
	// Compiles of the renewal took 25 to 100 us a word, three side by side on a busy PC, and 6 to 9 alone.
	constexpr uint64_t WordsPerMs = 20;
	const auto         max_ms =
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(SpareTime::LongCalm).count());
	const auto now      = SpareTime::Clock::now();
	const auto expected = std::chrono::milliseconds {
	    static_cast<std::chrono::milliseconds::rep>(std::min(words / WordsPerMs, max_ms))};
	return g_spare_time.TryTake(now, expected, IsHalfIdle(now));
}

} // namespace Common
