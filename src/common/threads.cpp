#include "common/threads.h"

#include "common/logging/log.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono> // IWYU pragma: keep
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fmt/format.h>
#include <memory>
#include <thread>
#include <tuple>

#ifdef __linux__
#include <fstream>
#include <map>
#include <sched.h>
#include <string>

struct CoreReservation {
	cpu_set_t allowed {};
	cpu_set_t cpus {};
	int       first = -1;
};

// Threads inherit affinity, so the calling thread and every thread it starts later leave the core.
static const CoreReservation& GetCoreReservation() {
	static const auto reservation = []() -> CoreReservation {
		cpu_set_t allowed {};
		if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
			return {};
		}
		struct Core {
			cpu_set_t cpus {};
			int       lowest      = CPU_SETSIZE;
			unsigned  performance = 0;
			unsigned  frequency   = 0;
		};
		// Keyed by the first CPU of the core's sibling list, which can lie outside the affinity.
		std::map<int, Core> cores;
		for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
			if (!CPU_ISSET(cpu, &allowed)) {
				continue;
			}
			const auto path  = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
			int        first = 0;
			if (!(std::ifstream(path + "topology/thread_siblings_list") >> first)) {
				return {};
			}
			auto& core = cores[first];
			CPU_SET(cpu, &core.cpus);
			core.lowest = std::min(core.lowest, cpu);
			std::ifstream(path + "acpi_cppc/highest_perf") >> core.performance;
			std::ifstream(path + "cpufreq/cpuinfo_max_freq") >> core.frequency;
		}
		// Leave the guest at least the seven cores a PS5 game expects for its own threads.
		if (cores.size() < 8) {
			return {};
		}
		// The highest performance, then frequency, then the last core; core 0 serves interrupts.
		const auto best = std::ranges::max_element(cores, {}, [](const auto& entry) {
			return std::tuple(entry.second.performance, entry.second.frequency, entry.first);
		});
		// Without either value the fastest core is unknown.
		if (best->second.performance == 0 && best->second.frequency == 0) {
			return {};
		}
		cpu_set_t others {};
		CPU_XOR(&others, &allowed, &best->second.cpus);
		if (sched_setaffinity(0, sizeof(others), &others) != 0) {
			return {};
		}
		return {allowed, best->second.cpus, best->second.lowest};
	}();
	return reservation;
}
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
// IWYU pragma: no_include <winbase.h>

#include <bitset>
#include <vector>

constexpr DWORD KYTY_CS_SPIN_COUNT = 4000;

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

// High-resolution waitable timers need Windows 10 1803, the floor MapViewOfFile3 already sets.
static void SleepHighResolution100ns(uint64_t units_100ns) {
	if (units_100ns == 0) {
		return;
	}
	// Closed when the thread exits.
	thread_local const std::unique_ptr<void, decltype(&CloseHandle)> timer {
	    CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
		                       TIMER_ALL_ACCESS),
	    &CloseHandle};
	LARGE_INTEGER due_time {};
	due_time.QuadPart = -static_cast<LONGLONG>(units_100ns);
	if (SetWaitableTimerEx(timer.get(), &due_time, 0, nullptr, nullptr, nullptr, 0) != 0) {
		WaitForSingleObject(timer.get(), INFINITE);
	}
}

// IWYU pragma: no_include <minwindef.h>
// IWYU pragma: no_include <synchapi.h>
// IWYU pragma: no_include <minwinbase.h>
// IWYU pragma: no_include <errhandlingapi.h>
// IWYU pragma: no_include <winerror.h>

static CRITICAL_SECTION* ToCs(unsigned char* storage) {
	return reinterpret_cast<CRITICAL_SECTION*>(storage);
}

static CONDITION_VARIABLE* ToCv(void** storage) {
	return reinterpret_cast<CONDITION_VARIABLE*>(storage);
}

// The second core, for the game's main thread. The command thread finds it, long before that thread runs.
struct MainCore {
	std::vector<ULONG> allowed; // Where that thread may run: not on the command thread's core.
	std::vector<ULONG> others;  // Where the threads without a core run once it is taken.
	int                first = MAXIMUM_PROC_PER_GROUP;
};
static MainCore          g_main_core;
static std::atomic<bool> g_main_core_found = false;

static int ReserveCore(bool* may_leave) {
	// Leave explicit affinity/CPU-set policies and multi-group systems alone.
	DWORD_PTR      process_mask = 0;
	DWORD_PTR      system_mask  = 0;
	GROUP_AFFINITY thread_affinity {};
	ULONG          count = 0;
	if (GetActiveProcessorGroupCount() != 1 ||
	    GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) == 0 ||
	    GetThreadGroupAffinity(GetCurrentThread(), &thread_affinity) == 0 ||
	    process_mask != system_mask || thread_affinity.Mask != process_mask ||
	    GetProcessDefaultCpuSets(GetCurrentProcess(), nullptr, 0, &count) == 0 || count != 0 ||
	    GetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0, &count) == 0 || count != 0) {
		return -1;
	}
	ULONG size = 0;
	GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
	std::vector<uint8_t> buffer(size);
	if (GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()),
	                               size, &size, GetCurrentProcess(), 0) == 0) {
		return -1;
	}
	using CpuSet = decltype(SYSTEM_CPU_SET_INFORMATION::CpuSet);
	std::vector<const CpuSet*> sets;
	std::bitset<256>           cores;
	for (ULONG offset = 0; offset < size;) {
		const auto& entry = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
		offset += entry.Size;
		if (entry.Type != CpuSetInformation ||
		    (entry.CpuSet.Allocated != 0 && entry.CpuSet.AllocatedToTargetProcess == 0)) {
			continue;
		}
		sets.push_back(&entry.CpuSet);
		cores.set(entry.CpuSet.CoreIndex);
	}
	// Leave the guest at least the seven cores a PS5 game expects for its own threads.
	if (cores.count() < 8) {
		return -1;
	}
	// Highest efficiency, then scheduling class, then the last core; core 0 serves interrupts.
	const auto* best = *std::ranges::max_element(sets, {}, [](const CpuSet* set) {
		return std::tuple(set->EfficiencyClass, set->SchedulingClass, set->CoreIndex);
	});

	std::vector<ULONG> reserved;
	std::vector<ULONG> others;
	int                first = best->LogicalProcessorIndex;

	std::vector<Common::Thread::CoreProcessor> processors;
	for (const auto* set: sets) {
		processors.push_back({set->Id, set->CoreIndex, set->EfficiencyClass, set->SchedulingClass,
		                      set->LastLevelCacheIndex});
		if (set->CoreIndex == best->CoreIndex) {
			reserved.push_back(set->Id);
			first = std::min<int>(first, set->LogicalProcessorIndex);
		} else {
			others.push_back(set->Id);
		}
	}
	if (SetProcessDefaultCpuSets(GetCurrentProcess(), others.data(),
	                             static_cast<ULONG>(others.size())) == 0) {
		return -1;
	}
	if (SetThreadSelectedCpuSets(GetCurrentThread(), reserved.data(),
	                             static_cast<ULONG>(reserved.size())) == 0) {
		SetProcessDefaultCpuSets(GetCurrentProcess(), nullptr, 0);
		return -1;
	}
	// KYTY_MAIN_CORE=1: a second core for the game's main thread. Everybody may use it until that thread takes
	// it, see TakeMainCore, but this thread keeps off it from the start.
	const char* own    = std::getenv("KYTY_MAIN_CORE");
	const int   second = own != nullptr && std::strcmp(own, "1") == 0
	                         ? Common::Thread::CoreBeside(processors, best->CoreIndex)
	                         : -1;
	if (second >= 0) {
		g_main_core.allowed = Common::Thread::ProcessorsLikeCore(processors, static_cast<uint8_t>(second),
		                                                         best->CoreIndex);
		for (const auto* set: sets) {
			if (set->CoreIndex == second) {
				g_main_core.first = std::min<int>(g_main_core.first, set->LogicalProcessorIndex);
			} else if (set->CoreIndex != best->CoreIndex) {
				g_main_core.others.push_back(set->Id);
			}
		}
		g_main_core_found = true;
	}
	// Other threads of the emulator leave that core, but this one may leave it too: a thread of a driver,
	// which knows of no reserved cores, sometimes takes it for half a second. KYTY_STAY_ON_CORE=1 stays.
	const char* stays = std::getenv("KYTY_STAY_ON_CORE");
	if (stays != nullptr && std::strcmp(stays, "1") == 0) {
		return first;
	}
	const auto allowed = Common::Thread::ProcessorsLikeCore(processors, best->CoreIndex, second);
	if (allowed.size() == reserved.size()) {
		return first;
	}
	// The ideal processor keeps it on the reserved core while that is free. It is set before the
	// thread is let off the core, so that a failure of either call leaves it pinned.
	PROCESSOR_NUMBER ideal {best->Group, static_cast<BYTE>(first), 0};
	if (SetThreadIdealProcessorEx(GetCurrentThread(), &ideal, nullptr) == 0 ||
	    SetThreadSelectedCpuSets(GetCurrentThread(), allowed.data(),
	                             static_cast<ULONG>(allowed.size())) == 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "GPU: the command processor stays on its reserved core (Windows error {}).\n",
		    GetLastError()));
		return first;
	}
	if (may_leave != nullptr) {
		*may_leave = true;
	}
	return first;
}

#endif

namespace Common {

static std::thread::id g_main_thread;

void InitializeThreads() {
	g_main_thread = std::this_thread::get_id();
#ifdef __linux__
	GetCoreReservation();
#endif
}

std::string Thread::KeepProcessAwake() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (const char* env = std::getenv("KYTY_TIMER_REQUEST"); env != nullptr && env[0] == '0') {
		return "Windows: timers and display left alone (KYTY_TIMER_REQUEST=0)";
	}
	// Timed waits end on the system's timer steps: 15.6 ms unless a process asks for less. Windows 11
	// drops that request while the window cannot be seen, such as with the display switched off.
	const bool timer = timeBeginPeriod(1) == TIMERR_NOERROR;
	PROCESS_POWER_THROTTLING_STATE throttling {};
	throttling.Version     = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
	throttling.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | 0x4u; // IGNORE_TIMER_RESOLUTION
	bool kept = SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &throttling,
	                                  sizeof(throttling)) != 0;
	if (!kept) { // Before Windows 11, which has no such flag and always honors the request.
		throttling.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
		kept = SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &throttling,
		                             sizeof(throttling)) != 0;
	}
	const bool awake = SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED) != 0;
	return fmt::format("Windows: 1 ms timer {}, never throttled {}, display kept on {}", timer, kept, awake);
#else
	return {};
#endif
}

void Thread::SleepMicro(uint32_t micros) {
	SleepNano(uint64_t {micros} * 1000);
}

void Thread::SleepNano(uint64_t nanos) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	SleepHighResolution100ns((nanos + 99) / 100);
#elif defined(__APPLE__) // no clock_nanosleep
	std::this_thread::sleep_for(std::chrono::nanoseconds(nanos));
#else
	if (nanos == 0) {
		return;
	}
	constexpr uint64_t NANOS_PER_SEC = 1000000000;
	// An absolute deadline preserves the requested sleep across signal interruptions.
	timespec deadline {};
	clock_gettime(CLOCK_MONOTONIC, &deadline);
	auto target_nsec = static_cast<uint64_t>(deadline.tv_nsec) + nanos;
	deadline.tv_sec += static_cast<time_t>(target_nsec / NANOS_PER_SEC);
	deadline.tv_nsec = static_cast<long>(target_nsec % NANOS_PER_SEC);
	while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, nullptr) == EINTR) {
	}
#endif
}

bool Thread::IsMainThread() {
	return g_main_thread == std::this_thread::get_id();
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool Thread::SetCurrentPriorityHighest() {
	return SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) != 0;
}
#endif

void Thread::SetCurrentPriorityAboveNormal() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
}

void Thread::SetCurrentPriorityBelowNormal() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

void Thread::SetCurrentPriorityLowest() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#endif
}

void Thread::SetCurrentPriorityNormal() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
#endif
}

std::vector<unsigned long> Thread::ProcessorsLikeCore(std::span<const CoreProcessor> processors,
                                                      uint8_t core, int without) {
	const auto own = std::ranges::find(processors, core, &CoreProcessor::core);
	std::vector<unsigned long> ids;
	for (const auto& processor: processors) {
		if (own != processors.end() && processor.efficiency_class == own->efficiency_class &&
		    processor.core != without) {
			ids.push_back(processor.id);
		}
	}
	return ids;
}

int Thread::CoreBeside(std::span<const CoreProcessor> processors, uint8_t core) {
	const auto own = std::ranges::find(processors, core, &CoreProcessor::core);
	if (own == processors.end()) {
		return -1;
	}
	const auto rank = [own](const CoreProcessor& processor) {
		return std::tuple(processor.cache == own->cache, processor.core != 0, processor.scheduling_class,
		                  processor.core);
	};
	const CoreProcessor* best = nullptr;
	for (const auto& processor: processors) {
		if (processor.core != core && processor.efficiency_class == own->efficiency_class &&
		    (best == nullptr || rank(processor) > rank(*best))) {
			best = &processor;
		}
	}
	return best != nullptr ? best->core : -1;
}

int Thread::ReserveCoreForCurrentThread([[maybe_unused]] bool* may_leave) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return ReserveCore(may_leave);
#elif defined(__linux__)
	const auto& core = GetCoreReservation();
	return core.first >= 0 && sched_setaffinity(0, sizeof(core.cpus), &core.cpus) == 0 ? core.first
	                                                                                   : -1;
#else
	return -1;
#endif
}

int Thread::TakeMainCore() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (!g_main_core_found.exchange(false)) {
		return -1;
	}
	const auto& core = g_main_core;
	// As for the command thread, the ideal processor keeps it on that core while it is free. The others
	// leave the core last, so that it stays with them when one of these calls fails.
	PROCESSOR_NUMBER ideal {0, static_cast<BYTE>(core.first), 0};
	if (SetThreadIdealProcessorEx(GetCurrentThread(), &ideal, nullptr) == 0 ||
	    SetThreadSelectedCpuSets(GetCurrentThread(), core.allowed.data(),
	                             static_cast<ULONG>(core.allowed.size())) == 0 ||
	    SetProcessDefaultCpuSets(GetCurrentProcess(), core.others.data(),
	                             static_cast<ULONG>(core.others.size())) == 0) {
		const auto error = GetLastError();
		SetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0);
		Log::WriteToConsoleAndLog(fmt::format(
		    "CPU: the game's main thread did not get a core of its own (Windows error {}).\n", error));
		return -1;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "CPU: the game's main thread prefers the core of logical processor {}.\n", core.first));
	return core.first;
#else
	return -1;
#endif
}

#ifdef __linux__
void Thread::RestoreProcessAffinity() {
	if (const auto& core = GetCoreReservation(); core.first >= 0) {
		sched_setaffinity(0, sizeof(core.allowed), &core.allowed);
	}
}
#endif

int Thread::GetThreadIdUnique() {
	static std::atomic<int> counter = 0;
	static thread_local int tid     = ++counter;
	return tid;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
Mutex::Mutex() {
	static_assert(sizeof(CRITICAL_SECTION) == sizeof(m_cs) &&
	              alignof(CRITICAL_SECTION) <= alignof(Mutex));
	InitializeCriticalSectionAndSpinCount(ToCs(m_cs), KYTY_CS_SPIN_COUNT);
}

Mutex::~Mutex() {
	DeleteCriticalSection(ToCs(m_cs));
}

void Mutex::Lock() {
	EnterCriticalSection(ToCs(m_cs));
}

void Mutex::Unlock() {
	LeaveCriticalSection(ToCs(m_cs));
}

void CondVar::Signal() {
	WakeConditionVariable(ToCv(&m_cv));
}

void CondVar::SignalAll() {
	WakeAllConditionVariable(ToCv(&m_cv));
}
#endif

void CondVar::Wait(Mutex* mutex) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// A guest signal queued as a special user APC runs only when the wait returns.
	SleepConditionVariableCS(ToCv(&m_cv), ToCs(mutex->m_cs), 10);
#else
	m_cv.wait(mutex->m_mutex);
#endif
}

bool CondVar::WaitFor(Mutex* mutex, uint32_t micros) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return SleepConditionVariableCS(ToCv(&m_cv), ToCs(mutex->m_cs),
	                                micros < 1000 ? 1 : micros / 1000) != 0 ||
	       GetLastError() != ERROR_TIMEOUT;
#else
	return m_cv.wait_for(mutex->m_mutex, std::chrono::microseconds(micros)) ==
	       std::cv_status::no_timeout;
#endif
}

} // namespace Common
