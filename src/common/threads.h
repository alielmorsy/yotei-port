#ifndef KYTY_COMMON_THREADS_H_
#define KYTY_COMMON_THREADS_H_

#include "common/common.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#include <condition_variable>
#include <mutex>
#endif

namespace Common {

// Call on the main thread before starting other threads.
void InitializeThreads();

namespace Thread {

void SleepMicro(uint32_t micros);
void SleepNano(uint64_t nanos);
bool IsMainThread();
// Unique per thread; never reused by another thread.
int GetThreadIdUnique();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// Windows only. Sets the calling thread to THREAD_PRIORITY_HIGHEST so busy guest threads do not
// take its core. Returns false when the host refuses.
bool SetCurrentPriorityHighest();
#endif
// For latency-sensitive helper threads on Windows. Does nothing elsewhere.
void SetCurrentPriorityAboveNormal();
// For work the emulator can do without: guest threads get the core first. Does nothing elsewhere
// than on Windows.
void SetCurrentPriorityBelowNormal();
// For work that can wait for hours: everything else gets the core first.
void SetCurrentPriorityLowest();
// Back from any. Does nothing elsewhere than on Windows.
void SetCurrentPriorityNormal();
// Keeps short waits short for this process, also while no display shows its window, and the PC and
// its display awake as long as the calling thread lives. KYTY_TIMER_REQUEST=0 leaves both to Windows.
// Does nothing elsewhere. Returns what was done, for the log.
std::string KeepProcessAwake();
struct CoreProcessor {
	unsigned long id;
	uint8_t       core;
	uint8_t       efficiency_class;
	uint8_t       scheduling_class = 0;
	uint8_t       cache            = 0; // The last level one.
};
// The ids of the processors as efficient as that core, its own among them: where the thread that
// has it reserved may also run without landing on a slower kind of core. The core "without" is left
// out, as another thread has it reserved.
std::vector<unsigned long> ProcessorsLikeCore(std::span<const CoreProcessor> processors, uint8_t core,
                                              int without = -1);
// The best core for a thread that works with the one on that core, or -1: as efficient, if possible
// with the same last level cache and not core 0, which serves interrupts, then the highest scheduling
// class, then the last.
int CoreBeside(std::span<const CoreProcessor> processors, uint8_t core);
// Gives the calling thread the host's top-ranked physical core, which other emulator threads
// leave. Returns the lowest logical processor it reserves, or -1 when no core is reserved.
// may_leave is set when the thread only prefers that core (Windows).
int ReserveCoreForCurrentThread(bool* may_leave = nullptr);
// For the thread that runs the game's main thread, once a core is reserved as above: with
// KYTY_MAIN_CORE=1 it prefers a second one, which the others leave then (Windows). Returns the lowest
// logical processor of that core, or -1 when it gets none.
int TakeMainCore();
#ifdef __linux__
// Gives the calling thread the affinity the process started with, which exec keeps.
void RestoreProcessAffinity();
#endif

} // namespace Thread

// Recursive.
class Mutex {
public:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	Mutex();
	~Mutex();

	void Lock();
	void Unlock();

	KYTY_CLASS_NO_COPY(Mutex);

private:
	// A CRITICAL_SECTION.
	alignas(8) unsigned char m_cs[40];
#else
	void Lock() { m_mutex.lock(); }
	void Unlock() { m_mutex.unlock(); }

private:
	std::recursive_mutex m_mutex;
#endif

	friend class CondVar;
};

class CondVar {
public:
	CondVar() = default;

	void Wait(Mutex* mutex);
	bool WaitFor(Mutex* mutex, uint32_t micros);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	void Signal();
	void SignalAll();
#else
	void Signal() { m_cv.notify_one(); }
	void SignalAll() { m_cv.notify_all(); }
#endif

	KYTY_CLASS_NO_COPY(CondVar);

private:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// A CONDITION_VARIABLE, whose initial state is zero.
	void* m_cv = nullptr;
#else
	std::condition_variable_any m_cv;
#endif
};

class LockGuard {
public:
	using mutex_type = Mutex;

	// NOLINTNEXTLINE(google-runtime-references)
	explicit LockGuard(mutex_type& m): m_mutex(m) { m_mutex.Lock(); }

	~LockGuard() { m_mutex.Unlock(); }

	KYTY_CLASS_NO_COPY(LockGuard);

private:
	mutex_type& m_mutex;
};

} // namespace Common

#endif /* KYTY_COMMON_THREADS_H_ */
