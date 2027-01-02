#include "FileTimeTestUtil.h"
#include "common/assert.h"
#include "common/compileLimit.h"
#include "common/config.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/hostException.h"
#include "common/logging/log.h"
#include "common/longFrames.h"
#include "common/mappedOutput.h"
#include "common/particleCounts.h"
#include "common/platform/sysDbg.h"
#include "common/spareTime.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/virtualMemory.h"
#include "loader/particleCountHook.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace {

namespace VirtualMemory = Common::VirtualMemory;

constexpr uint64_t PAGE = 0x10000;
constexpr uint64_t BASE = 0x0000'0600'0000'0000ull;

TEST(VirtualMemory, AllocFixedRefusesMappedPagesAndFreeReleasesOnlyItsRange) {
	ASSERT_TRUE(VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::ReadWrite));
	ASSERT_TRUE(VirtualMemory::AllocFixed(BASE + PAGE, PAGE, VirtualMemory::Mode::ReadWrite));

	EXPECT_FALSE(VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::ReadWrite));
	EXPECT_FALSE(VirtualMemory::AllocFixed(BASE - PAGE, 2 * PAGE, VirtualMemory::Mode::ReadWrite));

	ASSERT_TRUE(VirtualMemory::Free(BASE, PAGE));
	EXPECT_FALSE(VirtualMemory::AllocFixed(BASE + PAGE, PAGE, VirtualMemory::Mode::ReadWrite));
	ASSERT_TRUE(VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::ReadWrite));

	EXPECT_TRUE(VirtualMemory::Free(BASE, PAGE));
	EXPECT_TRUE(VirtualMemory::Free(BASE + PAGE, PAGE));
}

volatile uint64_t g_fault_rsp = 0;

// Resolves the write fault on BASE by making the page writable.
bool MakeBaseWritable(const Common::HostException::ExceptionInfo& info) {
	g_fault_rsp = info.rsp;
	return info.type == Common::HostException::ExceptionType::AccessViolation &&
	       info.access_violation_type == Common::HostException::AccessViolationType::Write &&
	       info.access_violation_vaddr == BASE &&
	       VirtualMemory::Protect(BASE, PAGE, VirtualMemory::Mode::ReadWrite);
}

bool RefuseFault(const Common::HostException::ExceptionInfo& /*info*/) {
	return false;
}

TEST(HostException, TheFirstHandlerStaysInstalledAndResolvesFaults) {
	EXPECT_EXIT(
	    {
		    namespace HostException = Common::HostException;
		    const bool installs     = HostException::InstallHandler(MakeBaseWritable) &&
			                          HostException::InstallHandler(MakeBaseWritable) &&
			                          !HostException::InstallHandler(RefuseFault);
		    const bool mapped = VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::Read);
		    auto*      value  = reinterpret_cast<volatile uint32_t*>(BASE);
		    *value            = 7;
		    // The faulting frame's stack pointer lies just below this local.
		    const auto local  = reinterpret_cast<uint64_t>(&value);
		    const bool rsp_ok = g_fault_rsp <= local && local - g_fault_rsp < 0x10000;
		    std::_Exit(installs && mapped && *value == 7 && rsp_ok ? 0 : 1);
	    },
	    testing::ExitedWithCode(0), "");
}

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
volatile sig_atomic_t g_dispatched = 0;

// Refuses the fault if the guest signal it raises was delivered before the handler returned.
bool RaiseDispatchDuringFault(const Common::HostException::ExceptionInfo& info) {
	std::raise(Common::HostException::GuestSignalDispatchSignal());
	return g_dispatched == 0 && info.access_violation_vaddr == BASE &&
	       VirtualMemory::Protect(BASE, PAGE, VirtualMemory::Mode::ReadWrite);
}

TEST(HostException, GuestSignalWaitsUntilTheFaultHandlerReturns) {
	EXPECT_EXIT(
	    {
		    std::signal(Common::HostException::GuestSignalDispatchSignal(),
			            [](int) { g_dispatched = 1; });
		    const bool installs = Common::HostException::InstallHandler(RaiseDispatchDuringFault);
		    const bool mapped   = VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::Read);
		    *reinterpret_cast<volatile uint32_t*>(BASE) = 1;
		    std::_Exit(installs && mapped && g_dispatched == 1 ? 0 : 1);
	    },
	    testing::ExitedWithCode(0), "");
}
#endif

TEST(SysDbg, StackUsageReportsTheCallingThreadStackBase) {
	std::thread([] {
		const auto s = SysStackUsage();
		EXPECT_NE(s.reserved_addr, 0u);
		EXPECT_LT(s.reserved_addr, reinterpret_cast<uintptr_t>(&s));
	}).join();
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
constexpr int FATAL_EXIT_STATUS = 321;
#else
// POSIX keeps the low 8 bits of the exit status.
constexpr int FATAL_EXIT_STATUS = 321 & 0xff;
#endif

TEST(Assert, ExitMacrosEvaluateOnceAndExitWithTheFatalStatus) {
	int evaluations = 0;
	EXIT_IF(++evaluations == 0);
	EXIT_NOT_IMPLEMENTED(++evaluations == 0);
	EXPECT_EQ(evaluations, 2);

	EXPECT_EXIT(EXIT_IF(evaluations == 2), testing::ExitedWithCode(FATAL_EXIT_STATUS), "");
	EXPECT_EXIT(EXIT_NOT_IMPLEMENTED(true), testing::ExitedWithCode(FATAL_EXIT_STATUS), "");
	EXPECT_EXIT(EXIT("%d\n", evaluations), testing::ExitedWithCode(FATAL_EXIT_STATUS), "");
}

TEST(File, MissingFileStaysInvalidAndCreatedFileRoundTrips) {
	const auto path = std::filesystem::temp_directory_path() / "kyty_common_file_test.bin";
	std::filesystem::remove(path);

	Common::File missing;
	EXPECT_FALSE(missing.Open(path, Common::File::Mode::Read));
	EXPECT_TRUE(missing.IsInvalid());

	const uint32_t value = 0x12345678u;
	{
		Common::File out;
		ASSERT_TRUE(out.Create(path));
		out.Write(&value, sizeof(value));
		EXPECT_EQ(out.Size(), sizeof(value));
	}

	Common::File in;
	ASSERT_TRUE(in.Open(path, Common::File::Mode::Read));
	uint32_t read_value = 0;
	in.Read(&read_value, sizeof(read_value));
	EXPECT_EQ(read_value, value);
	EXPECT_TRUE(in.Seek(2));
	EXPECT_EQ(in.Tell(), 2u);
	in.Close();
	std::filesystem::remove(path);
}

TEST(File, NativeExistenceQueriesFollowTheEntryType) {
	const auto dir  = std::filesystem::temp_directory_path();
	const auto file = dir / "kyty_common_exists_test.bin";
	{
		Common::File out;
		ASSERT_TRUE(out.Create(file));
		const uint8_t byte = 1;
		out.Write(&byte, sizeof(byte));
	}

	EXPECT_TRUE(Common::File::IsDirectoryExisting(dir));
	EXPECT_TRUE(Common::File::IsDirectoryExisting(dir / ""));
	EXPECT_FALSE(Common::File::IsFileExisting(dir));
	EXPECT_EQ(Common::File::Size(dir), 0u);

	EXPECT_TRUE(Common::File::IsFileExisting(file));
	EXPECT_FALSE(Common::File::IsFileExisting(file / ""));
	EXPECT_FALSE(Common::File::IsDirectoryExisting(file));
	EXPECT_EQ(Common::File::Size(file), 1u);

	std::filesystem::remove(file);
	EXPECT_FALSE(Common::File::IsFileExisting(file));
}

TEST(File, GetTimesReportsExactNanoseconds) {
	const auto path = std::filesystem::temp_directory_path() / "kyty_common_time_test.bin";
	ASSERT_TRUE(Common::File().Create(path));
	// A multiple of 100 ns, the Windows file time unit.
	constexpr int64_t WRITE_NS = 1700000000123456700;
	SetUnixWriteTime(path, WRITE_NS);

	const auto times = Common::File::GetTimes(path);
	ASSERT_TRUE(times.has_value());
	EXPECT_EQ(times->write_ns, WRITE_NS);
	EXPECT_GT(times->access_ns, WRITE_NS);

	Common::File in(path, Common::File::Mode::Read);
	const auto   open_times = in.GetTimes();
	ASSERT_TRUE(open_times.has_value());
	EXPECT_EQ(open_times->write_ns, WRITE_NS);
	in.Close();
	std::filesystem::remove(path);
}

std::string ReadAll(const std::filesystem::path& path) {
	std::ifstream file(path, std::ios::binary);
	return {std::istreambuf_iterator<char>(file), {}};
}

TEST(Log, FileGetsPlainTextAndTheConsoleGetsEachLineOnce) {
	EXPECT_EXIT(
	    {
		    const auto dir =
		        std::filesystem::temp_directory_path() /
		        ("kyty_log_test_" +
				 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
		    std::filesystem::create_directories(dir);
		    const auto console_file = dir / "console.txt";
		    std::freopen(console_file.string().c_str(), "wb", stdout);
		    Log::Write({}, "p");
		    const auto log_file = dir / "log.txt";
		    std::ofstream(log_file) << "previous run";
		    Config::Initialize();
		    Config::ConfigOptions options;
		    options.printf_direction   = Config::LogDirection::File;
		    options.printf_output_file = log_file;
		    Config::Load(options);
		    Log::Initialize();
		    Log::Write(Log::Color::Red, "a");
		    Log::WriteToConsoleAndLog("b");
		    Log::Flush();
		    const bool file_ok = ReadAll(log_file) == "ab";

		    options.printf_direction = Config::LogDirection::Console;
		    Config::Load(options);
		    Log::Initialize();
		    Log::Write(Log::Color::Red, "c");
		    Log::WriteToConsoleAndLog("d");
		    const bool console_ok = ReadAll(console_file) == "pb\x1b[31mc\x1b[0md";

		    options.printf_direction = Config::LogDirection::Silent;
		    Config::Load(options);
		    Log::Initialize();
		    const bool      silent_ok = Log::IsSilent();
		    std::error_code ec;
		    std::filesystem::remove_all(dir, ec);
		    std::_Exit(file_ok && console_ok && silent_ok ? 0 : 1);
	    },
	    testing::ExitedWithCode(0), "");
}

TEST(StringUtils, PathRoundTripsUtf8) {
	constexpr std::string_view Utf8 = "dir/\xc3\xa9-\xe6\x97\xa5.bin";
	EXPECT_EQ(Common::PathToString(Common::PathFromUtf8(Utf8)), Utf8);
	EXPECT_EQ(Common::PathToGenericString(Common::PathFromUtf8(Utf8)), Utf8);
}

TEST(Thread, MutexIsRecursiveAndCondVarTimesOutOrWakes) {
	Common::Mutex   mutex;
	Common::CondVar cond_var;
	mutex.Lock();
	mutex.Lock();
	mutex.Unlock();
	EXPECT_FALSE(cond_var.WaitFor(&mutex, 1000));

	bool        ready = false;
	std::thread signaller([&] {
		Common::LockGuard lock(mutex);
		ready = true;
		cond_var.Signal();
	});
	while (!ready) {
		cond_var.Wait(&mutex);
	}
	mutex.Unlock();
	signaller.join();
}

TEST(Thread, SleepsAtLeastTheRequestedTimeAndIdsAreUniquePerThread) {
	Common::InitializeThreads();
	EXPECT_TRUE(Common::Thread::IsMainThread());

	const auto start = std::chrono::steady_clock::now();
	Common::Thread::SleepMicro(2000);
	EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::microseconds(2000));

	const int id = Common::Thread::GetThreadIdUnique();
	EXPECT_EQ(Common::Thread::GetThreadIdUnique(), id);
	int  other_id   = id;
	bool other_main = true;
	std::thread([&] {
		other_id   = Common::Thread::GetThreadIdUnique();
		other_main = Common::Thread::IsMainThread();
	}).join();
	EXPECT_NE(other_id, id);
	EXPECT_FALSE(other_main);
}

TEST(Thread, MayLeaveItsReservedCoreOnlyForCoresAsEfficient) {
	using Common::Thread::CoreProcessor;
	using Common::Thread::ProcessorsLikeCore;
	using Ids = std::vector<unsigned long>;

	const std::array<CoreProcessor, 3> one_class {{{10, 0, 0}, {11, 1, 0}, {12, 2, 0}}};
	EXPECT_EQ(ProcessorsLikeCore(one_class, 2), (Ids {10, 11, 12}));

	// Two P-cores with two SMT siblings each, then two E-cores.
	const std::array<CoreProcessor, 6> hybrid {
	    {{10, 0, 1}, {11, 0, 1}, {12, 2, 1}, {13, 2, 1}, {14, 4, 0}, {15, 5, 0}}};
	EXPECT_EQ(ProcessorsLikeCore(hybrid, 2), (Ids {10, 11, 12, 13}));
}

#ifdef __linux__
unsigned ReadCpuValue(int cpu, const char* file) {
	unsigned value = 0;
	std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/" + file) >> value;
	return value;
}

TEST(Thread, ReservesTheFastestCoreAndRestoresTheProcessAffinity) {
	Common::InitializeThreads();
	int       processor = -1;
	cpu_set_t reserved {};
	std::thread([&] {
		processor = Common::Thread::ReserveCoreForCurrentThread();
		ASSERT_EQ(sched_getaffinity(0, sizeof(reserved), &reserved), 0);
	}).join();
	cpu_set_t others {};
	ASSERT_EQ(sched_getaffinity(0, sizeof(others), &others), 0);
	const auto rank = [](int cpu) {
		return std::tuple(ReadCpuValue(cpu, "acpi_cppc/highest_perf"),
		                  ReadCpuValue(cpu, "cpufreq/cpuinfo_max_freq"),
		                  ReadCpuValue(cpu, "topology/thread_siblings_list"));
	};
	if (processor < 0) {
		// No core is reserved only where fewer than eight cores report a performance or frequency.
		cpu_set_t cores {};
		for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
			if (CPU_ISSET(cpu, &others)) {
				const auto [performance, frequency, first] = rank(cpu);
				if (performance != 0 || frequency != 0) {
					CPU_SET(first, &cores);
				}
			}
		}
		EXPECT_LT(CPU_COUNT(&cores), 8);
		return;
	}
	EXPECT_TRUE(CPU_ISSET(processor, &reserved));
	for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
		if (CPU_ISSET(cpu, &reserved)) {
			EXPECT_EQ(std::get<2>(rank(cpu)), std::get<2>(rank(processor))) << cpu;
		}
		if (CPU_ISSET(cpu, &others)) {
			EXPECT_LT(rank(cpu), rank(processor)) << cpu;
		}
	}

	cpu_set_t restored {};
	std::thread([&] {
		Common::Thread::RestoreProcessAffinity();
		ASSERT_EQ(sched_getaffinity(0, sizeof(restored), &restored), 0);
	}).join();
	CPU_OR(&reserved, &reserved, &others);
	EXPECT_TRUE(CPU_EQUAL(&restored, &reserved));
}
#endif

TEST(MappedOutput, HoldsWhatWasWrittenAndEndsWhereItIsCut) {
	const auto path = std::filesystem::temp_directory_path() / "kyty_mapped_output_test.bin";
	const auto read = [&path] {
		std::ifstream file(path, std::ios::binary);
		return std::string(std::istreambuf_iterator<char>(file), {});
	};
	const auto byte = [](size_t i, unsigned seed) { return static_cast<uint8_t>(i * 31 + (i >> 9) + seed); };

	// The second file is shorter than the first and replaces it.
	for (const size_t size: {size_t {9'000'001}, size_t {70'000}}) {
		Common::MappedOutput output;
		ASSERT_TRUE(output.Create(path, size + 100'000));
		const auto bytes = output.Bytes();
		ASSERT_EQ(bytes.size(), size + 100'000);
		for (size_t i = 0; i < size; i++) {
			bytes[i] = byte(i, static_cast<unsigned>(size));
		}
		EXPECT_FALSE(output.Finish(size + 100'001));
		const std::atomic_bool hurry = false; // In pieces, three for the first file.
		EXPECT_TRUE(output.Finish(size, &hurry));
		EXPECT_FALSE(output.Finish(size));
		EXPECT_TRUE(output.Bytes().empty());
		const auto content = read();
		ASSERT_EQ(content.size(), size);
		size_t wrong = 0;
		for (size_t i = 0; i < size; i++) {
			wrong += static_cast<uint8_t>(content[i]) != byte(i, static_cast<unsigned>(size));
		}
		EXPECT_EQ(wrong, 0u);
	}
	Common::MappedOutput output;
	EXPECT_FALSE(output.Create(path, 0));
	EXPECT_FALSE(output.Create(path / "below_a_file.bin", 1000));
	std::filesystem::remove(path);
}

uint64_t g_free_commit    = 0;
uint64_t g_process_commit = 0;

TEST(CompileLimit, StartsAsManyAsMemoryAllows) {
	using Common::CompileLimit;
	constexpr uint64_t GB = 1ull << 30u, Large = 200'000, Giant = 2'000'000, Small = 1000;
	const auto         free_commit = [] { return g_free_commit; };

	// Plenty: several large ones, each counted with what the others may still take.
	CompileLimit limit(true, free_commit);
	g_free_commit = CompileLimit::KeepFree + 3 * CompileLimit::Bytes(Large);
	EXPECT_TRUE(limit.TryStart(Large));
	EXPECT_TRUE(limit.TryStart(Large));
	EXPECT_TRUE(limit.TryStart(Large));
	EXPECT_FALSE(limit.TryStart(Large));
	limit.Finish(Large);
	EXPECT_TRUE(limit.TryStart(Large));
	for (int i = 0; i < 3; i++) {
		limit.Finish(Large);
	}

	// Nearly none: one of each kind still runs, so nothing waits forever.
	g_free_commit = GB / 4;
	EXPECT_TRUE(limit.TryStart(Giant));
	EXPECT_FALSE(limit.TryStart(Large));
	EXPECT_TRUE(limit.TryStart(Small));
	EXPECT_FALSE(limit.TryStart(Small));
	EXPECT_TRUE(limit.TryStart(0));
	limit.Finish(Small);
	EXPECT_TRUE(limit.TryStart(Small));
	limit.Finish(Giant);
	EXPECT_TRUE(limit.TryStart(Large));
	limit.Finish(Small);
	limit.Finish(Large);

	// Everything finished is forgotten.
	g_free_commit = CompileLimit::KeepFree + 2 * CompileLimit::Bytes(Large);
	EXPECT_TRUE(limit.TryStart(Large));
	EXPECT_TRUE(limit.TryStart(Large));

	CompileLimit off(false, free_commit);
	g_free_commit = 0;
	for (int i = 0; i < 20; i++) {
		EXPECT_TRUE(off.TryStart(Giant));
	}
	EXPECT_GT(Common::FreeCommitBytes(), 0u);
	EXPECT_GT(Common::FreeMemoryBytes(), 0u);
	EXPECT_LT(CompileLimit::BackgroundBytes(1000), CompileLimit::BackgroundBytes(100'000));
	EXPECT_EQ(CompileLimit::BackgroundBytes(400'000), 2ull << 30u);

	// A giant in the background does not hold back what the game waits for.
	CompileLimit game(true, free_commit);
	g_free_commit = CompileLimit::KeepFree + 2 * CompileLimit::Bytes(Large);
	EXPECT_TRUE(game.TryStart(Large));
	g_free_commit -= CompileLimit::BackgroundBytes(Large);
	EXPECT_FALSE(game.TryStart(Large));
	{
		const CompileLimit::InBackground background(Large);
		EXPECT_EQ(CompileLimit::BytesInBackground(), CompileLimit::BackgroundBytes(Large));
		EXPECT_TRUE(game.TryStart(Large));
		game.Finish(Large);
	}
	EXPECT_FALSE(game.TryStart(Large));
}

TEST(SpareTime, BeginsWorkOnlyWhileTheGameKeepsToItsLimit) {
	using namespace std::chrono_literals;
	using Common::SpareTime;
	constexpr SpareTime::Duration Limit = 16'667us;
	SpareTime                     spare;
	SpareTime::Clock::time_point  now {1h};
	const auto play = [&](SpareTime::Duration time, SpareTime::Duration frame) {
		for (const auto end = now + time; now < end;) spare.OnFlip(now += frame, Limit);
	};
	// Nothing was shown yet: only if the PC has cores to spare anyway.
	EXPECT_FALSE(spare.TryTake(now, 0s, false));
	EXPECT_TRUE(spare.TryTake(now, 0s, true));

	// At the limit, with the unevenness that real frames have. It takes a while to be sure, longer for long work.
	for (int i = 0; i < 90; i++) spare.OnFlip(now += i % 2 == 0 ? 16'200us : 17'100us, Limit);
	EXPECT_TRUE(spare.TryTake(now, 100ms, false));
	EXPECT_FALSE(spare.TryTake(now, 5s, false));
	play(6s, Limit);
	EXPECT_TRUE(spare.TryTake(now, 5s, false));

	// One frame of 30 ms ends it, and the next piece waits for longer as this one may have been the cause.
	spare.OnFlip(now += 30ms, Limit);
	EXPECT_FALSE(spare.TryTake(now, 0s, false));
	EXPECT_EQ(spare.Slowed(), 1u);
	EXPECT_EQ(spare.NeededCalm(), 2 * SpareTime::LeastCalm);
	play(1500ms, Limit);
	EXPECT_FALSE(spare.TryTake(now, 0s, false));
	play(1500ms, Limit);
	EXPECT_TRUE(spare.TryTake(now, 0s, false));
	play(10s, Limit);
	EXPECT_TRUE(spare.TryTake(now, 0s, false));
	EXPECT_EQ(spare.NeededCalm(), SpareTime::LeastCalm);

	// A game that nearly reaches its limit has nothing to spare, and no flips at all say nothing.
	play(10s, 18ms);
	EXPECT_FALSE(spare.TryTake(now, 0s, false));
	play(40s, Limit);
	EXPECT_TRUE(spare.TryTake(now, 1h, false)); // However long it takes, it has its turn.
	EXPECT_FALSE(spare.TryTake(now + 1s, 0s, false));

	// Works even if the first flip happens near the clock's epoch.
	SpareTime                    early;
	SpareTime::Clock::time_point t {10ms};
	early.OnFlip(t, Limit);
	for (int i = 0; i < 90; i++) early.OnFlip(t += Limit, Limit);
	EXPECT_TRUE(early.TryTake(t, 0s, false));
}

TEST(SpareTime, IdleSampleExpiresAfterAGapOrFailedRead) {
	using namespace std::chrono_literals;
	using Common::SpareTime;
	SpareTime::IdleSample        sample;
	SpareTime::Clock::time_point now {1h};
	uint64_t                     idle  = 1000;
	uint64_t                     all   = 2000;
	bool                         ok    = true;
	int                          reads = 0;
	const auto read = [&](uint64_t& out_idle, uint64_t& out_all) {
		reads++;
		if (!ok) return false;
		out_idle = idle;
		out_all  = all;
		return true;
	};

	// First read only establishes a baseline; within Interval no new read happens.
	EXPECT_FALSE(sample.IsHalfIdle(now, read));
	EXPECT_EQ(reads, 1);
	EXPECT_FALSE(sample.IsHalfIdle(now + 500ms, read));
	EXPECT_EQ(reads, 1);

	// Fresh 1 s interval with >= 50% idle reports true and caches for Interval.
	now += 1s;
	idle += 60;
	all += 100;
	EXPECT_TRUE(sample.IsHalfIdle(now, read));
	EXPECT_EQ(reads, 2);
	EXPECT_TRUE(sample.IsHalfIdle(now + 500ms, read));
	EXPECT_EQ(reads, 2);

	// A long gap expires the old baseline even if the whole gap averaged > 50% idle
	// (for example 50 s idle followed by 10 s busy).
	now += 60s;
	idle += 5000;
	all += 6000;
	EXPECT_FALSE(sample.IsHalfIdle(now, read));
	EXPECT_FALSE(sample.IsHalfIdle(now + 500ms, read));

	// The fresh interval that follows decides: busy stays false, then idle turns true.
	now += 1s;
	idle += 10;
	all += 100;
	EXPECT_FALSE(sample.IsHalfIdle(now, read));
	now += 1s;
	idle += 60;
	all += 100;
	EXPECT_TRUE(sample.IsHalfIdle(now, read));

	// A failed read clears the previous true and requires a fresh interval after recovery.
	now += 1s;
	ok = false;
	EXPECT_FALSE(sample.IsHalfIdle(now, read));
	EXPECT_FALSE(sample.IsHalfIdle(now + 500ms, read));
	now += 1s;
	ok = true;
	idle += 100;
	all += 100;
	EXPECT_FALSE(sample.IsHalfIdle(now, read)); // Rebaselines only.
	now += 1s;
	idle += 60;
	all += 100;
	EXPECT_TRUE(sample.IsHalfIdle(now, read));
}

TEST(CompileLimit, DoesNotDoubleCountConsumedCommit) {
	using Common::CompileLimit;
	constexpr uint64_t GB             = 1ull << 30u;
	constexpr uint64_t Giant          = 700'000;
	const uint64_t     giant_bytes    = CompileLimit::Bytes(Giant);
	const auto         free_commit    = [] { return g_free_commit; };
	const auto         process_commit = [] { return g_process_commit; };

	CompileLimit limit(true, free_commit, process_commit);
	g_free_commit    = 16 * GB;
	g_process_commit = 2 * GB;
	EXPECT_TRUE(limit.TryStart(Giant));

	// Running giant already committed 3.5 GiB: free drops and process commit rises by 3.5 GiB.
	const uint64_t consumed = (7 * GB) / 2;
	g_free_commit -= consumed;
	g_process_commit += consumed;
	ASSERT_GT(CompileLimit::KeepFree + 2 * giant_bytes, g_free_commit);

	EXPECT_TRUE(limit.TryStart(Giant));
	EXPECT_FALSE(limit.TryStart(Giant));
	limit.Finish(Giant);
	limit.Finish(Giant);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	EXPECT_GT(Common::ProcessCommitBytes(), 0u);
#endif
}

TEST(CompileLimit, HandlesNonMonotonicProcessCommitWithoutUnderflow) {
	using Common::CompileLimit;
	constexpr uint64_t GB             = 1ull << 30u;
	constexpr uint64_t Giant          = 700'000;
	const uint64_t     giant_bytes    = CompileLimit::Bytes(Giant);
	const auto         free_commit    = [] { return g_free_commit; };
	const auto         process_commit = [] { return g_process_commit; };

	CompileLimit limit(true, free_commit, process_commit);

	// process_commit drops below m_idle_commit: taken clamps to 0, full reservation stays enforced.
	g_process_commit = 2 * GB;
	g_free_commit    = CompileLimit::KeepFree + 2 * giant_bytes - 1;
	EXPECT_TRUE(limit.TryStart(Giant));
	g_process_commit = 1 * GB;
	EXPECT_FALSE(limit.TryStart(Giant));
	g_free_commit = CompileLimit::KeepFree + 2 * giant_bytes;
	EXPECT_TRUE(limit.TryStart(Giant));
	limit.Finish(Giant);
	limit.Finish(Giant);

	// process_commit rises above m_idle_commit + m_reserved: remaining clamps to 0, KeepFree + Bytes still enforced.
	g_process_commit = 2 * GB;
	g_free_commit    = CompileLimit::KeepFree + giant_bytes;
	EXPECT_TRUE(limit.TryStart(Giant));
	g_process_commit = 2 * GB + giant_bytes + 4 * GB;
	g_free_commit    = CompileLimit::KeepFree + giant_bytes - 1;
	EXPECT_FALSE(limit.TryStart(Giant));
	g_free_commit = CompileLimit::KeepFree + giant_bytes;
	EXPECT_TRUE(limit.TryStart(Giant));
	limit.Finish(Giant);
	limit.Finish(Giant);
}

using Common::LongFrames::Part;
using Common::LongFrames::Who;

TEST(DebugCounters, CopiesCountByWhereTheirEndsAre) {
	using namespace Common::DebugCounters;
	EXPECT_EQ(CopyCounter(true, false, true), Counter::TextureUploadBytes);
	EXPECT_EQ(CopyCounter(false, false, true), Counter::BufferUploadBytes);
	EXPECT_EQ(CopyCounter(true, true, false), Counter::TextureDownloadBytes);
	EXPECT_EQ(CopyCounter(false, true, false), Counter::BufferDownloadBytes);
	// A render target loaded from a buffer that a shader wrote never leaves the card.
	EXPECT_EQ(CopyCounter(true, true, true), Counter::CardCopyBytes);
	EXPECT_EQ(CopyCounter(false, true, true), Counter::CardCopyBytes);
}

TEST(LongFrames, OnlyLongOnesCount) {
	using Common::LongFrames::IsLong;
	EXPECT_FALSE(IsLong(150.0, 60.0));
	EXPECT_TRUE(IsLong(150.1, 140.0));
	EXPECT_FALSE(IsLong(100.0, 20.0));
	EXPECT_TRUE(IsLong(101.0, 33.0));
	EXPECT_FALSE(IsLong(101.0, 34.0));
	EXPECT_FALSE(IsLong(101.0, 0.0)); // The first.
}

TEST(LongFrames, NamesTheLargestPartAndWhatIsLeft) {
	Common::LongFrames::Frame frame;
	frame.ms                            = 300;
	frame.Of(Who::Gpu, Part::Readback)  = 180;
	frame.Of(Who::Gpu, Part::Unmap)     = 20;
	frame.ran[static_cast<size_t>(Who::Gpu)] = 70;
	Attribute(frame);
	EXPECT_EQ(frame.cause.who, Who::Gpu);
	EXPECT_EQ(frame.cause.part, Part::Readback);
	EXPECT_FLOAT_EQ(frame.Of(Who::Gpu, Part::Ran), 70.0f);
	EXPECT_FLOAT_EQ(frame.Of(Who::Gpu, Part::Unknown), 30.0f);
	// Nothing is known of the game's thread, and the line says so.
	EXPECT_FLOAT_EQ(frame.Of(Who::Game, Part::Unknown), 300.0f);
	frame.allocated       = 3;
	frame.allocated_bytes = 26u << 20u;
	frame.freed           = 1;
	frame.freed_bytes     = 16u << 20u;
	frame.page_faults     = (26u + 218u) << 8u;
	const auto line = Describe(frame);
	EXPECT_NE(line.find("62464 page faults (218 MB more than allocated)"), std::string::npos) << line;
	EXPECT_NE(line.find("video memory allocated 3x 26 MB, freed 1x 16 MB"), std::string::npos) << line;
	EXPECT_NE(line.find("300 ms, GPU thread: readbacks"), std::string::npos) << line;
	EXPECT_NE(line.find("GPU thread: readbacks 180, running 70, unknown 30, unmaps 20"), std::string::npos) << line;
	EXPECT_NE(line.find("game's frame thread: unknown 300"), std::string::npos) << line;

	// Without the time on a core, all that is left is unknown. More than the frame's length leaves nothing.
	frame.ran = {};
	Attribute(frame);
	EXPECT_FLOAT_EQ(frame.Of(Who::Gpu, Part::Unknown), 100.0f);
	frame.ran[static_cast<size_t>(Who::Gpu)] = 5000;
	Attribute(frame);
	EXPECT_FLOAT_EQ(frame.Of(Who::Gpu, Part::Ran), 100.0f);
	EXPECT_FLOAT_EQ(frame.Of(Who::Gpu, Part::Unknown), 0.0f);
	frame.Of(Who::Gpu, Part::Readback) = 400;
	Attribute(frame);
	EXPECT_FLOAT_EQ(frame.Of(Who::Gpu, Part::Ran), 0.0f);
	EXPECT_FLOAT_EQ(frame.Of(Who::Gpu, Part::Unknown), 0.0f);
}

TEST(LongFrames, FewerPageFaultsThanAllocatedAreNone) {
	Common::LongFrames::Frame frame;
	frame.page_faults     = 10;
	frame.allocated_bytes = 26u << 20u;
	const auto line = Describe(frame);
	EXPECT_NE(line.find("10 page faults (0 MB more than allocated)"), std::string::npos) << line;
}

TEST(LongFrames, FollowsAWaitToTheOtherThread) {
	const auto cause = [](auto&& fill) {
		Common::LongFrames::Frame frame;
		frame.ms = 400;
		fill(frame);
		Attribute(frame);
		return std::pair {frame.cause.who, frame.cause.part};
	};
	EXPECT_EQ(cause([](auto& frame) {
		          frame.Of(Who::Gpu, Part::Recorder)   = 350;
		          frame.Of(Who::Recorder, Part::Load)  = 300;
	          }),
	          std::pair(Who::Recorder, Part::Load));
	EXPECT_EQ(cause([](auto& frame) {
		          frame.Of(Who::Gpu, Part::Recorder)     = 350;
		          frame.Of(Who::Recorder, Part::Submit)  = 30;
	          }),
	          std::pair(Who::Gpu, Part::Recorder));
	EXPECT_EQ(cause([](auto& frame) {
		          frame.Of(Who::Gpu, Part::NoList) = 350;
		          frame.Of(Who::Game, Part::Files) = 300;
	          }),
	          std::pair(Who::Game, Part::Files));
	EXPECT_EQ(cause([](auto& frame) { frame.Of(Who::Gpu, Part::NoList) = 350; }),
	          std::pair(Who::Game, Part::Unknown));
	EXPECT_EQ(cause([](auto& frame) {
		          frame.Of(Who::Gpu, Part::Labels) = 350;
		          frame.submission_ms              = 250;
	          }),
	          std::pair(Who::Completion, Part::Card));
	EXPECT_EQ(cause([](auto& frame) {
		          frame.Of(Who::Gpu, Part::Recorder)  = 390;
		          frame.Of(Who::Present, Part::Acquire) = 250;
	          }),
	          std::pair(Who::Present, Part::Acquire));
	EXPECT_EQ(cause([](auto& frame) {
		          frame.Of(Who::Gpu, Part::Compile) = 390;
		          frame.paused_ms                   = 360;
	          }),
	          std::pair(Who::Gpu, Part::Paused));
}

TEST(LongFrames, SummaryCountsPastTheLastLine) {
	Common::LongFrames::Summary summary;
	EXPECT_EQ(summary.Text(), "Long frames: none\n");
	Common::LongFrames::Frame frame;
	for (uint32_t i = 1; i <= 250; ++i) {
		frame.at_s  = i;
		frame.ms    = 150.0 + i;
		frame.cause = i <= 50 ? Common::LongFrames::Cause {Who::Files, Part::Files}
		                      : Common::LongFrames::Cause {Who::Gpu, Part::Unmap};
		EXPECT_EQ(summary.Add(frame), i <= Common::LongFrames::Summary::MaxLines);
		summary.Count(true, i <= 200);
		summary.Count(false, i <= 5);
	}
	const auto text = summary.Text();
	EXPECT_NE(text.find("allocated or freed in 200 of 250 (80.0 %), and in 5 of 250 other frames (2.0 %)"),
	          std::string::npos) << text;
	EXPECT_NE(text.find("Long frames: 250, 68.9 s together, the first 200 have a line\n"), std::string::npos) << text;
	EXPECT_LT(text.find("200 of 60.1 s mainly by GPU thread: unmaps"), text.find("50 of 8.8 s mainly by file reads"))
	    << text;
	EXPECT_NE(text.find("400 ms at 250.0 s"), std::string::npos) << text;
	EXPECT_NE(text.find("391 ms at 241.0 s"), std::string::npos) << text;
	EXPECT_EQ(text.find("390 ms at"), std::string::npos) << text;
}

TEST(LongFrames, IntervalsTellHowEvenTheyAre) {
	using Common::LongFrames::Intervals;
	EXPECT_EQ(Intervals {}.Text(), "0 median 0.0 p95 0.0 p99 0.0 longest 0.0, change 0.0, over 1.5x 0 2x 0");
	Intervals even, uneven;
	for (int i = 0; i < 40; ++i) {
		even.Add(40.0);
		uneven.Add(i % 10 == 9 ? 85.0 : i % 2 == 0 ? 30.0 : 40.0);
	}
	uneven.Add(65.0);
	EXPECT_EQ(even.Text(), "40 median 40.0 p95 40.0 p99 40.0 longest 40.0, change 0.0, over 1.5x 0 2x 0");
	EXPECT_EQ(uneven.Median(), 40.0);
	const auto text = uneven.Text();
	EXPECT_NE(text.find("41 median 40.0 p95 85.0 p99 85.0 longest 85.0"), std::string::npos) << text;
	EXPECT_NE(text.find("over 1.5x 5 2x 4"), std::string::npos) << text;
}

TEST(LongFrames, SlowFramesAreHeldAgainstTheUsualOnes) {
	using namespace Common::LongFrames;
	FramePage page;
	EXPECT_EQ(page.Text(), "");
	for (int i = 0; i < 50; ++i) {
		Frame frame;
		frame.at_s                         = i;
		frame.ms                           = 40;
		frame.Of(Who::Gpu, Part::Readback) = 4;
		frame.upload_bytes                 = 10u << 20u;
		if (i % 7 == 3) { // Seven, of which the first two are the shortest.
			frame.ms                                               = 70 + i;
			frame.Of(Who::Gpu, Part::Readback)                     = 1;
			frame.Of(Who::Gpu, Part::Protect)                      = 33;
			frame.Of(Who::Game, Part::Ran)                         = 1; // Too little to tell.
			frame.things[static_cast<size_t>(Thing::ImageLoaded)]  = {12, 30u << 20u};
		}
		page.Add(frame);
	}
	const auto text = page.Text();
	EXPECT_EQ(std::ranges::count(text, '\n'), 5) << text;
	EXPECT_EQ(text.find("at 3.0 s"), std::string::npos) << text;
	EXPECT_LT(text.find("at 17.0 s: 87 ms, usual 40"), text.find("at 45.0 s: 115 ms, usual 40")) << text;
	EXPECT_NE(text.find("GPU thread: page protection +33 readbacks -3;"), std::string::npos) << text;
	EXPECT_EQ(text.find("game:"), std::string::npos) << text;
	EXPECT_NE(text.find("uploads MB 10.0/10.0, images loaded 12.0/0.0, MB 30.0/0.0"), std::string::npos) << text;
}

TEST(LongFrames, SumsThePartsOfAThread) {
	using namespace Common::LongFrames;
	PartSums sums;
	Frame    frame;
	frame.ms                         = 40;
	frame.Of(Who::Game, Part::Ran)   = 25;
	frame.Of(Who::Game, Part::Files) = 0.02f;
	frame.Of(Who::Gpu, Part::Card)   = 9;
	sums.Add(frame, Who::Game);
	frame.ms                            = 50;
	frame.Of(Who::Game, Part::Readback) = 60;
	sums.Add(frame, Who::Game);
	EXPECT_EQ(sums.Text(), "2 frames of 45.0 ms | readbacks 30.0 | running 25.0");
	EXPECT_EQ(PartSums {}.Text(), "0 frames of 0.0 ms");
}

TEST(LongFrames, OnlyTheOutermostPartOfAWatchedThreadCounts) {
	using namespace Common::LongFrames;
	const auto& track = Detail::g_tracks[static_cast<size_t>(Who::Store)];
	const auto  of    = [&](Part part) { return track.done[static_cast<size_t>(part)].load(); };
	std::thread([&] {
		{ const Scope unwatched(Part::Save); }
		EXPECT_EQ(of(Part::Save), 0u);
		Watch(Who::Store);
		Watch(Who::Free); // It stays what it was.
		{
			const RunningScope outer(Part::Save);
			const Scope        inner(Part::Files);
			EXPECT_NE(track.current.load(), 0u);
		}
	}).join();
	EXPECT_EQ(track.current.load(), 0u);
	EXPECT_NE(of(Part::Save), 0u);
	EXPECT_EQ(of(Part::Files), 0u);
}

TEST(LongFrames, WriteFaultIsItsOwnPartAndPausesForReadback) {
	using namespace Common::LongFrames;
	const auto&    track     = Detail::g_tracks[static_cast<size_t>(Who::Profile)];
	const auto     of        = [&](Part part) { return track.done[static_cast<size_t>(part)].load(); };
	const uint64_t wf_before = of(Part::WriteFault);
	const uint64_t rb_before = of(Part::Readback);
	std::thread([&] {
		Watch(Who::Profile);
		const Scope outer(Part::WriteFault);
		for (const auto t = Detail::Ticks(); Detail::Ticks() == t;) {
		}
		{
			const PausePart paused(Part::WriteFault);
			const Scope     inner(Part::Readback);
			EXPECT_EQ(track.current.load() & ((1u << Detail::PartBits) - 1u),
			          static_cast<uint64_t>(Part::Readback));
			for (const auto t = Detail::Ticks(); Detail::Ticks() == t;) {
			}
		}
		EXPECT_EQ(track.current.load() & ((1u << Detail::PartBits) - 1u),
		          static_cast<uint64_t>(Part::WriteFault));
	}).join();
	EXPECT_EQ(track.current.load(), 0u);
	EXPECT_GT(of(Part::WriteFault), wf_before);
	EXPECT_GT(of(Part::Readback), rb_before);

	Frame frame;
	frame.ms                              = 40;
	frame.Of(Who::Game, Part::WriteFault) = 6;
	frame.ran[static_cast<size_t>(Who::Game)] = 20;
	Attribute(frame);
	const auto line = Describe(frame);
	EXPECT_NE(line.find("write fault handler 6"), std::string::npos) << line;
}

TEST(LongFrames, FrameAltPicksAlternatingWindow) {
	using namespace Common::LongFrames;
	std::vector<GameFrame> frames;
	for (int i = 0; i < 6; ++i) {
		frames.push_back({33.0, 0.0, 0.0, 0.0, 0, 0});
	}
	for (int i = 0; i < 10; ++i) {
		const bool odd = (i % 2) == 1;
		frames.push_back({odd ? 53.0 : 17.5, odd ? 34.8 : 0.0, 0.0, odd ? 0.5 : 0.0,
		                  odd ? 0x503dcd0000ull : 0ull, odd ? 0xa6f3a76234a50f1aull : 0ull});
	}
	const auto line = FormatFrameAlt(frames);
	EXPECT_EQ(line.find("33.0"), std::string::npos) << line;
	EXPECT_NE(line.find("FRAME_ALT (frame/rb/suspend/flip ms, top_rb): 17.5/0.0/0.0/0.0 - | 53.0/34.8/0.0/0.5 "
	                    "0x503dcd0000/a6f3a76234a50f1a"),
	          std::string::npos)
	    << line;
}

TEST(LongFrames, GameSampleFormatsKernelAndTopRips) {
	using namespace Common::LongFrames;
	const auto off = FormatGameSample(4.25, 31.5, {}, false);
	EXPECT_EQ(off, "  GT_SAMPLE: kernel 4.25 ms/fr, user 31.50 ms/fr (RIP sampling off)\n");

	const std::array<uint64_t, 6> rips {0x1000, 0x2000, 0x1000, 0x1000, 0x3000, 0x2000};
	const auto                    on = FormatGameSample(3.0, 28.0, rips, true);
	EXPECT_EQ(on, "  GT_SAMPLE: kernel 3.00 ms/fr, user 28.00 ms/fr, 6 samples, top5 RIPs: 0x1000 50.0%, "
	              "0x2000 33.3%, 0x3000 16.7%\n");
}

// An emitter as the game lays it out, with its GPU. Read is the game's load of the count, Step what it
// does next. The counts the GPU copies arrive `lag` steps later.
class Emitter {
public:
	explicit Emitter(uint32_t lag): m_lag(lag) {
		Set<uint64_t>(memory, 0x30, Address(definition));
		Set<uint64_t>(memory, 0x38, Address(m_effect));
		Set<uint8_t>(memory, 0x90, 1);
		Set<uint64_t>(memory, 0xb8, UINT64_MAX);
		Set<uint64_t>(memory, 0x118, Address(m_constants));
		Set<uint64_t>(m_effect, 0x60, Address(memory));
		Set<uint64_t>(definition, 0x18, 77);
		Set<uint32_t>(definition, 0xb8, 1);
		Set<uint32_t>(definition, 0x220, 1);
	}
	template <typename T, size_t N>
	static void Set(std::array<uint64_t, N>& target, size_t offset, T value) {
		std::memcpy(reinterpret_cast<uint8_t*>(target.data()) + offset, &value, sizeof(value));
	}
	template <size_t N>
	static uint64_t Address(const std::array<uint64_t, N>& target) {
		return reinterpret_cast<uint64_t>(target.data());
	}

	// Without a record the game takes 0 itself.
	uint32_t Read(bool closed = true) {
		given = 0;
		if (m_record != 0) {
			Set<uint32_t>(m_records[m_area], 4, alive);
			for (size_t i = 0; i < 6; ++i) {
				Set(m_records[m_area], ParticleCounts::BoxOffsets[i],
				    centre * static_cast<float>(i % 3 + 1) + (i < 3 ? -1.0f : 1.0f));
			}
			given = ParticleCounts::Take(Address(memory), [&](uint64_t vaddr) {
				// The box is only asked for once the load of the count has opened the page.
				EXPECT_TRUE(vaddr == m_record + 4 || vaddr == m_record + 0x2c);
				return closed && vaddr == m_record + 4;
			});
		}
		Set<uint32_t>(m_constants, 0x30, given);
		return given;
	}
	// `dead` of the old and new particles end in it.
	void Step(uint32_t spawned, uint32_t dead, bool dispatched = true) {
		EXPECT_LE(alive, given);
		const auto capacity = given + spawned;
		Set<uint32_t>(m_constants, 0x2c, capacity);
		auto* slot = ParticleCounts::g_table.load()->Find(Address(m_constants));
		Copy  copy;
		if (dispatched && slot != nullptr && slot->Read(copy.handed) && copy.handed.count == given) {
			EXPECT_EQ(copy.handed.record, m_record);
			copy.count = alive;
			copy.box   = ParticleCounts::LoadBox(m_record);
		} else {
			copy = {};
		}
		m_copies.push_back(copy);
		if (m_copies.size() > m_lag) {
			const auto landed = m_copies.front();
			m_copies.pop_front();
			if (landed.handed.record != 0) {
				ParticleCounts::NoteCopy(*slot, landed.handed, landed.count,
				                         landed.handed.has_box ? &landed.box : nullptr);
			}
		}
		alive += spawned;
		alive -= std::min(dead, alive);
		m_area ^= 1u;
		SetRecord(capacity != 0 ? Address(m_records[m_area]) : 0);
	}
	// Something is attached to it, so the game reads its box too.
	void Attach() {
		Set<uint32_t>(definition, 0x80, 1);
		Set<uint64_t>(memory, 0xb8, 5);
	}
	// The centre the game gets on the first axis. On the others it is twice and three times as far.
	float Centre() {
		const auto sum = ParticleCounts::BoxSum(Address(memory));
		EXPECT_EQ(sum[1], 2 * sum[0]);
		EXPECT_EQ(sum[2], 3 * sum[0]);
		EXPECT_EQ(sum[3], sum[2]);
		return sum[0] / 2;
	}
	// The game ends it and makes another one in the same memory. Copies stay on their way.
	void Replace() {
		m_constants.fill(0);
		alive = given = 0;
		SetRecord(0);
	}

	std::array<uint64_t, 0x1b0 / 8> memory {};
	std::array<uint64_t, 0x228 / 8> definition {};
	uint32_t                        alive = 0, given = 0;
	float                           centre = 0; // Of the box in the record of this step.

private:
	struct Copy {
		ParticleCounts::Handover handed;
		uint32_t                 count = 0;
		ParticleCounts::Box      box {};
	};

	void SetRecord(uint64_t record) {
		m_record = record;
		Set<uint64_t>(memory, 0x120, record);
	}

	std::array<uint64_t, 0x68 / 8>         m_effect {};
	std::array<uint64_t, 0xe8 / 8>         m_constants {};
	std::array<std::array<uint64_t, 8>, 2> m_records {};
	std::deque<Copy>                       m_copies;
	uint32_t                               m_lag;
	uint32_t                               m_area   = 0;
	uint64_t                               m_record = 0;
};

class ParticleCountsTest: public testing::Test {
protected:
	void SetUp() override {
		ParticleCounts::Start(ParticleCounts::Mode::On);
		(void)AllWaits();
	}
	void TearDown() override { ParticleCounts::Start(ParticleCounts::Mode::Off); }

	// How often an emitter waited since the last call.
	static uint64_t Waits(ParticleCounts::Reason reason) {
		return ParticleCounts::g_stats.waits[reason].exchange(0);
	}
	static uint64_t AllWaits() {
		uint64_t all = 0;
		for (auto& waits: ParticleCounts::g_stats.waits) {
			all += waits.exchange(0);
		}
		return all;
	}
};

TEST_F(ParticleCountsTest, BoundsHoldAndFollowTheEmitter) {
	const auto too_low = ParticleCounts::g_stats.too_low.load();
	for (const uint32_t lag: {0u, 1u, 3u}) {
		std::mt19937 random(lag);
		Emitter      emitter(lag);
		for (uint32_t frame = 0; frame < 2000; ++frame) {
			(void)emitter.Read();
			// Too high only by those that ended since the count it is based on.
			ASSERT_GE(emitter.given, emitter.alive) << frame;
			ASSERT_LE(emitter.given, emitter.alive + (lag + 1) * 50) << frame;
			if (frame % 200 == 199) {
				ASSERT_EQ(emitter.given, 0u) << "an emitter without particles goes on";
			}
			const bool     spawns  = frame % 200 < 100;
			const uint32_t spawned = spawns ? random() % 20 : 0;
			const uint32_t dead    = spawns ? random() % 20 : 50;
			emitter.Step(spawned, dead);
		}
	}
	EXPECT_EQ(AllWaits(), 0u);
	EXPECT_EQ(ParticleCounts::g_stats.too_low.load(), too_low);
}

TEST_F(ParticleCountsTest, FirstStepsAreBoundByWhatWasSpawned) {
	Emitter emitter(3);
	EXPECT_EQ(emitter.Read(), 0u);
	emitter.Step(10, 4);
	EXPECT_EQ(emitter.Read(), 10u); // 6 are alive.
	emitter.Step(5, 0);
	EXPECT_EQ(emitter.Read(), 15u); // 11 are alive.
	EXPECT_EQ(emitter.Read(false), 11u) << "an open page has the real count";
	emitter.Step(1, 0);
	EXPECT_EQ(emitter.Read(), 12u);
	EXPECT_EQ(AllWaits(), 0u);
}

TEST_F(ParticleCountsTest, AnotherEmitterAtTheSameAddressStartsAnew) {
	Emitter emitter(2);
	for (uint32_t i = 0; i < 20; ++i) {
		(void)emitter.Read();
		emitter.Step(50, 0);
	}
	emitter.Replace();
	(void)emitter.Read();
	emitter.Step(3, 1);
	for (uint32_t i = 0; i < 6; ++i) {
		EXPECT_EQ(emitter.Read(), i < 3 ? 3u : 2u) << i;
		emitter.Step(0, 0);
	}
}

TEST_F(ParticleCountsTest, WaitsWhereABoundWillNotDo) {
	using namespace ParticleCounts;
	const auto expect = [](Reason reason, auto&& change) {
		Emitter emitter(0);
		(void)emitter.Read();
		emitter.Step(10, 4);
		change(emitter);
		EXPECT_EQ(emitter.Read(), reason == ReasonCount ? 10u : 6u) << reason;
		if (reason != ReasonCount) {
			EXPECT_EQ(Waits(reason), 1u) << ReasonNames[reason];
		}
		EXPECT_EQ(AllWaits(), 0u) << reason;
	};
	expect(ReasonCount, [](Emitter&) {});
	expect(ReasonCount, [](Emitter& e) { Emitter::Set<uint32_t>(e.definition, 0xbc, 11); });
	expect(Maximum, [](Emitter& e) { Emitter::Set<uint32_t>(e.definition, 0xbc, 10); });
	expect(ReasonCount, [](Emitter& e) { Emitter::Set<uint32_t>(e.definition, 0x168, 4); });
	expect(KeepAlive, [](Emitter& e) {
		Emitter::Set<uint32_t>(e.definition, 0x168, 4);
		Emitter::Set<uint8_t>(e.memory, 0x90, 0);
	});
	expect(List1c, [](Emitter& e) { Emitter::Set<uint32_t>(e.definition, 0xb8, 0); });
	expect(List20, [](Emitter& e) { Emitter::Set<uint32_t>(e.definition, 0x220, 0); });
	expect(ReasonCount, [](Emitter& e) { Emitter::Set<uint32_t>(e.definition, 0x80, 1); });
	expect(BoxCentre, [](Emitter& e) {
		Emitter::Set<uint32_t>(e.definition, 0x80, 1);
		Emitter::Set<uint64_t>(e.memory, 0xb8, 5);
	});
	Emitter child(0);
	Emitter::Set<uint32_t>(child.definition, 0x168, 1);
	const auto beside = [&](Emitter& e) {
		Emitter::Set<uint64_t>(e.memory, 0xf8, Emitter::Address(child.memory));
	};
	expect(ReasonCount, beside);
	Emitter::Set<uint64_t>(child.definition, 0x170, 77);
	expect(Children, beside);
}

TEST_F(ParticleCountsTest, WithoutCountsFromTheGpuItWaitsNowAndThen) {
	Emitter emitter(0);
	(void)emitter.Read();
	for (uint32_t i = 0; i < 90; ++i) {
		emitter.Step(1, 1, false);
		EXPECT_LE(emitter.Read(), ParticleCounts::Ledger::MaxAge + 0u);
	}
	EXPECT_EQ(Waits(ParticleCounts::Overdue), 10u);
}

TEST_F(ParticleCountsTest, BoxesComeFromTheLastFinishedStep) {
	for (const uint32_t lag: {0u, 1u, 3u}) {
		ParticleCounts::Start(ParticleCounts::Mode::On);
		ParticleCounts::g_gives_boxes = true;
		Emitter emitter(lag);
		emitter.Attach();
		(void)emitter.Read();
		emitter.Step(10, 4);
		for (uint32_t step = 1; step < 100; ++step) {
			emitter.centre = static_cast<float>(step);
			ASSERT_GE(emitter.Read(), emitter.alive);
			const auto behind = emitter.centre - emitter.Centre();
			if (step == 1) {
				ASSERT_EQ(behind, 0.0f) << "no box was known";
			} else {
				ASSERT_GE(behind, 1.0f) << step;
				ASSERT_LE(behind, static_cast<float>(lag + 1)) << step;
			}
			emitter.Step(5, 5);
		}
		EXPECT_EQ(Waits(ParticleCounts::BoxCentre), 1u) << lag;
		EXPECT_EQ(AllWaits(), 0u) << lag;
	}
}

TEST_F(ParticleCountsTest, BoxesDoNotGetOld) {
	ParticleCounts::g_gives_boxes = true;
	Emitter emitter(0);
	emitter.Attach();
	(void)emitter.Read();
	emitter.Step(10, 4);
	for (uint32_t step = 1; step < 90; ++step) {
		emitter.centre = static_cast<float>(step);
		(void)emitter.Read();
		ASSERT_LT(emitter.centre - emitter.Centre(), static_cast<float>(ParticleCounts::Ledger::MaxAge));
		emitter.Step(1, 1, false); // Its counts and boxes never come back.
	}
	EXPECT_GE(Waits(ParticleCounts::BoxCentre), 10u);
}

TEST_F(ParticleCountsTest, AnotherEmitterDoesNotGetTheOldBox) {
	ParticleCounts::g_gives_boxes = true;
	Emitter emitter(2);
	emitter.Attach();
	emitter.centre = 100;
	for (uint32_t i = 0; i < 10; ++i) {
		(void)emitter.Read();
		emitter.Step(5, 1);
	}
	emitter.Replace();
	(void)emitter.Read();
	emitter.Step(5, 0);
	emitter.centre = 500;
	for (uint32_t i = 0; i < 6; ++i) {
		(void)emitter.Read();
		EXPECT_EQ(emitter.Centre(), 500.0f) << i;
		emitter.Step(1, 1);
	}
}

TEST_F(ParticleCountsTest, CheckModeGivesTheRealBox) {
	auto& stats = ParticleCounts::g_stats;
	ParticleCounts::Start(ParticleCounts::Mode::Check);
	ParticleCounts::g_gives_boxes = true;
	const auto wrong              = stats.card_boxes_wrong.load();
	stats.boxes = stats.card_boxes = stats.most_box_off = 0;
	Emitter emitter(1);
	emitter.Attach();
	(void)emitter.Read();
	emitter.Step(10, 4);
	for (uint32_t step = 1; step < 50; ++step) {
		emitter.centre = static_cast<float>(step);
		EXPECT_EQ(emitter.Read(), emitter.alive);
		EXPECT_EQ(emitter.Centre(), emitter.centre);
		emitter.Step(5, 5);
	}
	EXPECT_EQ(stats.boxes.load(), 48u);
	EXPECT_EQ(stats.card_boxes.load(), 48u);
	EXPECT_EQ(stats.card_boxes_wrong.load(), wrong);
	// Two steps behind, each by 1, 2 and 3 on the axes.
	EXPECT_NEAR(static_cast<double>(stats.most_box_off.load()), 2000 * std::sqrt(14.0), 2.0);

	ParticleCounts::Slot     slot;
	ParticleCounts::Handover handed {.record = 64, .count = 1, .version = 2, .has_box = true};
	const ParticleCounts::Box other {1};
	ParticleCounts::NoteCopy(slot, handed, 1, &other);
	EXPECT_EQ(stats.card_boxes_wrong.load(), wrong + 1);
}

// The game's own code around its load of the box, before and after it is replaced.
TEST_F(ParticleCountsTest, HookGivesTheBoxInTheGamesCode) {
	using Hook = Loader::ParticleCountHook;
	constexpr uint64_t page = Hook::BoxOffset / PAGE * PAGE;
	ASSERT_TRUE(VirtualMemory::AllocFixed(BASE + page, PAGE, VirtualMemory::Mode::ExecuteReadWrite));
	auto* memory = reinterpret_cast<uint8_t*>(BASE);
	auto* code   = memory + Hook::BoxOffset;
	std::ranges::copy(Hook::Box, code);
	EXPECT_TRUE(Hook::MatchesBox(memory));
	code[20] ^= 1;
	EXPECT_FALSE(Hook::MatchesBox(memory));
	code[20] ^= 1;
	// push rbx; push r14; sub rsp, 8; mov rbx, rdi; mov r14, rsi; mov rax, [rbx+0x30]
	constexpr std::array<uint8_t, 17> begin {0x53, 0x41, 0x56, 0x48, 0x83, 0xec, 0x08, 0x48, 0x89,
	                                         0xfb, 0x49, 0x89, 0xf6, 0x48, 0x8b, 0x43, 0x30};
	// vmovups [r14], xmm1; mov [r14+0x10], rax; add rsp, 8; pop r14; pop rbx; ret
	constexpr std::array<uint8_t, 17> end {0xc4, 0xc1, 0x78, 0x11, 0x0e, 0x49, 0x89, 0x46, 0x10,
	                                       0x48, 0x83, 0xc4, 0x08, 0x41, 0x5e, 0x5b, 0xc3};
	std::ranges::copy(begin, code - begin.size());
	std::ranges::copy(end, code + Hook::Box.size());
	struct Result {
		std::array<float, 4> sum {};
		uint64_t             definition = 0;
	};
	const auto run = reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, Result*)>(code - begin.size());

	Emitter emitter(0);
	emitter.Attach();
	(void)emitter.Read();
	emitter.Step(10, 4);
	const auto expect = [&](float centre) {
		Result result;
		run(Emitter::Address(emitter.memory), &result);
		EXPECT_EQ(result.sum, (std::array {2 * centre, 4 * centre, 6 * centre, 6 * centre}));
		EXPECT_EQ(result.definition, Emitter::Address(emitter.definition));
	};
	EXPECT_TRUE(VirtualMemory::FlushInstructionCache(BASE + page, PAGE));
	emitter.centre = 7;
	(void)emitter.Read();
	expect(7);
	Hook::InstallBox(memory);
	EXPECT_TRUE(VirtualMemory::FlushInstructionCache(BASE + page, PAGE));
	(void)emitter.Read(false); // An open page has the real box, which is kept.
	expect(7);
	emitter.Step(5, 5);
	emitter.centre = 9;
	(void)emitter.Read();
	expect(7);
	EXPECT_TRUE(VirtualMemory::Free(BASE + page, PAGE));
}

TEST_F(ParticleCountsTest, CheckModeGivesTheRealCount) {
	auto& stats = ParticleCounts::g_stats;
	ParticleCounts::Start(ParticleCounts::Mode::Check);
	const auto too_low = stats.too_low.load(), wrong = stats.card_wrong.load();
	stats.compared = 0;
	stats.higher   = 0;
	Emitter emitter(2);
	for (uint32_t i = 0; i < 100; ++i) {
		(void)emitter.Read();
		EXPECT_EQ(emitter.given, emitter.alive);
		emitter.Step(4, i % 5);
	}
	EXPECT_EQ(stats.compared.load(), 99u);
	EXPECT_GT(stats.higher.load(), 0u);
	EXPECT_EQ(stats.too_low.load(), too_low);
	EXPECT_EQ(stats.card_wrong.load(), wrong);
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
