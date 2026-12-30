#include "graphics/host_gpu/renderer/perfLog.h"

#include "common/profiler.h"
#include "common/threads.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>

namespace Libs::Graphics::PerfLog {

namespace {

struct Writer {
	std::mutex                              mutex;
	std::condition_variable                 added, written;
	std::deque<std::function<std::string()>> texts;
	uint64_t                                count = 0, done = 0;

	Writer() {
		std::thread([this] { Work(); }).detach();
		// The emulator ends with quick_exit.
		std::atexit(Finish);
		std::at_quick_exit(Finish);
	}

	[[noreturn]] void Work() {
		KYTY_PROFILER_THREAD("Thread_PerfLog");
		Common::Thread::SetCurrentPriorityBelowNormal();
		std::unique_lock lock(mutex);
		for (;;) {
			added.wait(lock, [&] { return !texts.empty(); });
			const auto make = std::move(texts.front());
			texts.pop_front();
			lock.unlock();
			const auto text = make();
			std::fwrite(text.data(), 1, text.size(), stderr);
			lock.lock();
			done++;
			written.notify_all();
		}
	}
};

// Never destroyed, as its thread goes on until the process ends.
Writer& GetWriter() {
	static auto* const writer = new Writer;
	return *writer;
}

} // namespace

void WriteLater(std::function<std::string()> text) {
	auto& writer = GetWriter();
	{
		const std::lock_guard lock(writer.mutex);
		writer.texts.push_back(std::move(text));
		writer.count++;
	}
	writer.added.notify_one();
}

void Finish() {
	auto&            writer = GetWriter();
	std::unique_lock lock(writer.mutex);
	const auto       count = writer.count;
	// At the end of the process the system may have stopped the thread already.
	(void)writer.written.wait_for(lock, std::chrono::seconds(1), [&] { return writer.done >= count; });
}

std::FILE* BeginPage() {
	static std::FILE* const page = [] {
		auto* const file = std::tmpfile();
		if (file != nullptr) {
			(void)std::setvbuf(file, nullptr, _IOFBF, size_t {1} << 20u);
		}
		return file;
	}();
	if (page == nullptr) {
		return stderr;
	}
	std::rewind(page);
	return page;
}

void EndPage(std::FILE* page) {
	if (page == stderr) {
		return;
	}
	std::string text(static_cast<size_t>(std::max(std::ftell(page), 0l)), '\0');
	std::rewind(page);
	text.resize(std::fread(text.data(), 1, text.size(), page));
	WriteLater([text = std::move(text)] { return text; });
}

} // namespace Libs::Graphics::PerfLog
