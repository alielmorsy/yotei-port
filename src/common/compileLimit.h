#ifndef KYTY_COMMON_COMPILE_LIMIT_H_
#define KYTY_COMMON_COMPILE_LIMIT_H_

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace Common {

// Bytes this process can still commit, or UINT64_MAX where that is unknown.
uint64_t FreeCommitBytes();
// The same, but not more than the free RAM.
uint64_t FreeMemoryBytes();
// Bytes currently committed (private usage) by this process, or 0 where unknown.
uint64_t ProcessCommitBytes() noexcept;

// Which driver compiles may run side by side. The driver takes memory by the size of the shader:
// over 1 GB for the larger ones, and more than 10 GB for a few giants together. The caller holds
// its own lock around every call.
class CompileLimit final {
public:
	static constexpr uint64_t KeepFree   = 6ull << 30u;
	static constexpr uint64_t SmallWords = 32 * 1024;
	// In the background, larger ones run one by one.
	static constexpr uint64_t BackgroundWords = 64 * 1024;

	explicit CompileLimit(bool enabled) noexcept
	    : CompileLimit(enabled, FreeCommitBytes, ProcessCommitBytes) {}
	CompileLimit(bool enabled, uint64_t (*free_commit)()) noexcept
	    : CompileLimit(enabled, free_commit, nullptr) {}
	CompileLimit(bool enabled, uint64_t (*free_commit)(), uint64_t (*process_commit)()) noexcept
	    : m_enabled(enabled), m_free_commit(free_commit), m_process_commit(process_commit) {}

	// A rough estimate, from a few large shaders.
	[[nodiscard]] static constexpr uint64_t Bytes(uint64_t words) noexcept {
		return (uint64_t {256} << 20u) + words * 6 * 1024;
	}

	// words: SPIR-V words of all stages; a job of 0 words is not limited. Small shaders do not wait
	// for a large one, which can take minutes. One of each kind may always run.
	[[nodiscard]] bool TryStart(uint64_t words) noexcept {
		if (!m_enabled || words == 0) {
			return true;
		}
		if (m_small + m_large == 0) {
			m_idle_commit = m_process_commit ? m_process_commit() : 0;
		}
		auto& running = words <= SmallWords ? m_small : m_large;
		if (running != 0) {
			// As if the memory of a compile in the background were free, or that one would hold up these.
			const uint64_t current_commit = m_process_commit ? m_process_commit() : m_idle_commit;
			const uint64_t taken          = current_commit > m_idle_commit ? current_commit - m_idle_commit : 0;
			const uint64_t remaining      = m_reserved > taken ? m_reserved - taken : 0;
			const uint64_t needed         = KeepFree + remaining + Bytes(words);
			if (m_free_commit() < needed - std::min(needed, s_background.load(std::memory_order_relaxed))) {
				return false;
			}
		}
		running++;
		m_reserved += Bytes(words);
		return true;
	}
	void Finish(uint64_t words) noexcept {
		if (m_enabled && words != 0) {
			(words <= SmallWords ? m_small : m_large)--;
			m_reserved -= Bytes(words);
			if (m_small + m_large == 0) {
				m_idle_commit = 0;
			}
		}
	}

	// What work in the background leaves free for the game and for what the game waits for.
	static constexpr uint64_t KeepFreeInBackground = uint64_t {3} << 30u;
	// A compile there. Bytes() is too much for a single giant, which takes over 1 GB.
	[[nodiscard]] static constexpr uint64_t BackgroundBytes(uint64_t words) noexcept {
		return std::min(Bytes(words), uint64_t {2} << 30u);
	}
	// What those that run may take.
	[[nodiscard]] static uint64_t BytesInBackground() noexcept {
		return s_background.load(std::memory_order_relaxed);
	}
	// While such a compile runs.
	class InBackground final {
	public:
		explicit InBackground(uint64_t words) noexcept: m_bytes(BackgroundBytes(words)) {
			s_background.fetch_add(m_bytes, std::memory_order_relaxed);
		}
		~InBackground() { s_background.fetch_sub(m_bytes, std::memory_order_relaxed); }
		InBackground(const InBackground&)            = delete;
		InBackground& operator=(const InBackground&) = delete;

	private:
		const uint64_t m_bytes;
	};

private:
	inline static std::atomic<uint64_t> s_background {0};

	const bool m_enabled;
	uint64_t (*const m_free_commit)();
	uint64_t (*const m_process_commit)();
	uint32_t m_small       = 0;
	uint32_t m_large       = 0;
	uint64_t m_reserved    = 0; // What the running ones may still take.
	uint64_t m_idle_commit = 0;
};

} // namespace Common

#endif // KYTY_COMMON_COMPILE_LIMIT_H_
