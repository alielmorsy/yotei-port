#ifndef KYTY_COMMON_MAPPED_OUTPUT_H_
#define KYTY_COMMON_MAPPED_OUTPUT_H_

#include "common/common.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace Common {

// A new file to write through memory. Its pages belong to the file, so even a very large one takes
// no commit, unlike a buffer that is written out afterwards.
class MappedOutput final {
public:
	MappedOutput() = default;
	~MappedOutput() { Close(); }
	KYTY_CLASS_NO_COPY(MappedOutput);

	// Replaces the file by one of `size` bytes. False if that failed, as without room on the disk.
	[[nodiscard]] bool Create(const std::filesystem::path& path, uint64_t size);
	[[nodiscard]] std::span<uint8_t> Bytes() const noexcept {
		return {m_data, static_cast<size_t>(m_size)};
	}
	// Brings the first `size` bytes to the disk and closes the file at that size. False if that
	// failed: the file is not complete then. With `hurry` the bytes go in small pieces with pauses, until
	// that is true: many at once can stop a disk for seconds, and with it what the game reads.
	[[nodiscard]] bool Finish(uint64_t size, const std::atomic_bool* hurry = nullptr);

private:
	void Unmap() noexcept;
	void Close() noexcept;

	uint8_t* m_data = nullptr;
	uint64_t m_size = 0;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	void* m_file = nullptr;
#else
	int m_file = -1;
#endif
};

// Read-only memory-mapped view of an existing file, avoiding a full heap copy for multi-GB caches.
class MappedInput final {
public:
	MappedInput() = default;
	~MappedInput() { Close(); }
	KYTY_CLASS_NO_COPY(MappedInput);

	[[nodiscard]] bool Open(const std::filesystem::path& path);
	[[nodiscard]] std::span<const uint8_t> Bytes() const noexcept {
		return {m_data, static_cast<size_t>(m_size)};
	}
	void Close() noexcept;

private:
	const uint8_t* m_data = nullptr;
	uint64_t       m_size = 0;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	void* m_file = nullptr;
#else
	int m_file = -1;
#endif
};

} // namespace Common

#endif // KYTY_COMMON_MAPPED_OUTPUT_H_
