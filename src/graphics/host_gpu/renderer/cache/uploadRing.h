#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPLOADRING_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPLOADRING_H_

#include <cstdint>
#include <deque>
#include <optional>

namespace Libs::Graphics {

// Which parts of a ring are in use, by the tick that uses them last.
class UploadRing {
public:
	explicit UploadRing(uint64_t size): m_size(size) {}

	// The offset of a free part for commands of the tick, or none. is_free tells whether a tick is done. A part
	// does not go over the end.
	template <typename IsFree>
	[[nodiscard]] std::optional<uint64_t> Take(uint64_t size, uint64_t tick, IsFree&& is_free) {
		constexpr uint64_t Alignment = 256;
		size                         = (size + Alignment - 1) / Alignment * Alignment;
		auto begin                   = m_head; // Positions only grow.
		if (begin % m_size + size > m_size) {
			begin = (begin / m_size + 1) * m_size;
		}
		while (!m_used.empty() && is_free(m_used.front().tick)) {
			m_used.pop_front();
		}
		if (size > m_size || (!m_used.empty() && begin + size - m_used.front().begin > m_size)) {
			return std::nullopt;
		}
		m_used.push_back({begin, tick});
		m_head = begin + size;
		return begin % m_size;
	}

private:
	struct Part {
		uint64_t begin;
		uint64_t tick;
	};
	uint64_t         m_size;
	uint64_t         m_head = 0;
	std::deque<Part> m_used;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPLOADRING_H_
