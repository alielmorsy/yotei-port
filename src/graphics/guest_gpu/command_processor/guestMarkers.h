#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GUEST_MARKERS_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GUEST_MARKERS_H

#include "common/logging/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fmt/format.h>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// KYTY_GUEST_MARKERS=1 follows the markers the guest puts around its passes, and adds them to what
// KYTY_DRAW_LIST, KYTY_GPU_PROFILE and KYTY_GPU_LABELS show. Not constant for the tests.
inline bool g_guest_markers = [] {
	const char* value = std::getenv("KYTY_GUEST_MARKERS");
	return value != nullptr && value[0] != '\0' && value[0] != '0';
}();

// The open markers of one guest queue.
class GuestMarkers {
public:
	enum class Kind : uint32_t { Push, Pop, Set };

	static constexpr uint32_t MaxDepth = 16;
	static constexpr size_t   MaxName  = 64;

	// Counts a marker. Returns whether Note has to look at it: without the switch only at the first
	// ones, for the names in Print.
	static bool Count(Kind kind) {
		constexpr uint64_t FirstMarkers = 4096;
		return s_sent[static_cast<size_t>(kind)].fetch_add(1, std::memory_order_relaxed) < FirstMarkers ||
		       g_guest_markers;
	}

	// payload: what the packet holds after its header. The text may lack its end.
	void Note(Kind kind, std::span<const uint32_t> payload) {
		std::string name;
		if (kind != Kind::Pop) {
			name = Name(payload);
			Remember(name);
		}
		if (!g_guest_markers) {
			return;
		}
		m_set.clear();
		if (kind == Kind::Set) {
			m_set = std::move(name);
		} else if (kind == Kind::Push) {
			if (m_depth++ < MaxDepth) {
				m_open.push_back(std::move(name));
			}
		} else if (m_depth != 0 && --m_depth < MaxDepth) {
			m_open.pop_back();
		}
	}

	void Clear() {
		m_open.clear();
		m_set.clear();
		m_depth = 0;
	}

	// Such as "Frame/Shadows", and after a marker that was set alone " @Name".
	[[nodiscard]] std::string Path() const {
		std::string path;
		for (const auto& name: m_open) {
			path += path.empty() ? "" : "/";
			path += name;
		}
		return m_set.empty() ? path : path + " @" + m_set;
	}

	// The path of the list this thread is processing.
	[[nodiscard]] static std::string Current() {
		return t_current != nullptr ? t_current->Path() : std::string {};
	}
	static void SetCurrent(const GuestMarkers* markers) { t_current = markers; }

	// One line for the end of the program.
	static void Print() {
		const auto sent = [](Kind kind) {
			return s_sent[static_cast<size_t>(kind)].load(std::memory_order_relaxed);
		};
		std::string     names;
		std::lock_guard lock(s_names_mutex);
		for (const auto& name: s_names) {
			names += fmt::format("{}\"{}\"", names.empty() ? ", first names: " : ", ", name);
		}
		Log::WriteToConsoleAndLog(fmt::format("GPU: the game sent {} push, {} pop and {} set markers{}\n",
		                                      sent(Kind::Push), sent(Kind::Pop), sent(Kind::Set), names));
	}

private:
	static std::string Name(std::span<const uint32_t> payload) {
		const auto* text = reinterpret_cast<const char*>(payload.data());
		const auto  size = std::min(payload.size_bytes(), MaxName);
		std::string name;
		for (size_t i = 0; i < size && text[i] != '\0'; ++i) {
			name += text[i] >= ' ' && text[i] <= '~' ? text[i] : '?';
		}
		return name;
	}

	static void Remember(const std::string& name) {
		constexpr size_t FirstNames = 12;
		std::lock_guard  lock(s_names_mutex);
		if (s_names.size() < FirstNames && std::ranges::find(s_names, name) == s_names.end()) {
			s_names.push_back(name);
		}
	}

	std::vector<std::string> m_open; // The outer MaxDepth ones.
	std::string              m_set;  // Until the next marker.
	uint32_t                 m_depth = 0;

	inline static std::array<std::atomic<uint64_t>, 3>  s_sent {};
	inline static std::mutex                            s_names_mutex;
	inline static std::vector<std::string>              s_names;
	inline static thread_local const GuestMarkers*      t_current = nullptr;
};

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GUEST_MARKERS_H
