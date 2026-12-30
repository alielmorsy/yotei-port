#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUPROFILE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUPROFILE_H_

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// Where the card's time went, summed over frames, for GpuTimer. Times are in ticks of the card.
class GpuProfile {
public:
	enum class Queue : uint8_t { Graphics, Compute, Count };
	// Draws or dispatches of one shader, in a group.
	struct Use {
		uint64_t shader = 0;
		uint32_t count  = 0;
		uint64_t number = 0;
	};

	// What a draw with patches did, in the order of the bits of VkQueryPipelineStatisticFlagBits.
	struct Patches {
		uint64_t triangles = 0, drawn = 0, pixels = 0, patches = 0, vertices = 0;
	};

	struct Extent {
		uint32_t width = 0, height = 0;
		auto     operator<=>(const Extent&) const = default;
	};

	// A color target that was filled from memory for a draw, though the draw may write all of it.
	struct TargetLoad {
		uint64_t         vertex_shader = 0, address = 0;
		Extent           size;
		std::string_view fault; // TargetWrite::WhyNotAll. Empty if none; a literal.
		auto             operator<=>(const TargetLoad&) const = default;
	};
	// written: the pixels that passed, unless they could not be counted. One shape gives each texel one pixel
	// at most, so for all others the count proves nothing.
	void AddTargetLoad(uint64_t shader, const TargetLoad& load, std::optional<uint64_t> written) {
		auto& sum = m_target_loads[{shader, load}];
		sum.draws++;
		if (written) {
			const auto texels = uint64_t {load.size.width} * load.size.height;
			const auto left   = texels - std::min(*written, texels);
			sum.counted++;
			sum.left += left;
			sum.most = std::max(sum.most, left);
		}
	}

	// A group of dispatches that overlap, a pass, or a single one of them. Nobody can tell what each shader of
	// a mixed group took: they get equal parts, and the whole time counts as "with others".
	void AddGroup(Queue queue, bool compute, std::span<const Use> uses, uint64_t ticks) {
		auto& kind = m_lanes[static_cast<size_t>(queue)].kinds[compute ? 1 : 0];
		kind.ticks += ticks;
		kind.groups++;
		m_sorted.assign(uses.begin(), uses.end());
		std::ranges::sort(m_sorted, {}, &Use::shader);
		size_t distinct = 0;
		for (size_t i = 0; i < m_sorted.size(); ++i) {
			distinct += i == 0 || m_sorted[i].shader != m_sorted[i - 1].shader ? 1 : 0;
		}
		for (size_t i = 0; i < m_sorted.size();) {
			const auto shader = m_sorted[i].shader;
			auto&      total  = m_shaders[{shader, queue, compute}];
			for (; i < m_sorted.size() && m_sorted[i].shader == shader; ++i) {
				total.uses += m_sorted[i].count;
				kind.uses += m_sorted[i].count;
			}
			total.groups++;
			total.part += static_cast<double>(ticks) / static_cast<double>(distinct);
			(distinct == 1 ? total.alone : total.shared) += ticks;
		}
	}
	// area: of the viewport, as the game draws some shaders at half size at times. written: how many of the
	// pixels passed all tests and the shader's own discards, where that was counted.
	void AddPatches(uint64_t shader, Extent area, const Patches& counted, std::optional<uint64_t> written = {}) {
		auto& [last_area, changes] = m_areas.try_emplace(shader, area, 0u).first->second;
		changes += std::exchange(last_area, area) != area ? 1u : 0u;
		auto& [sum, draws, passed, passed_of] = m_patches[{shader, area}];
		if (written) {
			passed += *written;
			passed_of += counted.pixels;
		}
		sum.triangles += counted.triangles;
		sum.drawn += counted.drawn;
		sum.pixels += counted.pixels;
		sum.patches += counted.patches;
		sum.vertices += counted.vertices;
		draws++;
	}
	// Time outside of draws and dispatches: work is the GpuTimer::Work in it, or 0 for barriers only.
	void AddBetween(Queue queue, uint32_t work, uint64_t ticks) {
		if (ticks != 0) {
			m_lanes[static_cast<size_t>(queue)].between[work] += ticks;
		}
	}
	// Under the guest's marker.
	void AddMarker(const std::string& path, uint64_t ticks) {
		auto& marker = m_markers[path];
		marker.first += ticks;
		marker.second++;
	}
	// beside: of both, while the two queues worked side by side.
	void AddBusy(uint64_t graphics, uint64_t compute, uint64_t beside) {
		m_graphics += graphics;
		m_compute += compute;
		m_beside += beside;
	}
	void AddFrames(uint64_t frames, double seconds) {
		m_frames += frames;
		m_seconds += seconds;
	}

	[[nodiscard]] bool Empty() const { return m_shaders.empty(); }

	// All lines add up to the busy time of their queue. Those of shaders do so with the parts.
	[[nodiscard]] std::string Text(double ms_per_tick, size_t max_shaders = 60) const {
		const auto frames = static_cast<double>(std::max<uint64_t>(m_frames, 1));
		const auto ms     = [&](double ticks) { return ticks * ms_per_tick / frames; };
		const auto time   = [&](uint64_t ticks) { return ms(static_cast<double>(ticks)); };
		const auto each   = [&](uint64_t count) { return static_cast<double>(count) / frames; };
		constexpr std::array queues {"graphics", "compute"};
		static_assert(queues.size() == static_cast<size_t>(Queue::Count));

		std::string text;
		auto        out = std::back_inserter(text);
		std::format_to(out,
		               "  GPU_BUSY ms/frame over {} frames in {:.1f} s: graphics {:.2f} ({:.2f} of it alone), "
		               "compute {:.2f} ({:.2f} alone), side by side {:.2f}\n",
		               m_frames, m_seconds, time(m_graphics), time(m_graphics - std::min(m_beside, m_graphics)),
		               time(m_compute), time(m_compute - std::min(m_beside, m_compute)), time(m_beside));
		for (size_t queue = 0; queue < m_lanes.size(); ++queue) {
			const auto& [kinds, between] = m_lanes[queue];
			if (kinds[0].groups + kinds[1].groups == 0) {
				continue;
			}
			uint64_t                                   all = 0;
			std::vector<std::pair<uint64_t, uint32_t>> sorted;
			for (const auto& [work, ticks]: between) {
				all += ticks;
				sorted.emplace_back(ticks, work);
			}
			std::ranges::sort(sorted, std::greater {});
			std::format_to(out,
			               "  GPU_SPLIT {} queue, per frame: draws {:.2f} ms, {:.1f} in {:.1f} groups | dispatches "
			               "{:.2f} ms, {:.1f} in {:.1f} groups | between them {:.2f} ms\n",
			               queues[queue], time(kinds[0].ticks), each(kinds[0].uses), each(kinds[0].groups),
			               time(kinds[1].ticks), each(kinds[1].uses), each(kinds[1].groups), time(all));
			for (const auto& [ticks, work]: sorted) {
				std::format_to(out, "    between: {:7.2f} {}\n", time(ticks), WorkNames(work));
			}
		}

		std::vector<std::pair<Key, const Shader*>> top;
		for (const auto& [key, shader]: m_shaders) {
			top.emplace_back(key, &shader);
		}
		std::ranges::sort(top, [](const auto& a, const auto& b) {
			return a.second->part != b.second->part ? a.second->part > b.second->part : a.first < b.first;
		});
		double rest = 0;
		for (size_t i = max_shaders; i < top.size(); ++i) {
			rest += top[i].second->part;
		}
		std::format_to(out,
		               "  GPU_PROFILE of {} shaders, {:.2f} ms/frame in those not listed; shaders that overlapped "
		               "got equal parts:\n",
		               top.size(), ms(rest));
		top.resize(std::min(top.size(), max_shaders));
		for (const auto& [key, shader]: top) {
			std::format_to(out,
			               "    0x{:016x}: {:7.2f} ms/frame, groups of its own {:6.2f}, with others {:6.2f} | {} "
			               "queue, {:.1f} {} in {:.1f} groups\n",
			               key.shader, ms(shader->part), time(shader->alone), time(shader->shared),
			               queues[static_cast<size_t>(key.queue)], each(shader->uses),
			               key.compute ? "dispatches" : "draws", each(shader->groups));
		}
		if (!m_patches.empty()) {
			text += "  GPU_PATCHES per frame, by pixel shader and viewport. The counter around each of these draws can "
			        "keep it from overlapping the next, so their times may be a little longer:\n";
		}
		for (const auto& [drawn, counted]: m_patches) {
			const auto& [shader, area]                  = drawn;
			const auto& [sum, draws, passed, passed_of] = counted;
			std::format_to(out,
			               "    0x{:016x}, {}x{}: {:.1f} draws, {:.0f} patches, {:.0f} evaluated vertices, "
			               "{:.0f} triangles, {:.0f} of them after clipping, {:.0f} pixel shader runs",
			               shader, area.width, area.height, each(draws), each(sum.patches), each(sum.vertices),
			               each(sum.triangles), each(sum.drawn), each(sum.pixels));
			if (passed_of != 0) {
				std::format_to(out, ", {:.1f} % of them wrote",
				               static_cast<double>(passed) * 100.0 / static_cast<double>(passed_of));
			}
			text += '\n';
		}
		for (const auto& [shader, drawn]: m_areas) {
			if (drawn.second != 0) {
				std::format_to(out, "    0x{:016x}: from one draw to the next its size changed {:.2f} times per second\n",
				               shader, static_cast<double>(drawn.second) / std::max(m_seconds, 1e-3));
			}
		}
		if (!m_target_loads.empty()) {
			text += "  TARGET_LOADS: images filled from memory for a draw to them. The load is for nothing if the state "
			        "proves that the draw writes all, and no texel was left:\n";
		}
		for (const auto& [drawn, sum]: m_target_loads) {
			const auto& [shader, load] = drawn;
			std::format_to(out,
			               "    pixel shader 0x{:016x}, vertex shader 0x{:016x}, image 0x{:x} {}x{}: {:.2f} per frame, "
			               "{}; {} counted, texels left {} at most, {} in all\n",
			               shader, load.vertex_shader, load.address, load.size.width, load.size.height,
			               each(sum.draws), load.fault.empty() ? "proven" : load.fault, sum.counted, sum.most,
			               sum.left);
		}
		if (!m_markers.empty()) {
			constexpr size_t                                                        MaxMarkers = 60;
			std::vector<std::pair<std::pair<uint64_t, uint32_t>, std::string_view>> paths;
			for (const auto& [path, marker]: m_markers) {
				paths.emplace_back(marker, path);
			}
			std::ranges::sort(paths, std::greater {});
			std::format_to(out, "  GPU_MARKERS: {} paths, draws and dispatches without what lies between them:\n",
			               paths.size());
			paths.resize(std::min(paths.size(), MaxMarkers));
			for (const auto& [marker, path]: paths) {
				std::format_to(out, "    {:7.2f} ms/frame in {} spans: {}\n", time(marker.first), marker.second,
				               path);
			}
		}
		return text;
	}

private:
	struct Kind { // Draws or dispatches.
		uint64_t ticks = 0, uses = 0, groups = 0;
	};
	struct Lane {
		std::array<Kind, 2>          kinds {};
		std::map<uint32_t, uint64_t> between;
	};
	struct Shader {
		double   part  = 0;
		uint64_t alone = 0, shared = 0;
		uint64_t uses = 0, groups = 0;
	};
	struct Key {
		uint64_t shader  = 0;
		Queue    queue   = Queue::Graphics;
		bool     compute = false;
		auto     operator<=>(const Key&) const = default;
	};

	// By the bits of GpuTimer::Work.
	static std::string WorkNames(uint32_t work) {
		constexpr std::array names {"buffer copies", "image uploads", "image readbacks",
		                            "image copies",  "clears",        "ray tracing"};
		std::string          text = work == 0 ? "barriers only" : "";
		for (size_t bit = 0; bit < names.size(); ++bit) {
			if ((work >> bit & 1u) != 0) {
				text += text.empty() ? "" : " + ";
				text += names[bit];
			}
		}
		return text;
	}

	std::array<Lane, static_cast<size_t>(Queue::Count)>            m_lanes;
	std::map<Key, Shader>                                          m_shaders;
	struct PatchSums {
		Patches  sum;
		uint64_t draws = 0, passed = 0, passed_of = 0;
	};
	std::map<std::pair<uint64_t, Extent>, PatchSums>               m_patches;
	struct TargetLoadSums {
		uint64_t draws = 0, counted = 0, left = 0, most = 0;
	};
	std::map<std::pair<uint64_t, TargetLoad>, TargetLoadSums>      m_target_loads;
	std::map<uint64_t, std::pair<Extent, uint64_t>>                m_areas; // By shader: the last, and changes.
	std::unordered_map<std::string, std::pair<uint64_t, uint32_t>> m_markers; // Ticks, spans.
	std::vector<Use>                                               m_sorted;
	uint64_t                                                       m_graphics = 0, m_compute = 0, m_beside = 0;
	uint64_t                                                       m_frames  = 0;
	double                                                         m_seconds = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUPROFILE_H_
