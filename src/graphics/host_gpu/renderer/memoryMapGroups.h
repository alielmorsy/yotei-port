#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MEMORYMAPGROUPS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MEMORYMAPGROUPS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// How MemoryMap sorts the pages of the guest's memory. Apart from it, for the test.
namespace Libs::Graphics::MemoryPages {

constexpr uint64_t PageSize = 4096;

// What is known about a page. One can have any of them.
enum Flag : uint16_t {
	InRam      = 1u << 0u, // In the working set through the emulator's own address.
	InRamGuest = 1u << 1u, // In the working set through an address of the guest.
	Mapped     = 1u << 2u, // The guest has an address for it.
	Unused     = 1u << 3u, // Not allocated by the guest.
	Texture    = 1u << 4u, // An image of the texture cache has bytes in it.
	Changed    = 1u << 5u, // One of these images and guest memory may differ.
	LeftOut    = 1u << 6u, // Bytes of a level that its image has no memory for.
	Buffer     = 1u << 7u, // A buffer of the buffer cache has bytes in it.
	Closed     = 1u << 8u, // Every store traps, so that none goes unnoticed.
	Quiet      = 1u << 9u, // Closed for a while, without a store.
};

// Each page in RAM is in exactly one group: the first that fits.
enum class Group : uint8_t { Unused, Texture, Buffer, Other, Count };
constexpr size_t GroupCount = static_cast<size_t>(Group::Count);
using PerGroup              = std::array<uint64_t, GroupCount>;

[[nodiscard]] constexpr bool IsInRam(uint16_t page) noexcept {
	return (page & (InRam | InRamGuest)) != 0;
}

[[nodiscard]] constexpr Group GroupOf(uint16_t page) noexcept {
	return (page & Unused) != 0    ? Group::Unused
	       : (page & Texture) != 0 ? Group::Texture
	       : (page & Buffer) != 0  ? Group::Buffer
	                               : Group::Other;
}

// Whether nothing is likely to need the page in RAM soon: its images are on the card with the same bytes and
// no buffer has it. Bytes of levels that are left out may go at once. Stores do not trap there, as none
// concerns the image, and a trimmed page keeps its bytes. Others have to have a single address, where stores
// trap, and go after a while without one.
[[nodiscard]] constexpr bool CanTrim(uint16_t page) noexcept {
	return IsInRam(page) && (page & (Texture | Changed | Buffer | Unused)) == Texture &&
	       ((page & LeftOut) != 0 || (page & (Closed | Quiet)) == (Closed | Quiet));
}

// Pages in RAM.
struct Counts {
	uint64_t all   = 0;
	uint64_t twice = 0; // Of all: in the working set through both addresses.
	PerGroup groups {}; // Together they are all.
	// Of the textures.
	uint64_t same           = 0; // Not Changed.
	uint64_t same_quiet     = 0;
	uint64_t left_out       = 0;
	uint64_t left_out_quiet = 0; // And not Changed.
	uint64_t shared         = 0; // Also in a buffer.
	// Of the other pages.
	uint64_t other_quiet  = 0;
	uint64_t other_closed = 0; // Closed, but not Quiet.
};

[[nodiscard]] constexpr Counts Count(std::span<const uint16_t> pages) noexcept {
	Counts counts;
	for (const auto page: pages) {
		if (!IsInRam(page)) {
			continue;
		}
		const auto group = GroupOf(page);
		const bool quiet = (page & Quiet) != 0;
		counts.all++;
		counts.twice += (page & (InRam | InRamGuest)) == (InRam | InRamGuest) ? 1u : 0u;
		counts.groups[static_cast<size_t>(group)]++;
		if (group == Group::Texture) {
			const bool same = (page & Changed) == 0;
			const bool left = (page & LeftOut) != 0;
			counts.same += same ? 1u : 0u;
			counts.same_quiet += same && quiet ? 1u : 0u;
			counts.left_out += left ? 1u : 0u;
			counts.left_out_quiet += left && same && quiet ? 1u : 0u;
			counts.shared += (page & Buffer) != 0 ? 1u : 0u;
		} else if (group == Group::Other) {
			counts.other_quiet += quiet ? 1u : 0u;
			counts.other_closed += !quiet && (page & Closed) != 0 ? 1u : 0u;
		}
	}
	return counts;
}

// A few pages whose contents were looked at, to estimate what the others hold.
struct Samples {
	PerGroup taken {};
	PerGroup from_file {}; // Of these: still the bytes of the last file read.
	PerGroup unchanged {}; // Of these: the same bytes for a while.

	constexpr void Add(uint16_t page, bool is_from_file, bool is_unchanged) noexcept {
		const auto group = static_cast<size_t>(GroupOf(page));
		taken[group]++;
		from_file[group] += is_from_file ? 1u : 0u;
		unchanged[group] += is_unchanged ? 1u : 0u;
	}
};

// How many of a group's pages are likely to be as `hits` of its samples were.
[[nodiscard]] constexpr uint64_t Estimate(const PerGroup& groups, const PerGroup& taken,
                                          const PerGroup& hits, Group group) noexcept {
	const auto i = static_cast<size_t>(group);
	return taken[i] != 0 ? groups[i] * hits[i] / taken[i] : 0;
}

} // namespace Libs::Graphics::MemoryPages

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MEMORYMAPGROUPS_H_
