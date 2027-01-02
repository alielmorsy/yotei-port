#include "graphics/host_gpu/renderer/memoryMapGroups.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace Libs::Graphics::MemoryPages;

void Check(bool value, const char *message) {
  if (!value) {
    std::fprintf(stderr, "MemoryMapTests: failed: %s\n", message);
    std::abort();
  }
}

uint64_t Of(const PerGroup &groups, Group group) { return groups[static_cast<size_t>(group)]; }

void TestPagesOutsideRam() {
  const std::array<uint16_t, 3> pages{0, Texture | Mapped, Unused};
  const auto counts = Count(pages);
  Check(counts.all == 0 && counts.groups == PerGroup{}, "a page that is not in RAM was counted");
}

// Whatever flags a page has, it is in one group, and a part is never more than its whole.
void TestEveryCombination() {
  for (uint32_t flags = 0; flags < 1u << 10u; ++flags) {
    const std::array<uint16_t, 1> page{static_cast<uint16_t>(flags)};
    const auto counts = Count(page);
    uint64_t sum = 0;
    for (const auto group : counts.groups) sum += group;
    Check(sum == counts.all && counts.all == (IsInRam(page[0]) ? 1u : 0u), "the groups are not the whole");
    Check(counts.twice <= counts.all, "more pages twice than there are");
    Check(counts.same_quiet <= counts.same && counts.same <= Of(counts.groups, Group::Texture) &&
              counts.left_out_quiet <= counts.left_out && counts.left_out_quiet <= counts.same_quiet &&
              counts.left_out <= Of(counts.groups, Group::Texture) &&
              counts.shared <= Of(counts.groups, Group::Texture),
          "a part of the textures is more than the textures");
    Check(counts.other_quiet + counts.other_closed <= Of(counts.groups, Group::Other),
          "the parts of the other pages overlap");
  }
}

void TestGroups() {
  const std::vector<uint16_t> pages{
      InRam | Unused,
      InRam | InRamGuest | Mapped | Texture | Closed | Quiet,
      InRamGuest | Mapped | Texture | LeftOut | Closed | Quiet,
      InRamGuest | Mapped | Texture | LeftOut | Closed,
      InRamGuest | Mapped | Texture | Changed | Buffer,
      InRamGuest | Mapped | Buffer | Closed,
      InRam | Mapped,
      InRam | Mapped | Closed | Quiet,
      InRam | Mapped | Closed,
      Mapped | Texture,
  };
  const auto counts = Count(pages);
  Check(counts.all == 9 && counts.twice == 1, "pages in RAM were missed or counted twice");
  Check(counts.groups == PerGroup{1, 4, 1, 3}, "a page is in the wrong group");
  Check(counts.same == 3 && counts.same_quiet == 2 && counts.left_out == 2 &&
            counts.left_out_quiet == 1 && counts.shared == 1,
        "the textures were split wrongly");
  Check(counts.other_quiet == 1 && counts.other_closed == 1, "the other pages were split wrongly");
}

// Only pages that nothing but a clean texture uses may leave RAM, and only if no store changes them unnoticed or
// they hold a level without memory on the card, which nothing watches.
void TestTrims() {
  constexpr uint16_t left_out = InRam | Mapped | Texture | LeftOut;
  constexpr uint16_t quiet = InRamGuest | Mapped | Texture | Closed | Quiet;
  Check(CanTrim(left_out) && CanTrim(quiet), "a page of a clean texture has to stay");
  for (const uint16_t page : {left_out, quiet}) {
    for (const uint16_t other : {Changed, Buffer, Unused})
      Check(!CanTrim(page | other), "a page that something else uses or changed may go");
    Check(!CanTrim(page & ~Texture), "a page of no texture may go");
  }
  Check(!CanTrim(quiet & ~Closed), "a page without a watch may go");
  Check(!CanTrim(left_out & ~InRam) && !CanTrim(left_out & ~LeftOut),
        "a page out of RAM or a new one of a level on the card may go");
}

void TestEstimate() {
  Samples samples;
  for (int i = 0; i < 4; ++i) samples.Add(InRam | Texture, i == 0, i < 2);
  samples.Add(InRam, true, false);
  const PerGroup groups{10, 1000, 20, 300};
  Check(Estimate(groups, samples.taken, samples.from_file, Group::Texture) == 250 &&
            Estimate(groups, samples.taken, samples.unchanged, Group::Texture) == 500 &&
            Estimate(groups, samples.taken, samples.from_file, Group::Other) == 300,
        "the samples of a group do not stand for its pages");
  Check(Estimate(groups, samples.taken, samples.from_file, Group::Buffer) == 0,
        "a group without samples was estimated");
}

} // namespace

int main() {
  TestPagesOutsideRam();
  TestEveryCombination();
  TestGroups();
  TestTrims();
  TestEstimate();
  std::puts("MemoryMapTests: ok");
  return 0;
}
