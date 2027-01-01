  // Image heap changes find the elements of an image and the slots of an element without a scan:
  // both lists must stay complete while descriptors, tables and images come, move and go.
  void CheckImageHeapChanges() {
    constexpr const char *name = "ImageHeapChanges";
    constexpr uintptr_t base = 0x0000000206800000ull;
    constexpr uint64_t allocation_size = 0x200000;
    constexpr uint64_t table = base + 0x100000;
    constexpr uint64_t second_table = base + 0x140000;
    constexpr uint64_t moved_table = base + 0x180000;
    constexpr uint64_t table_size = 0x10000;
    namespace IR = ShaderRecompiler::IR;
    using Format = Prospero::BufferFormat;
    using Words = std::array<uint32_t, 8>;
    EnsureRuntimeContext();
    int64_t direct_offset = -1;
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "direct mapping",
            Libs::LibKernel::Memory::KernelAllocateDirectMemory(
                0, Libs::LibKernel::Memory::KernelGetDirectMemorySize(),
                allocation_size, allocation_size, 0, &direct_offset) == 0 &&
                Libs::LibKernel::Memory::KernelMapDirectMemory(
                    &mapped, allocation_size, 0x3, 0x10, direct_offset,
                    allocation_size) == 0 &&
                mapped == reinterpret_cast<void *>(base),
            "image heap mapping failed");
    std::memset(mapped, 0, allocation_size);
    const auto texture = [](uint32_t index) { return base + 0x10000u + index * 0x1000u; };
    // A 4x4 linear 2D texture per index.
    const auto descriptor = [&](uint32_t index, uint32_t swizzle = DstSel(4, 5, 6, 7)) {
      Words words{};
      words[0] = static_cast<uint32_t>(texture(index) >> 8u);
      words[1] = static_cast<uint32_t>(texture(index) >> 40u) |
                 (static_cast<uint32_t>(Format::k8_8_8_8UNorm) << 20u);
      words[2] = 3u | (3u << 14u);
      words[3] = swizzle | (static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u);
      return words;
    };
    const auto put = [&](uint64_t address, uint64_t probe, const Words &words) {
      std::memcpy(reinterpret_cast<void *>(address + probe * 32u), words.data(), sizeof(words));
    };
    // Texture 0 at three probes of both tables, texture 1 in between, texture 2 once.
    for (const auto address : {table, second_table}) {
      for (const uint64_t probe : {0u, 3u, 9u}) put(address, probe, descriptor(0));
      put(address, 4, descriptor(1));
    }
    put(table, 6, descriptor(2));
    {
      RenderContext context(m_runtime_context);
      auto &scheduler = context.GetCommandScheduler();
      HW::Context registers{};
      HW::UserConfig user_config{};
      HW::Shader shaders{};
      scheduler.Begin(registers, user_config, shaders);
      context.MapMemory(base, allocation_size);
      auto &heap = context.GetImageHeap();
      auto &executor = context.GetRenderExecutor();
      auto &textures = context.GetTextureCache();
      auto &device = context.GetGraphics().device;
      const vk::DescriptorSetLayoutCreateInfo empty_info{};
      vk::DescriptorSetLayout empty = nullptr;
      vk::PipelineLayout layout = nullptr;
      Require(name, "set 0 layout",
              device.createDescriptorSetLayout(&empty_info, nullptr, &empty) ==
                  vk::Result::eSuccess,
              "could not create the set 0 layout");
      const std::array set_layouts{empty, context.GetGraphics().image_heap_layout};
      vk::PipelineLayoutCreateInfo layout_info{};
      layout_info.setLayoutCount = 2;
      layout_info.pSetLayouts = set_layouts.data();
      Require(name, "pipeline layout",
              device.createPipelineLayout(&layout_info, nullptr, &layout) == vk::Result::eSuccess,
              "could not create a pipeline layout with the heap set");

      IR::ImageResource sampled{};
      sampled.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
      sampled.unfiltered_access_only = false;
      auto unfiltered = sampled;
      unfiltered.unfiltered_access_only = true;
      IR::ImageHeapView view{};
      const auto acquire = [&](const IR::ImageResource &root, uint64_t address,
                               uint64_t size = table_size) {
        return heap.Acquire({address, size, 32u, 0u, size / 32u, &root}, view);
      };
      // Each selected element lists as many slots as select it, each once, and those do.
      const auto complete = [&] {
        for (uint32_t index = 1; index < ImageHeapTestAccess::ElementCount(heap); ++index) {
          const auto &element = ImageHeapTestAccess::Element(heap, index);
          uint32_t places = 0;
          auto place = element.first;
          auto previous = decltype(place){};
          while (place.view != nullptr && places <= element.refs) {
            const auto &link = place.view->links[place.probe];
            const auto slot = (place.view->first + place.probe * place.view->step) / 4u;
            if (&ImageHeapTestAccess::Element(heap, place.view->slots[slot]) != &element ||
                link.previous.view != previous.view || link.previous.probe != previous.probe) {
              return false;
            }
            previous = place;
            place = link.next;
            ++places;
          }
          if (places != element.refs) return false;
        }
        return true;
      };
      const auto draw = [&] {
        heap.Rebind(executor);
        heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
        scheduler.Finish();
        heap.BeginDraw();
        Require(name, "complete lists", complete(), "an element's list of slots is wrong");
      };
      const auto write = [&](uint64_t address, uint64_t probe, const Words &words) {
        address += probe * 32u;
        Libs::LibKernel::Memory::WriteBacking(address, words.data(), sizeof(words));
        Require(name, "table write", context.InvalidateMemory(address, sizeof(words)),
                "the table was not mapped");
      };
      // Whether all the slots select one element whose registered image is not `old`.
      const auto renewed = [&](std::initializer_list<uint32_t> slots, ImageId old) {
        const auto image = ImageHeapTestAccess::ImageOf(heap, *slots.begin());
        return image && textures.GetImage(image).registered && image != old &&
               std::ranges::all_of(slots, [&](uint32_t slot) { return slot == *slots.begin(); });
      };

      Require(name, "tables",
              acquire(sampled, table) && acquire(unfiltered, table) && acquire(sampled, second_table),
              "a table was declined");
      draw();
      const auto &views = ImageHeapTestAccess::Views(heap);
      const auto &filtered = views[0]->slots;
      const auto &idle = views[1]->slots;
      const auto &second = ImageHeapTestAccess::Slots(heap, 1u);
      Require(name, "shared element",
              ImageHeapTestAccess::Element(heap, filtered[0]).refs == 9u && filtered[0] == idle[72] &&
                  filtered[0] == second[24],
              "equal descriptors did not share an element");

      // A freed image: all slots of its element move, in all views and tables, and no others.
      auto image = ImageHeapTestAccess::ImageOf(heap, filtered[0]);
      auto other = filtered[32];
      auto before = filtered[0];
      textures.UnmapMemory(texture(0), 0x1000u);
      Require(name, "freed", acquire(sampled, table), "the view was declined");
      draw();
      Require(name, "freed image",
              filtered[0] != before &&
                  renewed({filtered[0], filtered[24], filtered[72], idle[0], idle[24], idle[72],
                           second[0], second[24], second[72]}, image) &&
                  filtered[32] == other && idle[32] == other && second[32] == other,
              "a slot kept the element of a freed image or an unchanged one moved");

      // Descriptors that take the place of others, first, middle and last of their list.
      write(table, 3, descriptor(1));
      write(table, 5, descriptor(0));
      write(table, 0, {});
      write(second_table, 9, descriptor(1));
      Require(name, "changed tables",
              acquire(sampled, table) && acquire(sampled, second_table), "a table was declined");
      draw();
      image = ImageHeapTestAccess::ImageOf(heap, filtered[32]);
      before = filtered[40];
      textures.UnmapMemory(texture(1), 0x1000u);
      Require(name, "freed after changes", acquire(unfiltered, table), "the view was declined");
      draw();
      Require(name, "changed slots",
              renewed({filtered[24], filtered[32], idle[24], idle[32], second[32], second[72]}, image) &&
                  filtered[0] == 0u && idle[0] == 0u && filtered[40] == before &&
                  idle[40] == before && second[0] == before,
              "a changed table's slots were not all found or an old one was");

      // A rewritten table with few changes far apart looks up only those: not what lies between.
      const auto moves = std::exchange(g_heap_moves, 0);
      const auto probed = ImageHeapTestAccess::Probed(heap);
      const auto kept = filtered[40];
      std::vector<uint8_t> rewritten(table_size);
      std::memcpy(rewritten.data(), reinterpret_cast<void *>(table), table_size);
      const auto rewrite = [&](const Words &words) {
        for (const uint64_t probe : {1u, 1000u, 2047u})
          std::memcpy(rewritten.data() + probe * 32u, words.data(), sizeof(words));
        Libs::LibKernel::Memory::WriteBacking(table, rewritten.data(), table_size);
        Require(name, "table rewrite",
                context.InvalidateMemory(table, table_size) && acquire(sampled, table) &&
                    acquire(unfiltered, table),
                "the table was not mapped or declined");
        draw();
      };
      rewrite(descriptor(3));
      Require(name, "rewritten table",
              ImageHeapTestAccess::ImageOf(heap, filtered[8]) && filtered[8000] == filtered[8] &&
                  filtered[16376] == filtered[8] && idle[8] == filtered[8] &&
                  idle[8000] == filtered[8] && idle[16376] == filtered[8] && filtered[40] == kept,
              "a slot far from the others was missed or an unchanged one moved");
      g_heap_moves = 2; // Also compares all slots.
      rewrite({});
      Require(name, "restored table",
              filtered[8] == 0u && filtered[8000] == 0u && filtered[16376] == 0u &&
                  idle[8] == 0u && idle[8000] == 0u && idle[16376] == 0u && filtered[40] == kept,
              "a removed descriptor kept its slot");
      Require(name, "few lookups",
              ImageHeapTestAccess::Probed(heap) - probed <= 2u * 2u * 3u * 5u &&
                  ImageHeapTestAccess::WrongSlots(heap) == 0u,
              "unchanged descriptors were looked up again, or a slot is wrong");
      g_heap_moves = moves;

      // One image behind two elements.
      write(table, 7, descriptor(1, DstSel(5, 4, 6, 7)));
      Require(name, "second binding", acquire(sampled, table), "the view was declined");
      draw();
      image = ImageHeapTestAccess::ImageOf(heap, filtered[56]);
      before = filtered[56];
      other = filtered[32];
      Require(name, "shared image",
              image && before != other && ImageHeapTestAccess::ImageOf(heap, other) == image,
              "two bindings of one image did not share it");
      textures.UnmapMemory(texture(1), 0x1000u);
      Require(name, "freed shared image", acquire(sampled, table), "the view was declined");
      draw();
      Require(name, "both bindings",
              filtered[56] != before && filtered[32] != other &&
                  renewed({filtered[56]}, {}) && renewed({filtered[32], second[32]}, {}) &&
                  ImageHeapTestAccess::ImageOf(heap, filtered[56]) ==
                      ImageHeapTestAccess::ImageOf(heap, filtered[32]),
              "only one element of a freed image was renewed");

      // Texture 2's element leaves, another descriptor takes its index, and texture 2 comes back
      // with the same image. Freeing that must leave the element at the old index alone.
      const auto reused = filtered[48];
      image = ImageHeapTestAccess::ImageOf(heap, reused);
      write(table, 6, {});
      Require(name, "released element",
              acquire(sampled, table) && acquire(unfiltered, table), "the view was declined");
      draw();
      for (uint32_t probe = 20; probe < 40u && filtered[(probe - 1u) * 8u] != reused; ++probe) {
        write(table, probe, descriptor(probe));
        Require(name, "new element", acquire(sampled, table), "the view was declined");
        draw();
      }
      const auto taken = static_cast<size_t>(std::ranges::find(filtered, reused) - filtered.begin());
      Require(name, "reused index", taken < filtered.size(), "a released element was not used again");
      write(table, 6, descriptor(2));
      Require(name, "returned descriptor", acquire(sampled, table), "the view was declined");
      draw();
      before = filtered[48];
      Require(name, "kept image",
              before != reused && ImageHeapTestAccess::ImageOf(heap, before) == image,
              "a returned descriptor did not find its image");
      textures.UnmapMemory(texture(2), 0x1000u);
      Require(name, "freed again", acquire(sampled, table), "the view was declined");
      draw();
      Require(name, "old index", filtered[48] != before && filtered[taken] == reused,
              "a freed image renewed the element that took over an index of its former one");

      // The table grows and shrinks: slots past the end leave their lists.
      write(table, table_size / 32u + 2u, descriptor(0));
      Require(name, "grown table", acquire(sampled, table, table_size * 2u), "the table was declined");
      draw();
      before = filtered[40];
      Require(name, "grown slot", filtered[table_size / 4u + 16u] == before,
              "a grown table missed its new descriptor");
      textures.UnmapMemory(texture(0), 0x1000u);
      Require(name, "freed in grown table", acquire(sampled, table, table_size * 2u),
              "the table was declined");
      draw();
      Require(name, "grown table's slots",
              filtered[40] != before &&
                  renewed({filtered[40], filtered[table_size / 4u + 16u], idle[40], second[0]}, {}),
              "a slot of a grown table was not found");
      Require(name, "shrunk table", acquire(sampled, table), "the table was declined");
      draw();
      before = filtered[40];
      textures.UnmapMemory(texture(0), 0x1000u);
      Require(name, "freed in shrunk table", acquire(sampled, table), "the table was declined");
      draw();
      Require(name, "shrunk table's slots",
              filtered[40] != before && renewed({filtered[40], idle[40], second[0], second[24]}, {}),
              "a shrunk table lost a slot");

      // A copy that idled a frame moves to a new base with its slots.
      heap.RunGarbageCollector();
      heap.BeginDraw();
      Require(name, "only the first table", acquire(sampled, table), "the table was declined");
      draw();
      heap.RunGarbageCollector();
      heap.BeginDraw();
      std::memcpy(reinterpret_cast<void *>(moved_table), reinterpret_cast<void *>(second_table),
                  table_size);
      Require(name, "moved table",
              acquire(sampled, moved_table) && ImageHeapTestAccess::MemoryCount(heap) == 2u,
              "a republished table did not take over its idle copy");
      draw();
      before = filtered[40];
      textures.UnmapMemory(texture(0), 0x1000u);
      Require(name, "freed after a move", acquire(sampled, table), "the table was declined");
      draw();
      Require(name, "moved table's slots",
              filtered[40] != before && renewed({filtered[40], idle[40], second[0], second[24]}, {}),
              "a moved table's slot was not found");

      // An unmapped texture's slots turn to null in all tables. Once it is mapped again, with the same words in the
      // tables, they select it anew, with the bytes that are there then.
      other = filtered[32];
      const auto revives = std::exchange(g_heap_revive, false); // First without the repair.
      context.UnmapMemory(texture(0), 0x1000u);
      context.MapMemory(texture(0), 0x1000u);
      Require(name, "buried slots",
              complete() && filtered[40] == 0u && filtered[72] == 0u && idle[40] == 0u &&
                  second[0] == 0u && second[24] == 0u && filtered[32] == other && second[32] == other,
              "an unmapped texture kept a slot or took another one's");
      heap.BeginDraw();
      Require(name, "after the burial",
              acquire(sampled, table) && acquire(sampled, moved_table), "a table was declined");
      draw();
      Require(name, "dead slots", filtered[40] == 0u && second[0] == 0u,
              "an unmapped texture's descriptor was resolved again with KYTY_HEAP_REVIVE=0");
      g_heap_revive = true;
      const uint32_t new_texel = 0x12345678u;
      Libs::LibKernel::Memory::WriteBacking(texture(0), &new_texel, sizeof(new_texel));
      (void)context.InvalidateMemory(texture(0), sizeof(new_texel));
      Require(name, "after the map",
              acquire(sampled, table) && acquire(unfiltered, table) && acquire(sampled, moved_table),
              "a table was declined");
      draw();
      Require(name, "slots of a texture mapped again",
              renewed({filtered[40], filtered[72], idle[40], second[0], second[24]}, {}) && filtered[32] == other &&
                  ReadCachedTexel(name, context, ImageHeapTestAccess::ImageOf(heap, filtered[40])).front() == new_texel,
              "a texture that is mapped again stayed null, or has its old bytes");

      // A table that leaves takes its slots out of lists the other table's slots stay in.
      heap.UnmapMemory(moved_table, table_size);
      Require(name, "dropped table",
              ImageHeapTestAccess::MemoryCount(heap) == 1u && complete() && filtered[32] == other,
              "a dropped table left slots in an element's list");
      textures.UnmapMemory(texture(1), 0x1000u);
      Require(name, "freed after a drop", acquire(sampled, table), "the table was declined");
      draw();
      Require(name, "remaining slots",
              filtered[32] != other && renewed({filtered[24], filtered[32], idle[24], idle[32]}, {}),
              "a remaining table's slot was not found");

      // What the next draw would have to do for the heap.
      using Loud = DrawCount::Loud;
      const auto loud = [&] {
        Require(name, "asked table", acquire(sampled, table), "the table was declined");
        const auto cause = heap.WhyLoud();
        draw();
        return cause;
      };
      (void)loud();
      Require(name, "quiet", loud() == Loud::No, "a draw that changes nothing has something to do for the heap");
      ImageHeapTestAccess::WithMetadata(heap).push_back(0u); // The null element, which no list but this one has.
      const auto with_metadata = heap.WhyLoud();
      ImageHeapTestAccess::WithMetadata(heap).clear();
      Require(name, "color metadata", with_metadata == Loud::Metadata, "an element with color metadata did not count");
      write(table, 50, descriptor(3));
      Require(name, "loud for a table", loud() == Loud::Slots, "a changed table did not count");
      (void)loud();
      textures.UnmapMemory(texture(3), 0x1000u);
      Require(name, "loud for an image", loud() == Loud::Changes, "a freed image did not count");
      (void)loud();

      // The same asked for a draw that would not acquire its table.
      const auto ask = [&](uint64_t address, uint64_t size = table_size) {
        heap.BeginDraw();
        ImageHeap::Quiet quiet(heap);
        const auto work = heap.Work();
        IR::ImageHeapView asked{};
        const bool found = quiet.Acquire({address, size, 32u, 0u, size / 32u, &sampled}, asked);
        Require(name, "asking", heap.Work() == work && found == (asked.slots != 0u) &&
                    (found || quiet.loud != Loud::No), "asking did something, or a missing view had no cause");
        return quiet.loud;
      };
      // What the usual way finds to do right behind it.
      const auto works = [&](uint64_t address, uint64_t size = table_size) {
        heap.BeginDraw();
        const auto work = heap.Work();
        Require(name, "acquired table", acquire(sampled, address, size), "the table was declined");
        draw();
        return heap.Work() != work;
      };
      (void)works(table);
      Require(name, "quiet table", ask(table) == Loud::No && !works(table), "an unchanged table is not quiet");
      Require(name, "same view", ask(table) == Loud::No && heap.Acquire({table, table_size, 32u, 0u, table_size / 32u, &sampled}, view),
              "the view was declined");
      write(table, 51, descriptor(3));
      Require(name, "stored table", ask(table) == Loud::Slots && works(table) && ask(table) == Loud::No,
              "a store to a table did not count, or counted twice");
      Require(name, "grown table asked for", ask(table, table_size * 2u) == Loud::Slots && works(table, table_size * 2u) &&
                  ask(table, table_size * 2u) == Loud::No && ask(table) == Loud::Slots && works(table),
              "a table of another size was taken for the same");
      Require(name, "unknown table", ask(table + 0x40u) == Loud::Slots, "a table that is not there is quiet");
      // Frames in which a table is only asked for. One that the card wrote is in ParallelDraws: this context has no guest
      // GPU to read such words back.
      (void)works(table);
      for (uint32_t frame = 0; frame < 40u; ++frame) {
        const auto cause = ask(table);
        Require(name, "asked table stays", cause == Loud::No,
                "frame " + std::to_string(frame) + ", cause " + std::to_string(static_cast<uint32_t>(cause)));
        heap.RunGarbageCollector();
      }

      // Unmapped for good: the slot is uploaded, and from then on the table is quiet, also if the map changes elsewhere.
      const auto quiet = [&] { return ask(table) == Loud::No && heap.WhyLoud() == Loud::No; };
      context.UnmapMemory(texture(1), 0x1000u);
      (void)works(table);
      Require(name, "unmapped for good", filtered[32] == 0u && quiet() && !works(table),
              "a texture that is not mapped again keeps the heap busy");
      context.MapMemory(texture(5), 0x1000u);
      Require(name, "mapped elsewhere", quiet() && !works(table) && filtered[32] == 0u,
              "a change of the map elsewhere gave the heap something to do");
      // Mapped again between the tables and the recording of a draw: that one still has null, the next one not.
      heap.BeginDraw();
      Require(name, "draw under way", acquire(sampled, table), "the table was declined");
      context.MapMemory(texture(1), 0x1000u);
      Require(name, "second program of the draw", acquire(unfiltered, table), "the table was declined");
      draw();
      Require(name, "draw under way", filtered[32] == 0u && idle[32] == 0u, "a draw saw two states of one table");
      Require(name, "mapped during a draw", ask(table) == Loud::Slots && works(table) && renewed({filtered[24], filtered[32]}, {}),
              "a texture mapped again during a draw was not looked up again behind it");
      (void)works(table); // Takes the change that the upload of the texture was.
      (void)works(table);
      Require(name, "quiet again", quiet(), "a repaired table is not quiet");
      // A word that is there before the texture's memory.
      context.UnmapMemory(texture(200), 0x1000u);
      write(table, 60, descriptor(200));
      (void)works(table);
      Require(name, "word before its memory", !ImageHeapTestAccess::ImageOf(heap, filtered[480]) && quiet(),
              "a texture that is not mapped got an image, or keeps the heap busy");
      context.MapMemory(texture(200), 0x1000u);
      Require(name, "memory behind its word", heap.WhyLoud() == Loud::Elements && works(table) &&
                  ImageHeapTestAccess::ImageOf(heap, filtered[480]),
              "a texture stayed null that was mapped after its descriptor was written");
      // Only the finest level is unmapped; the smaller ones share the first block. The slot is as an ordinary binding.
      constexpr uint64_t chain = base + 0x1c0000, block = 0x10000;
      std::memset(reinterpret_cast<void *>(chain), 0x5a, 2u * block);
      Words levels{};
      levels[0] = static_cast<uint32_t>(chain >> 8u);
      levels[1] = static_cast<uint32_t>(Format::k8_8_8_8UNorm) << 20u | (127u & 3u) << 30u;
      levels[2] = 127u >> 2u | 127u << 14u;
      levels[3] = DstSel(4, 5, 6, 7) | 7u << 16u | static_cast<uint32_t>(Prospero::TileMode::kStandard64KB) << 20u |
                  static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u;
      levels[5] = 7u << 4u;
      write(table, 61, levels);
      (void)works(table);
      const auto whole = ImageHeapTestAccess::ImageOf(heap, filtered[488]);
      Require(name, "texture of eight levels", whole && textures.GetImage(whole).info.data.size > block,
              "it has no image, or only one block");
      g_heap_revive = false;
      context.UnmapMemory(chain + block, block);
      (void)works(table);
      Require(name, "fine level without the repair", filtered[488] == 0u, "KYTY_HEAP_REVIVE=0 did not keep the slot null");
      g_heap_revive = true;
      (void)works(table);
      const auto part = ImageHeapTestAccess::ImageOf(heap, filtered[488]);
      auto ordinary = sampled;
      ordinary.resource_class = IR::ImageResourceClass::Sampled;
      ordinary.numeric_class = Prospero::TextureNumericClass::Float;
      ordinary.read = true;
      Require(name, "fine level unmapped",
              part && executor.ResolveTexture(ordinary, {.dwords = levels, .dword_count = 8u}).image_id == part &&
                  ReadCachedTexel(name, context, part, {}, {1, 1, 1}, 0, 7).front() == 0x5a5a5a5au,
              "a texture without its finest level is not what an ordinary binding of it is");
      // The groups of the log: an entry that only lacks a level that it does not allow, and one that lacks an allowed one.
      g_heap_revive = false;
      context.UnmapMemory(chain + block, block);
      auto coarse = levels;
      coarse[1] |= 1u << 16u; // MinLod 1.0.
      write(table, 61, coarse);
      write(table, 63, levels);
      (void)works(table);
      const auto missing = ImageHeapTestAccess::Missing(heap);
      Require(name, "textures without a level",
              missing[0].count == missing[1].count + missing[2].count + missing[3].count && missing[2].count == 1u &&
                  missing[2].needed <= block && missing[2].bytes > block && missing[3].count == 1u &&
                  missing[3].needed == missing[3].bytes,
              "groups of " + std::to_string(missing[1].count) + ", " + std::to_string(missing[2].count) + ", " +
                  std::to_string(missing[3].count));
      const auto marks = std::exchange(g_heap_marks, true);
      context.MapMemory(texture(5), 0x1000u); // Any change of the map.
      (void)works(table);
      Require(name, "magenta", ImageHeapTestAccess::Marked(heap) == 1u, "the texture without a level it needs not is not shown");
      g_heap_marks = marks;
      write(table, 61, levels);
      write(table, 63, {});
      g_heap_revive = true;
      context.MapMemory(texture(5), 0x1000u); // Only a change of the map has it look again.
      (void)works(table);
      (void)works(table);
      const auto back = ImageHeapTestAccess::ImageOf(heap, filtered[488]);
      context.MapMemory(chain + block, block);
      (void)works(table);
      Require(name, "fine level mapped again",
              back && ImageHeapTestAccess::ImageOf(heap, filtered[488]) == back && !textures.GetImage(back).IsCpuDirty(),
              "the level that is mapped again was not loaded");
      // An image that is a target, and one in the same memory: only tables that name one of them are not quiet, and it
      // waits for a draw of theirs to go back to the layout to be read.
      {
        const auto stamps = std::exchange(ImageStamps::s_on, true); // As with gpuBackend.parallelDraws.
        constexpr uint64_t names = base + 0x1a0000, apart = base + 0x1a4000, few = 0x400;
        auto tall = descriptor(232); // Its rows reach into the page of texture 233.
        tall[2] = 3u | 31u << 14u;
        write(table, 62, tall);
        write(names, 0, descriptor(233));
        write(apart, 0, descriptor(236));
        const auto all = [&] {
          heap.BeginDraw();
          Require(name, "three tables", acquire(sampled, table) && acquire(sampled, names, few) &&
                                            acquire(sampled, apart, few), "a table was declined");
          draw();
        };
        for (uint32_t i = 0; i < 3u; ++i) all();
        const auto drawn_to = executor.ResolveTexture(ordinary, {.dwords = descriptor(233), .dword_count = 8u}).image_id;
        const auto sharing = ImageHeapTestAccess::ImageOf(heap, filtered[496]);
        Require(name, "images in one memory", drawn_to && sharing && drawn_to != sharing &&
                    textures.GetImage(sharing).info.data.End() > textures.GetImage(drawn_to).info.data.address,
                "the two images are one, or do not overlap");
        Require(name, "before the pass", ask(names, few) == Loud::No && ask(table) == Loud::No, "a table is not quiet");
        auto &away = textures.GetImage(drawn_to);
        away.binding.is_target = true;
        away.Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderWrite, {}, scheduler.Current().Handle());
        all();
        Require(name, "tables of a target", ask(names, few) == Loud::Away && ask(table) == Loud::Away,
                "a table with the target, or with an image in its memory, is quiet");
        Require(name, "table without the target", ask(apart, few) == Loud::No && heap.WhyLoud() == Loud::No,
                "a target holds back the draws of a table without it");
        away.binding.is_target = false;
        (void)works(apart, few);
        Require(name, "waiting image", away.backing.state.layout == vk::ImageLayout::eGeneral &&
                    ask(names, few) == Loud::Away && ask(apart, few) == Loud::No,
                "a draw that cannot read the image took it back, or its table is quiet before that");
        (void)works(table);
        Require(name, "image taken back", away.backing.state.layout == away.ReadLayout() &&
                    ask(names, few) == Loud::No && ask(table) == Loud::No,
                "a draw that could read the image left it in another layout");
        heap.UnmapMemory(names, few);
        heap.UnmapMemory(apart, few);
        ImageStamps::s_on = stamps;
      }
      // The other view catches up with all of that.
      heap.BeginDraw();
      Require(name, "both views", acquire(sampled, table) && acquire(unfiltered, table), "the table was declined");
      draw();

#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
      // An image that moves to other memory keeps its id, and all its slots select elements with new views.
      image = ImageHeapTestAccess::ImageOf(heap, filtered[32]);
      before = filtered[32];
      const auto refs = TextureCacheTestAccess::HeapRefs(textures, image).load();
      Require(name, "move", BlockMoverTestAccess::MoveImage(context.GetBlockMover(), image), "it could not move");
      heap.BeginDraw();
      Require(name, "after the move", acquire(sampled, table), "the table was declined");
      draw();
      Require(name, "moved image",
              filtered[32] != before && filtered[24] == filtered[32] && idle[32] == filtered[32] &&
                  ImageHeapTestAccess::ImageOf(heap, filtered[32]) == image &&
                  TextureCacheTestAccess::HeapRefs(textures, image).load() == refs,
              "a slot kept the old view of a moved image, or the image is not counted as before");
#endif

      // A full heap waits for the GPU and uses the elements again that the same table just released.
      constexpr uint32_t many = 90;
      bool filled = false;
      for (const uint32_t first : {50u, 140u, 50u}) {
        for (uint32_t i = 0; i < many; ++i) write(second_table, 100u + i, descriptor(first + i));
        Require(name, "full heap", acquire(sampled, second_table), "a table was declined");
        draw();
        if (!filled) ImageHeapTestAccess::Fill(heap);
        filled = true;
        const auto &slots = ImageHeapTestAccess::Slots(heap, 1u);
        for (uint32_t i = 0; i < many; ++i) {
          const auto slot = slots[(100u + i) * 8u];
          Require(name, "elements used again",
                  ImageHeapTestAccess::ImageOf(heap, slot) &&
                      ImageHeapTestAccess::Element(heap, slot).key.value.dwords == descriptor(first + i) &&
                      ImageHeapTestAccess::ElementCount(heap) <= ImageHeapTestAccess::Capacity(heap),
                  "a full heap grew, or a slot selects another descriptor's image");
        }
      }

      g_heap_revive = revives;
      context.UnmapMemory(base, allocation_size);
      scheduler.Finish();
      device.destroyPipelineLayout(layout, nullptr);
      device.destroyDescriptorSetLayout(empty, nullptr);
    }
    Require(name, "release",
            Libs::LibKernel::Memory::KernelMunmap(base, allocation_size) == 0 &&
                Libs::LibKernel::Memory::KernelReleaseDirectMemory(direct_offset,
                                                                   allocation_size) == 0,
            "image heap release failed");
    std::printf("[host]    %-32s ok\n", name);
  }
