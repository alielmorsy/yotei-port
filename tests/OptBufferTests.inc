  // Repeated reads of a cached range skip its lookup, and must stop when the guest writes a page of
  // it, its buffer is replaced or an image appears at its address. Each case reads twice first, so
  // that the lookup is noted.
  void CheckBufferLookups() {
    constexpr const char *name = "BufferLookups";
    constexpr uintptr_t base = 0x0000000205800000ull;
    constexpr uint64_t size = 0x600000;
    EnsureRuntimeContext();
    int64_t physical = -1;
    Require(name, "allocate", LibKernel::Memory::KernelAllocateDirectMemory(
        0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &physical) == 0,
        "buffer lookup allocation failed");
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "map", LibKernel::Memory::KernelMapDirectMemory(
        &mapped, size, 0x33, 0x10, physical, 0x10000) == 0 && mapped == reinterpret_cast<void *>(base),
        "buffer lookup mapping failed");
    // Its pages share their slots with those of the range before.
    constexpr uint64_t colliding = base + 0x200000, twin = colliding + BufferCacheTestAccess::LookupSpan;
    constexpr uint64_t twin_size = 0x10000;
    int64_t twin_physical = -1;
    void *twin_mapped = reinterpret_cast<void *>(twin);
    Require(name, "map the twin",
            LibKernel::Memory::KernelAllocateDirectMemory(0, LibKernel::Memory::KernelGetDirectMemorySize(), twin_size,
                                                          0x10000, 0, &twin_physical) == 0 &&
                LibKernel::Memory::KernelMapDirectMemory(&twin_mapped, twin_size, 0x33, 0x10, twin_physical, 0x10000) == 0 &&
                twin_mapped == reinterpret_cast<void *>(twin),
            "mapping the range that shares the slots failed");
    RenderContext context(m_runtime_context);
    context.InitializeGpu(nullptr);
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
      context.MapMemory(twin, twin_size);
      auto &cache = context.GetBufferCache();
      auto &textures = context.GetTextureCache();
      auto &scheduler = context.GetCommandScheduler();
      constexpr auto never = std::numeric_limits<uint64_t>::max();
      BufferCacheTestAccess::SetGarbageCollectionThresholds(cache, never, never);

      const auto read = [&](uint64_t address, uint64_t bytes, bool texel = false) {
        return cache.ObtainBuffer(address, bytes, false, texel);
      };
      const auto read_twice = [&](uint64_t address, uint64_t bytes, bool texel = false) {
        const auto first = read(address, bytes, texel);
        Require(name, "repeated read", read(address, bytes, texel) == first,
                "the same read gave another buffer or offset");
        return first;
      };
      const auto write = [&](uint64_t address, u32 value) {
        Require(name, "guest write", context.InvalidateMemory(address, sizeof(value)),
                "the written page is not mapped");
        std::memcpy(reinterpret_cast<void *>(address), &value, sizeof(value));
      };
      const auto word = [&](const Libs::Graphics::Buffer &buffer, uint64_t offset) {
        auto readback = CreateHostBuffer(name, sizeof(u32), vk::BufferUsageFlagBits::eTransferDst, {0});
        scheduler.EndRendering();
        const auto command = scheduler.Current().Handle();
        const vk::MemoryBarrier before{.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                                       .dstAccessMask = vk::AccessFlagBits::eTransferRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0,
                                nullptr);
        const vk::BufferCopy copy{offset, 0, sizeof(u32)};
        command.copyBuffer(buffer.Handle(), readback.buffer, 1, &copy);
        const vk::MemoryBarrier after{.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                                      .dstAccessMask = vk::AccessFlagBits::eHostRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
                                {}, 1, &after, 0, nullptr, 0, nullptr);
        scheduler.Finish();
        const auto value = ReadBuffer(name, readback, 1)[0];
        DestroyBuffer(&readback);
        return value;
      };

      // Ten tracker pages on both sides of a tracker region's end.
      constexpr uint64_t wide = base + 0x400000 - 0x5000;
      constexpr uint64_t wide_size = 0xa000;
      u32 value = 0x1000;
      for (const uint64_t offset : {0x0ull, 0x2ffcull, 0x4ffcull, 0x5000ull, 0x9ffcull}) {
        const auto [buffer, start] = read_twice(wide, wide_size);
        write(wide + offset, ++value);
        const auto after = read(wide, wide_size);
        Require(name, "guest write noticed",
                after.first == buffer && after.second == start &&
                    !cache.IsRegionCpuModified(wide, wide_size) &&
                    word(*after.first, after.second + offset) == value,
                "a read missed a guest write at offset " + std::to_string(offset));
      }
      (void)read_twice(wide, 0x100);
      write(wide, ++value);
      Require(name, "small range written",
              read(wide, 0x100).first == &cache.GetUtilityBuffer(MemoryUsage::Stream),
              "a small CPU-written range did not come from the stream ring");

      // A larger request joins the buffer into a new one.
      constexpr uint64_t joined = base + 0x10000;
      const auto *before = read_twice(joined, 0x8000).first;
      const auto large = cache.FindBuffer(joined, 0x10000);
      Require(name, "joined buffer",
              &cache.GetBuffer(large) != before && cache.FindBuffer(joined, 0x100) == large &&
                  read(joined, 0x8000).first == &cache.GetBuffer(large),
              "a read used a buffer that was joined into another");

      // Two ranges in turn whose pages share a slot. A draw thread finds the one the slot lost as well, but
      // neither once its buffer was joined into another.
      {
        const auto *first = read_twice(colliding, 0x8000).first;
        const auto *second = read_twice(twin, 0x8000).first;
        const auto first_id = cache.FindBuffer(colliding, 0x100), second_id = cache.FindBuffer(twin, 0x100);
        const auto peeks = [&](BufferId one, BufferId other) {
          return cache.PeekBuffer(colliding, 0x100) == one && cache.PeekBuffer(colliding + 0x4000, 0x4000) == one &&
                 cache.PeekBuffer(twin, 0x100) == other;
        };
        Require(name, "shared slot", first != second && &cache.GetBuffer(first_id) == first &&
                    &cache.GetBuffer(second_id) == second && read(colliding, 0x8000).first == first &&
                    peeks(first_id, second_id) && read(twin, 0x8000).first == second && peeks(first_id, second_id),
                "ranges that share a lookup's place got each other's buffer, or none");
        write(colliding, ++value);
        (void)read(twin, 0x8000);
        const auto [buffer, start] = read(colliding, 0x8000);
        Require(name, "shared slot written", word(*buffer, start) == value,
                "a read that lost its lookup's place missed a guest write");
        (void)read(twin, 0x8000);
        const auto grown = cache.FindBuffer(colliding, 0x10000);
        Require(name, "shared slot joined", grown != first_id && peeks(grown, second_id) &&
                    !cache.PeekBuffer(colliding + 0x10000, 0x100),
                "a buffer that is gone was found, or the other range lost its own");
      }

      // Reads keep a buffer from the collector; without them it goes, and is found no more.
      constexpr uint64_t used = base + 0x40000;
      constexpr uint64_t unused = base + 0x60000;
      (void)read_twice(unused, 0x8000);
      for (u32 tick = 0; tick <= 160; ++tick) {
        (void)read_twice(used, 0x8000);
        cache.RunGarbageCollector();
      }
      BufferCacheTestAccess::SetGarbageCollectionThresholds(cache, 0, never);
      cache.RunGarbageCollector();
      BufferCacheTestAccess::SetGarbageCollectionThresholds(cache, never, never);
      Require(name, "collector",
              cache.IsRegionRegistered(used, 0x8000) && !cache.IsRegionRegistered(unused, 0x8000),
              "repeated reads did not keep a buffer, or an unused one stayed");
      const auto again = cache.FindBuffer(unused, 0x100);
      Require(name, "collected buffer",
              again && again == BufferCacheTestAccess::PageOwner(cache, unused),
              "a lookup found a collected buffer");

      (void)read_twice(used, 0x8000);
      context.UnmapMemory(used, 0x8000);
      context.MapMemory(used, 0x8000);
      std::memcpy(reinterpret_cast<void *>(used + 0x4000), &++value, sizeof(value));
      const auto remapped = read(used, 0x8000);
      Require(name, "mapped again", word(*remapped.first, remapped.second + 0x4000) == value,
              "a read missed the contents of memory mapped again");

      // Formatted reads take the texels of an image at their address, each time.
      constexpr uint64_t texels = base + 0x80000;
      (void)read_twice(texels, 0x8000, true);
      auto desc = MakeLinearDesc(texels, 0x4000, vk::Format::eR32Uint, Prospero::BufferFormat::k32UInt,
                                 Prospero::ImageType::kColor2D, {64, 64, 1}, 1, 4, 1);
      const auto image = textures.FindImage(desc);
      (void)textures.FindTexture(image, desc);
      for (u32 round = 0; round < 2; ++round) {
        vk::ClearValue clear{};
        clear.color.uint32[0] = ++value;
        TextureCacheTestAccess::ClearImage(textures, scheduler.Current(), image,
                                           {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}, clear);
        const auto [buffer, start] = read(texels, 0x8000, true);
        Require(name, "image at the address", word(*buffer, start) == value,
                "a formatted read missed what the GPU wrote to the image");
      }

      context.UnmapMemory(base, size);
      context.UnmapMemory(twin, twin_size);
      scheduler.Finish();
    });
    context.ShutdownGpu();
    Require(name, "release", LibKernel::Memory::KernelCheckedReleaseDirectMemory(physical, size) == 0 &&
                LibKernel::Memory::KernelCheckedReleaseDirectMemory(twin_physical, twin_size) == 0,
            "buffer lookup release failed");
    std::printf("[gpu]     %-32s ok\n", name);
    CheckFrontCopyStores();
    CheckKnownWrites();
  }

  // Stores the emulator makes itself keep only their own bytes from being uploaded ahead of the
  // command buffer, and a signal counts only if something is recorded that it could be about.
  void CheckFrontCopyStores() {
    constexpr const char *name = "FrontCopyStores";
    constexpr uint64_t base = 0x0000000207b00000ull;
    constexpr uint64_t size = 0x100000, block = 0x8000;
    if (m_transfer_queue == nullptr) {
      std::printf("[gpu]     %-32s skipped: no transfer queue\n", name);
      return;
    }
    const auto saved = std::exchange(g_front_copies, 1);
    int64_t physical = -1;
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "allocation",
            LibKernel::Memory::KernelAllocateDirectMemory(
                0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &physical) == 0 &&
                LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, physical, 0x10000) == 0 &&
                mapped == reinterpret_cast<void *>(base),
            "guest allocation failed");
    std::memset(mapped, 0, size);
    RenderContext context(m_runtime_context);
    context.InitializeGpu(nullptr);
    LibKernel::Memory::InstallGpuResources(&context);
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
      auto &cache = context.GetBufferCache();
      auto &scheduler = context.GetCommandScheduler();
      auto &stats = PerfDiag::GetStats();
      const auto slot = [&](u32 index) { return base + index * block; };
      const auto write = [&](u32 index, u32 value) {
        Require(name, "guest write", context.InvalidateMemory(slot(index), sizeof(value)),
                "the written page is not mapped");
        std::memcpy(reinterpret_cast<void *>(slot(index)), &value, sizeof(value));
      };
      const auto bind = [&](u32 index) { return cache.ObtainBuffer(slot(index), block, false); };
      const auto gained = [](auto &counter, auto &&work) {
        const auto before = counter.load();
        work();
        return counter.load() - before;
      };
      // Records a read of the slot's first word, as a draw or dispatch would.
      auto results = CreateHostBuffer(name, 21 * sizeof(u32), vk::BufferUsageFlagBits::eTransferDst,
                                      std::vector<u32>(21, 0xdeadbeefu));
      const auto read = [&](u32 index, u32 result) {
        const auto [buffer, offset] = bind(index);
        scheduler.EndRendering();
        const auto command = scheduler.Current().Handle();
        const vk::BufferCopy copy{offset, result * sizeof(u32), sizeof(u32)};
        command.copyBuffer(buffer->Handle(), results.buffer, 1, &copy);
        const vk::MemoryBarrier after{.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                                      .dstAccessMask = vk::AccessFlagBits::eHostRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
                                {}, 1, &after, 0, nullptr, 0, nullptr);
      };
      for (u32 index = 0; index < 5; ++index) (void)bind(index); // Creates the buffers.

      // With nothing recorded, a signal is about older submissions only.
      scheduler.Finish();
      scheduler.NoteGuestSignal();
      write(0, 1);
      Require(name, "signal first", !scheduler.GuestSignalled() &&
                                        gained(stats.uploads_first, [&] { read(0, 0); }) == 1,
              "a signal before the first command kept an upload in place");
      scheduler.NoteGuestSignal();
      write(0, 2);
      Require(name, "signal after a read", scheduler.GuestSignalled() &&
                                               gained(stats.front_sections, [&] { read(0, 1); }) == 1 &&
                                               !scheduler.GuestSignalled(),
              "an upload overtook work the guest may know to be done");

      // A fill in the place of a dispatch.
      scheduler.Finish();
      write(1, 3);
      read(1, 2);
      cache.FillBuffer(slot(1), sizeof(u32), 4, false);
      write(2, 5);
      Require(name, "beside a fill", gained(stats.uploads_first, [&] { (void)bind(2); }) == 1,
              "a fill kept the upload of other bytes in place");
      Require(name, "fill", gained(stats.uploads_over_writes, [&] { read(1, 3); }) == 1,
              "filled bytes were uploaded ahead of the commands before the fill");

      // The keys that a color clear leaves in its metadata once it is applied to the image.
      scheduler.Finish();
      read(3, 4); // The metadata of a cleared image, all zero.
      auto cleared = MakeLinearDesc(slot(4), 0x4000, vk::Format::eR8G8B8A8Unorm,
                                    Prospero::BufferFormat::k8_8_8_8UNorm, Prospero::ImageType::kColor2D,
                                    {64, 64, 1}, 1, 4, 1);
      cleared.info.metadata.kind = ImageMetadataKind::Dcc;
      cleared.info.metadata.range = {slot(3), 0x1000};
      (void)context.GetTextureCache().FindImage(cleared);
      u32 key = 0;
      Require(name, "applied clear",
              LibKernel::Memory::TryReadBacking(slot(3), &key, sizeof(key)) && key == 0xffffffffu,
              "the lookup did not apply the clear, so nothing was tested");
      write(2, 6);
      Require(name, "beside a color clear", gained(stats.uploads_first, [&] { (void)bind(2); }) == 1,
              "a color clear kept the upload of other bytes in place");
      Require(name, "color clear", gained(stats.uploads_over_writes, [&] { read(3, 5); }) == 1,
              "the new keys were uploaded ahead of the commands before the clear");

      // Memory mapped anew: what was recorded before keeps the old bytes, without a wait.
      scheduler.Finish();
      write(5, 7);
      read(5, 6);
      const auto unmap_tick = scheduler.CurrentTick();
      context.UnmapMemory(slot(5), block);
      Require(name, "unmap under a read", scheduler.CurrentTick() == unmap_tick,
              "an unmap waited for a command that only reads its copy of the range");
      context.MapMemory(slot(5), block);
      write(5, 8);
      Require(name, "mapped anew", gained(stats.front_sections, [&] { read(5, 7); }) == 1,
              "bytes of a new mapping overtook a command that read the old one");

      // The full barrier before a fill or copy also serves the next writer.
      (void)scheduler.Current().Handle();
      cache.FillBuffer(0, sizeof(u32), 0, true);
      Require(name, "one barrier", scheduler.Current().IsSynced() == g_one_barrier,
              "a fill left the command buffer in the wrong state");

      // After a signal, bytes stored since the submission began are uploaded behind what is recorded, where a
      // section begins. Later uploads join it ahead of what the section holds, but not over bytes that one of
      // its commands may have read before they were stored.
      scheduler.Finish();
      g_front_copies = 2;
      const auto wrong = gained(stats.front_wrong, [&] {
        write(0, 10);
        read(0, 8);
        scheduler.NoteGuestSignal();
        for (u32 index = 0; index < 3; ++index) write(index, 11 + index);
        const auto tick = scheduler.CurrentTick();
        Require(name, "section", gained(stats.front_sections, [&] { read(0, 9); }) == 1 &&
                                     scheduler.InLaterSection(),
                "bytes stored after a command read them began no section");
        (void)cache.ObtainBuffer(slot(0), 256, false); // The check mode keeps these bytes.
        Require(name, "joins the section",
                gained(stats.uploads_first, [&] { read(1, 10); }) == 1 && !scheduler.GuestSignalled(),
                "an upload stored before the section was not put ahead of it");
        write(0, 14);
        Require(name, "read in the section", gained(stats.front_sections, [&] { read(0, 11); }) == 1,
                "an upload overtook a command of its section that read the bytes");
        const auto sections = scheduler.SectionCount();
        Require(name, "beside a store", gained(stats.uploads_first, [&] { read(2, 12); }) == 1 &&
                                            scheduler.SectionCount() == sections,
                "a store kept the upload of other bytes in place");
        scheduler.NoteGuestSignal();
        write(1, 15);
        read(1, 13);
        Require(name, "one submission", scheduler.SectionCount() == sections + 1 &&
                                            scheduler.CurrentTick() == tick,
                "a second signal began no section of the same submission");
        // Bytes stored before the submission began cross signals: whoever had read them had uploaded them.
        write(0, 16);
        write(1, 17);
        scheduler.Finish();
        const auto next = scheduler.SectionCount();
        read(0, 14);
        scheduler.NoteGuestSignal();
        Require(name, "across a signal", gained(stats.uploads_first, [&] { read(1, 15); }) == 1 &&
                                             scheduler.SectionCount() == next && scheduler.GuestSignalled(),
                "an upload that was due before a signal stayed behind it");
        // The guest uses memory again as soon as its label says so, before the card has done anything.
        write(0, 18);
        read(0, 16);
        Require(name, "used again", scheduler.SectionCount() == next + 1, "a store after a signal went ahead of it");
      });
      g_front_copies = 1;
      Require(name, "sections checked", wrong == 0, "an upload changed bytes under an earlier binding");
      scheduler.Finish();
      Require(name, "next submission", !scheduler.InLaterSection(), "a section outlasted its submission");

      // With gpuBackend.signalSections a later section asks for a signal of its own, as the first one does.
      g_signal_sections = 1;
      Require(name, "sections by signals", gained(stats.front_sections, [&] {
                write(0, 19);
                read(0, 17);
                scheduler.NoteGuestSignal();
                write(0, 20);
                read(0, 18); // Begins one.
                write(1, 21);
                read(1, 19); // Joins it: nothing in it read these bytes, and no signal came.
                scheduler.NoteGuestSignal();
                write(1, 22);
                read(1, 20); // Begins another, or the read before would see it.
              }) == 2,
              "a store without a signal began a section, or one after a signal did not");
      g_signal_sections = 0;
      scheduler.Finish();

      const auto words = ReadBuffer(name, results, 21);
      const std::vector<u32> expected{1,  2,  3,  4,  0,  0xffffffffu, 7,  8,  10, 11, 12,
                                      14, 13, 15, 16, 17, 18,          19, 20, 21, 22};
      for (u32 i = 0; i < expected.size(); ++i) {
        Require(name, "contents", words[i] == expected[i],
                "read " + std::to_string(i) + " gave " + std::to_string(words[i]) + " instead of " +
                    std::to_string(expected[i]));
      }
      DestroyBuffer(&results);
      context.UnmapMemory(base, size);
      scheduler.Finish();
    });
    g_front_copies = saved;
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
    Require(name, "release",
            LibKernel::Memory::KernelMunmap(base, size) == 0 &&
                LibKernel::Memory::KernelReleaseDirectMemory(physical, size) == 0,
            "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }

  // A written range is noted once per tick, until something takes from what was noted. Also: copies of
  // finished writes are not held up by the submissions of others, and a submission that CountWork makes
  // on its own does not end the time for which uploads of memory read by address were looked for.
  void CheckKnownWrites() {
    constexpr const char *name = "KnownWrites";
    constexpr uint64_t base = 0x0000000207b00000ull;
    constexpr uint64_t size = 0x100000, block = 0x8000;
    if (m_transfer_queue == nullptr) {
      std::printf("[gpu]     %-32s skipped: no transfer queue\n", name);
      return;
    }
    const auto saved = g_dedup_written;
    int64_t physical = -1;
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "allocation",
            LibKernel::Memory::KernelAllocateDirectMemory(
                0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &physical) == 0 &&
                LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, physical, 0x10000) == 0 &&
                mapped == reinterpret_cast<void *>(base),
            "guest allocation failed");
    std::memset(mapped, 0, size);
    RenderContext context(m_runtime_context);
    context.InitializeGpu(nullptr);
    LibKernel::Memory::InstallGpuResources(&context);
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
      auto &cache = context.GetBufferCache();
      auto &textures = context.GetTextureCache();
      auto &scheduler = context.GetCommandScheduler();
      const auto fill = [&](uint64_t address, u32 value) {
        auto &buffer = cache.GetBuffer(cache.FindBuffer(address, sizeof(value)));
        buffer.Fill(buffer.Offset(address), sizeof(value), value);
      };
      // Binds the whole block as written, and returns whether it did not have to be noted again.
      const auto bind = [&](uint64_t address) {
        const auto before = cache.KnownWrites();
        (void)cache.ObtainBuffer(address, block, true);
        return cache.KnownWrites() != before;
      };
      const auto tell_images = [&](uint64_t address) {
        const auto before = cache.KnownImageWrites();
        cache.NoteWriteToImages(address, block);
        return cache.KnownImageWrites() != before;
      };
      const auto word = [&](uint64_t address) {
        u32 value = 0;
        LibKernel::Memory::TryReadBacking(address, &value, sizeof(value));
        return value;
      };

      for (const int mode : {0, 1, 2}) {
        g_dedup_written = mode;
        const auto slot = [&](u32 index) { return base + (mode * 8u + index) * block; };
        for (u32 index = 0; index < 6; ++index) (void)cache.FindBuffer(slot(index), block);
        if (mode == 0) {
          Require(name, "turned off", !bind(slot(0)) && !bind(slot(0)) && !tell_images(slot(0)) &&
                      !tell_images(slot(0)), "a write was left out although that is turned off");
          continue;
        }

        // Within a tick once, also in later packets.
        scheduler.Finish();
        const bool first = bind(slot(0)), second = bind(slot(0));
        cache.StampGpuWrites();
        const bool third = bind(slot(0));
        fill(slot(0), 10);
        cache.StampGpuWrites();
        Require(name, "noted once", !first && second && third, "wrong binds were noted");
        Require(name, "still pending", cache.HasGpuDirtyBytes(slot(0), block) &&
                    cache.HasUnfinishedWrites(slot(0), block), "a repeated write is not pending");
        scheduler.Finish();
        Require(name, "next tick", !bind(slot(0)), "a note outlived its tick");

        // The work is submitted while the draw of a repeated write is prepared: it belongs to the next tick.
        cache.StampGpuWrites();
        scheduler.Finish();
        (void)bind(slot(1));
        cache.StampGpuWrites();
        const auto noted = scheduler.CurrentTick();
        Require(name, "repeated before a submission", bind(slot(1)), "the write was noted again");
        scheduler.Flush();
        fill(slot(1), 20);
        cache.StampGpuWrites();
        scheduler.WaitFinished(noted);
        Require(name, "write of the next tick", cache.HasUnfinishedWrites(slot(1), block),
                "a repeated write counts as finished with the submission before it");
        cache.ReadMemory(slot(1), sizeof(u32));
        Require(name, "value of the next tick", word(slot(1)) == 20, "a readback lost a repeated write");

        // Reading back other, finished bytes takes from what was noted, without a submission.
        (void)bind(slot(3));
        fill(slot(3), 30);
        cache.StampGpuWrites();
        scheduler.Finish();
        (void)bind(slot(2));
        const bool known = bind(slot(2));
        const auto tick = scheduler.CurrentTick();
        cache.ReadMemory(slot(3), sizeof(u32));
        Require(name, "reset by a readback", known && scheduler.CurrentTick() == tick && word(slot(3)) == 30 &&
                    !bind(slot(2)) && bind(slot(2)), "a readback did not have the writes noted again");

        // Metadata that was found free of clear keys is not once it is written again.
        cache.MarkColorMetadataChecked(slot(2), block, 1);
        (void)bind(slot(2));
        Require(name, "checked metadata", !cache.IsColorMetadataChecked(slot(2), block, 1),
                "a repeated write left checked metadata as it was");

        // A store of the CPU beside the GPU's word, then the GPU again.
        fill(slot(2), 40);
        cache.StampGpuWrites();
        Require(name, "guest store", context.InvalidateMemory(slot(2) + 8, sizeof(u32)), "not mapped");
        const u32 stored = 41;
        std::memcpy(reinterpret_cast<void *>(slot(2) + 8), &stored, sizeof(stored));
        Require(name, "reset by a store", !bind(slot(2)), "a store did not have the write noted again");
        fill(slot(2), 42);
        cache.StampGpuWrites();
        cache.ReadMemory(slot(2), block);
        Require(name, "store and write", word(slot(2)) == 42 && word(slot(2) + 8) == stored,
                "a store or the write after it was lost");

        // Images: none over the range, then one that is registered, which hears of every write.
        Require(name, "no image", !tell_images(slot(4)) && tell_images(slot(4)),
                "a range without images was looked up again, or never");
        auto desc = MakeLinearDesc(slot(4), 0x4000, vk::Format::eR32Uint, Prospero::BufferFormat::k32UInt,
                                   Prospero::ImageType::kColor2D, {64, 64, 1}, 1, 4, 1);
        const auto image = textures.FindImage(desc);
        for (u32 round = 0; round < 2; ++round) {
          (void)textures.FindTexture(image, desc);
          textures.UpdateImage(image);
          const bool loaded = !TextureCacheTestAccess::IsBufferModified(textures, image);
          Require(name, "new image", loaded && !tell_images(slot(4)) &&
                      TextureCacheTestAccess::IsBufferModified(textures, image),
                  "an image did not hear of a repeated write");
        }
        // The same for the fill of a depth surface's metadata.
        (void)tell_images(slot(5));
        (void)textures.NoteMetaFill(slot(5), block, 0, false);
        Require(name, "noted fill", textures.MayOverlapMetaFills(slot(5), block) && !tell_images(slot(5)) &&
                    !textures.MayOverlapMetaFills(slot(5), block), "a repeated write left a fill as it was");

        // Ranges that are written for the first time: left alone only without an image or fill in them.
        const auto lone = [&](uint64_t address, uint64_t bytes) {
          const auto before = cache.LoneWrites();
          cache.NoteWriteToImages(address, bytes);
          return cache.LoneWrites() != before;
        };
        const auto load = [&](ImageId id, const TextureCache::ImageDesc &of) {
          (void)textures.FindTexture(id, of);
          textures.UpdateImage(id);
          return !TextureCacheTestAccess::IsBufferModified(textures, id);
        };
        Require(name, "new range", lone(slot(6), 0x100), "a range without anything in it was looked up twice");
        Require(name, "new range of an image", load(image, desc) && !lone(slot(4), 0x100) &&
                    TextureCacheTestAccess::IsBufferModified(textures, image),
                "an image did not hear of the first write to a part of it");
        // An image that comes after the range was found free.
        Require(name, "free range", lone(slot(7), 0x4000), "a range without an image was not left alone");
        auto later = MakeLinearDesc(slot(7), 0x4000, vk::Format::eR32Uint, Prospero::BufferFormat::k32UInt,
                                    Prospero::ImageType::kColor2D, {64, 64, 1}, 1, 4, 1);
        const auto late_image = textures.FindImage(later);
        const auto known_before = cache.KnownImageWrites();
        Require(name, "later image", load(late_image, later) && !lone(slot(7), 0x4000) &&
                    cache.KnownImageWrites() == known_before &&
                    TextureCacheTestAccess::IsBufferModified(textures, late_image),
                "an image did not hear of a write to a range that was free before it");
        (void)textures.NoteMetaFill(slot(5), 0x100, 0, false);
        (void)textures.NoteMetaFill(slot(5) + 0x400, 0x100, 0, false);
        Require(name, "between two fills", lone(slot(5) + 0x200, 0x100) &&
                    textures.MayOverlapMetaFills(slot(5), 0x100) &&
                    textures.MayOverlapMetaFills(slot(5) + 0x400, 0x100), "a write beside the fills took one");
        Require(name, "new range of a fill", !lone(slot(5), 0x100) &&
                    !textures.MayOverlapMetaFills(slot(5), 0x100) &&
                    textures.MayOverlapMetaFills(slot(5) + 0x400, 0x100), "a first write left a fill as it was");
        Require(name, "last fill", !lone(slot(5) + 0x400, 0x100) && lone(slot(5) + 0x300, 0x10),
                "the bounds of the fills outlived them");
        // More fills than the list has places: the last place stands for all from there on.
        const auto fill_at = [&](u32 index) { return slot(5) + uint64_t{index} * 0x200; };
        const auto all_noted = [&](u32 first, u32 count) {
          bool noted = true;
          for (u32 i = first; i < first + count; ++i)
            noted &= textures.MayOverlapMetaFills(fill_at(i) + 0xff, 1) && textures.MayOverlapMetaFills(fill_at(i), 1);
          return noted;
        };
        for (u32 i = 0; i < 70; ++i) (void)textures.NoteMetaFill(fill_at(69 - i), 0x100, 0, false);
        bool between = textures.MayOverlapMetaFills(slot(5) - 0x100, 0x100);
        for (u32 i = 0; i < 63; ++i) between |= textures.MayOverlapMetaFills(fill_at(i) + 0x100, 0x100);
        Require(name, "many fills", all_noted(0, 70) && !between && !textures.MayOverlapMetaFills(fill_at(70), 0x100),
                "a fill is not seen, or a write beside the fills looks like one to them");
        (void)textures.InvalidateMemoryFromGPU(fill_at(1), 0x100);
        Require(name, "one of many fills", !textures.MayOverlapMetaFills(fill_at(1), 0x100) && all_noted(0, 1) &&
                    all_noted(2, 68), "a write to one fill took another or left it");
        (void)textures.InvalidateMemoryFromGPU(slot(5), 70 * 0x200);
        Require(name, "no fill left", !textures.MayOverlapMetaFills(slot(5), 70 * 0x200), "fills outlived a write to all");
        Require(name, "nothing missing", cache.WrongKnownWrites() == 0, "the check found a write missing");
      }

      // Writes of one shader that lie side by side are noted as one, with the same bytes.
      {
        const uint64_t side = base + 27 * block, border = side + block, pictured = base + 29 * block,
                       holed = base + 30 * block;
        for (const auto address : {side, border, pictured, holed}) (void)cache.FindBuffer(address, block);
        auto picture = MakeLinearDesc(pictured + 0x4000, 0x4000, vk::Format::eR32Uint, Prospero::BufferFormat::k32UInt,
                                      Prospero::ImageType::kColor2D, {64, 64, 1}, 1, 4, 1);
        (void)textures.FindImage(picture);
        const auto join = [&](std::vector<JoinedWrite> writes) {
          std::array<Libs::Graphics::Buffer *, 4> buffers{};
          (void)JoinWrites(context, writes, buffers);
          return buffers;
        };
        using Buffers = std::array<Libs::Graphics::Buffer *, 4>;
        for (const int mode : {0, 1, 2}) {
          g_dedup_written = mode;
          // The second and the last overlap, as an output that a shader does not have begins with the next one.
          const auto neighbours = join({{side + 0x140, 0x24, 0}, {side + 0x100, 0x40, 1}, {side + 0x2000, 4, 2},
                                        {side + 0x150, 0x400, 3}});
          auto *whole = &cache.GetBuffer(cache.OwnerOf(side));
          Require(name, "joined neighbours",
                  neighbours == (mode == 0 ? Buffers{} : Buffers{whole, whole, nullptr, whole}),
                  "the wrong writes were noted together");
          Require(name, "joined bytes",
                  cache.HasOnlyGpuDirtyBytes(side + 0x100, 0x450) == (mode != 0) &&
                      !cache.HasGpuDirtyBytes(side, 0x100) && !cache.HasGpuDirtyBytes(side + 0x550, 0x1ab0),
                  "joined writes left out bytes or noted others");
          // A hole within a page or two stays as it is. With a page between them they are not joined.
          auto *by = mode == 0 ? nullptr : &cache.GetBuffer(cache.OwnerOf(holed));
          Require(name, "writes with a hole",
                  join({{holed + 0x5000, 4, 3}, {holed, 0x40, 0}, {holed + 0x44, 0x40, 1}, {holed + 0x1800, 8, 2}}) ==
                          Buffers{by, by, by, nullptr} &&
                      cache.HasOnlyGpuDirtyBytes(holed, 0x40) == (mode != 0) &&
                      cache.HasOnlyGpuDirtyBytes(holed + 0x44, 0x40) == (mode != 0) &&
                      cache.HasOnlyGpuDirtyBytes(holed + 0x1800, 8) == (mode != 0) &&
                      !cache.HasGpuDirtyBytes(holed + 0x40, 4) && !cache.HasGpuDirtyBytes(holed + 0x84, 0x177c) &&
                      !cache.HasGpuDirtyBytes(holed + 0x1808, 0x37f8 + 4),
                  "writes near each other were not joined, or the bytes between them were noted");
          // A clear that was noted for the hole outlives the writes beside it.
          (void)textures.NoteMetaFill(holed + 0x7040, 0x100, 0, false);
          (void)join({{holed + 0x7000, 0x40, 0}, {holed + 0x7140, 0x40, 1}});
          Require(name, "fill in a hole", textures.MayOverlapMetaFills(holed + 0x7040, 0x100),
                  "writes beside a fill took it");
          (void)textures.InvalidateMemoryFromGPU(holed + 0x7040, 0x100);
          Require(name, "writes with an image", join({{pictured + 0x3fc0, 0x40, 0}, {pictured + 0x4000, 0x40, 1}}) ==
                      Buffers{}, "a write to an image was joined with one beside it");
          Require(name, "writes of two buffers", cache.OwnerOf(side) != cache.OwnerOf(border) &&
                      join({{border - 0x40, 0x40, 0}, {border, 0x40, 1}}) == Buffers{},
                  "writes to two buffers were joined");
        }
        // As many as the dispatch that culls the game's proxy sets has. A search for each of them held the GPU
        // thread up for 4 ms. Once all side by side in another order than their index, once with holes.
        g_dedup_written = 1;
        constexpr u32 many = 2500;
        for (const u32 apart : {0u, 4u}) {
          std::vector<JoinedWrite> writes;
          for (u32 index = 0; index < many; ++index) {
            const uint64_t place = uint64_t{index} * 7u % many;
            writes.push_back({(apart == 0 ? side + 0x2800 : holed + 0x2000) + place * (4u + apart), 4, index});
          }
          std::vector<Libs::Graphics::Buffer *> buffers(many);
          const auto steps = JoinWrites(context, writes, buffers);
          auto *const wanted = &cache.GetBuffer(cache.OwnerOf(apart == 0 ? side : holed));
          Require(name, "many writes", std::ranges::all_of(buffers, [&](auto *buffer) { return buffer == wanted; }),
                  "of many writes some got the wrong buffer");
          Require(name, "bytes of many writes", apart == 0 || (!cache.HasGpuDirtyBytes(holed + 0x2004, 4) &&
                      cache.HasOnlyGpuDirtyBytes(holed + 0x2008, 4)), "a hole between many writes was noted");
          // Sorting takes about 11 comparisons for each, a search 1,250.
          Require(name, "work for many writes", steps >= many && steps < many * 40u,
                  "the work grows faster than the number of writes: " + std::to_string(steps));
        }
        // Pages that all get a write are closed by one call. A page without one stays the CPU's.
        {
          const auto closes = [&](auto &&obtain) {
            const bool enabled = std::exchange(PerfDiag::g_enabled, true);
            const uint64_t before = PerfDiag::GetStats().gpu_closes;
            obtain();
            PerfDiag::g_enabled = enabled;
            return PerfDiag::GetStats().gpu_closes - before;
          };
          const auto joined = closes([&] {
            (void)join({{border, 0x40, 0}, {border + 0x100, 0x40, 1}, {border + 0x1ff0, 0x20, 2}, {border + 0x3000, 4, 3}});
          });
          Require(name, "pages of joined writes", joined == (KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2 ? 1u : 3u) &&
                      cache.HasOnlyGpuDirtyBytes(border + 0x100, 0x40) && cache.HasOnlyGpuDirtyBytes(border + 0x1ff0, 0x20) &&
                      cache.HasOnlyGpuDirtyBytes(border + 0x3000, 4) && !cache.HasGpuDirtyBytes(border + 0x140, 0x1eb0) &&
                      !cache.HasGpuDirtyBytes(border + 0x2010, 0xff0),
                  "the pages of joined writes were closed one by one, or bytes between them were noted");
          const std::array<BufferCache::Part, 2> sparse{{{0, 0x40}, {0x2000, 0x40}}};
          const auto apart = closes([&] {
            (void)cache.ObtainBuffer(border + 0x5000, 0x2040, true, false, {}, sparse);
          });
          Require(name, "page between parts", apart == 2 && cache.IsRegionGpuModified(border + 0x5000, 1) &&
                      !cache.IsRegionGpuModified(border + 0x6000, 0x1000) && cache.IsRegionGpuModified(border + 0x7000, 1),
                  "a page without a write was closed as if the GPU wrote to it");
        }
        Require(name, "joined writes", PerfDiag::GetStats().joins_wrong == 0,
                "writes noted together differ from each alone");
      }
      g_dedup_written = saved;

      // The submission of a copy whose write is not finished takes long. One of finished bytes passes it.
      const char *thread = std::getenv("KYTY_TRANSFER_THREAD");
      if (m_ready_transfer_queue != nullptr && (thread == nullptr || std::atoi(thread) != 0)) {
        constexpr uint64_t ready = base + 24 * block, late = base + 25 * block;
        bool passed = false;
        for (u32 round = 0; round < 5 && !passed; ++round) {
          const auto ready_id = cache.FindBuffer(ready, block), late_id = cache.FindBuffer(late, block);
          (void)bind(ready);
          fill(ready, 50 + round);
          cache.StampGpuWrites();
          scheduler.Finish();
          const auto done = scheduler.CurrentTick() - 1;
          (void)bind(late);
          fill(late, 60 + round);
          cache.StampGpuWrites();
          TransferSubmits::s_delay_us = 200000;
          auto *slow = BufferCacheTestAccess::StartTransfer(cache, late_id, late, scheduler.CurrentTick());
          std::this_thread::sleep_for(std::chrono::milliseconds(20)); // Its thread is in the delay now.
          TransferSubmits::s_delay_us = 0;
          scheduler.Flush();
          auto *fast = BufferCacheTestAccess::StartTransfer(cache, ready_id, ready, done);
          Require(name, "copies", slow != nullptr && fast != nullptr, "a copy did not start");
          BufferCacheTestAccess::FinishTransfer(cache, *fast);
          passed = !BufferCacheTestAccess::HasLanded(cache, *slow);
          Require(name, "finished copy", word(ready) == 50 + round, "the copy of finished bytes was stale");
          BufferCacheTestAccess::FinishTransfer(cache, *slow);
          Require(name, "late copy", BufferCacheTestAccess::FirstCopiedWord(*slow) == 60 + round,
                  "the copy that was submitted late was stale");
        }
        Require(name, "finished copy first", passed,
                "a copy of finished bytes waited for the submission of another");
      }

      // Outside of a render pass, 17 draws are enough for an idle card. DrawTick goes on, BdaTick does not,
      // until a submission of another cause.
      const char *early = std::getenv("KYTY_EARLY_SUBMIT");
      if (early == nullptr || early[0] != '0') {
        scheduler.Finish();
        const auto tick = scheduler.CurrentTick();
        for (u32 work = 0; work < 100 && scheduler.CurrentTick() == tick; ++work) scheduler.CountWork();
        if (scheduler.CurrentTick() != tick) { // Not with KYTY_COALESCE_SUBMIT.
          Require(name, "idle submission", scheduler.BdaTick() == tick && scheduler.DrawTick() == tick + 1,
                  "an idle submission ended the wrong window");
          scheduler.Flush();
          Require(name, "other submission", scheduler.BdaTick() == scheduler.CurrentTick(),
                  "a submission of another cause kept the window");
        }
      }

      for (uint64_t address = base; address < base + size; address += block) {
        if (cache.HasGpuDirtyBytes(address, block)) cache.ReadMemory(address, block);
      }
      context.UnmapMemory(base, size);
      scheduler.Finish();
    });
    TransferSubmits::s_delay_us = 0;
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
    Require(name, "release",
            LibKernel::Memory::KernelMunmap(base, size) == 0 &&
                LibKernel::Memory::KernelReleaseDirectMemory(physical, size) == 0,
            "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
