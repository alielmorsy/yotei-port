#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
  // gpuBackend.moveBlocks: images and buffers get other memory between two frames and keep all the rest.
  void CheckMovedBlocks() {
    constexpr const char *name = "MovedBlocks";
    constexpr uintptr_t base = 0x0000000206800000ull;
    constexpr uint64_t allocation_size = 0x400000;
    using BindingType = TextureCache::BindingType;
    EnsureRuntimeContext();
    int64_t direct_offset = -1;
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "direct mapping",
            Libs::LibKernel::Memory::KernelAllocateDirectMemory(
                0, Libs::LibKernel::Memory::KernelGetDirectMemorySize(), allocation_size, 0x200000, 0,
                &direct_offset) == 0 &&
                Libs::LibKernel::Memory::KernelMapDirectMemory(&mapped, allocation_size, 0x3, 0x10, direct_offset,
                                                               0x200000) == 0 &&
                mapped == reinterpret_cast<void *>(base),
            "mapping failed");
    std::memset(mapped, 0, allocation_size);
    {
      RenderContext context(m_runtime_context);
      auto &scheduler = context.GetCommandScheduler();
      auto &cache = context.GetTextureCache();
      auto &mover = context.GetBlockMover();
      HW::Context registers{};
      HW::UserConfig user_config{};
      HW::Shader shaders{};
      scheduler.Begin(registers, user_config, shaders);
      context.MapMemory(base, allocation_size);

      // Moves the image as BlockMover does, with the comparison, and gives the handle it had.
      const auto move = [&](ImageId id) {
        const auto old = cache.GetImage(id).backing.image;
        Require(name, "move", BlockMoverTestAccess::MoveImage(mover, id), "an image could not move");
        Require(name, "new handle", cache.GetImage(id).backing.image && cache.GetImage(id).backing.image != old,
                "a moved image has its old handle");
        return old;
      };
      const auto fill = [&](ImageId id, uint32_t level, uint32_t layer, uint32_t value) {
        vk::ClearValue clear{};
        clear.color.uint32[0] = value;
        TextureCacheTestAccess::ClearImage(cache, scheduler.Current(), id,
                                           {vk::ImageAspectFlagBits::eColor, level, 1, layer, 1}, clear);
      };

      // All levels and layers of a color image, written in the same submission.
      constexpr uint32_t levels = 4, layers = 3;
      auto color = MakeLinearDesc(base, 0, vk::Format::eR32Uint, Prospero::BufferFormat::k32UInt,
                                  Prospero::ImageType::kColor2D, {64, 64, 1}, layers, 4, 1);
      color.info.resources.levels = levels;
      color.info.tile_mode = Prospero::TileMode::kStandard4KB;
      color.info.UpdateSize();
      color.view_info.type = vk::ImageViewType::e2DArray;
      color.view_info.level_count = levels;
      color.view_info.layer_count = layers;
      const auto color_id = cache.FindImage(color);
      const auto old_view = cache.FindTexture(color_id, color);
      auto again = color;
      Require(name, "color image", cache.FindImage(again) == color_id && again.stamp.epoch != 0,
              "the image was not found again");
      const auto value_of = [](uint32_t level, uint32_t layer) { return 0x51000000u | level << 8u | layer; };
      for (uint32_t level = 0; level < levels; ++level)
        for (uint32_t layer = 0; layer < layers; ++layer) fill(color_id, level, layer, value_of(level, layer));
      (void)move(color_id);
      Require(name, "kept lookups", !context.GetResolveCache().Reuse(color_id, again.stamp),
              "a kept lookup would still bind the old view");
      Require(name, "same image", cache.FindImage(color) == color_id && cache.FindTexture(color_id, color) != old_view,
              "a moved image got another id or kept its view");
      for (uint32_t level = 0; level < levels; ++level)
        for (uint32_t layer = 0; layer < layers; ++layer)
          Require(name, "levels and layers",
                  ReadCachedTexel(name, context, color_id, {}, {1, 1, 1}, layer, level).front() ==
                      value_of(level, layer),
                  "a level or layer is lost");
      // Written right after the move, in the same submission.
      (void)move(color_id);
      fill(color_id, 1, 2, 0x1234567u);
      Require(name, "write after the move",
              ReadCachedTexel(name, context, color_id, {}, {1, 1, 1}, 2, 1).front() == 0x1234567u &&
                  ReadCachedTexel(name, context, color_id, {}, {1, 1, 1}, 1, 1).front() == value_of(1, 1),
              "a write after the move is lost, or reached another layer");
      scheduler.Finish();
      Require(name, "compared", BlockMoverTestAccess::Compared(mover) == 2 && BlockMoverTestAccess::Wrong(mover) == 0,
              "the comparison did not run or found a difference");
      Require(name, "old ones overwritten", BlockMoverTestAccess::Spoiled(mover) == 2,
              "an old image kept its contents, so whoever still used it would not show");

      // Depth with stencil: both aspects, and the plane's record still names its owner.
      auto depth = MakeLinearDesc(base + 0x100000, 0, vk::Format::eD32SfloatS8Uint, Prospero::BufferFormat::k32Float,
                                  Prospero::ImageType::kColor2D, {128, 128, 1}, 1, 4, 1);
      depth.type = BindingType::DepthTarget;
      depth.info.tile_mode = Prospero::TileMode::kDepth;
      depth.info.UpdateSize();
      depth.view_info.aspect = vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;
      depth.view_info.usage = vk::ImageUsageFlagBits::eDepthStencilAttachment;
      auto stencil = MakeLinearDesc(base + 0x140000, 0, vk::Format::eR8Uint, Prospero::BufferFormat::k8UInt,
                                    Prospero::ImageType::kColor2D, {128, 128, 1}, 1, 1, 1);
      stencil.type = BindingType::Storage;
      stencil.info.tile_mode = Prospero::TileMode::kDepth;
      stencil.info.pitch = 0;
      stencil.info.UpdateSize();
      stencil.view_info.usage = vk::ImageUsageFlagBits::eStorage;
      depth.info.stencil = stencil.info.data;
      const auto depth_id = cache.FindImage(depth);
      (void)cache.FindDepthTarget(depth_id, depth);
      vk::ClearValue clear{};
      clear.depthStencil = vk::ClearDepthStencilValue{0.25f, 0x5au};
      TextureCacheTestAccess::ClearImage(
          cache, scheduler.Current(), depth_id,
          {vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil, 0, 1, 0, 1}, clear);
      cache.MarkGpuWritten(depth_id);
      (void)move(depth_id);
      Require(name, "depth", ReadCachedTexel(name, context, depth_id).front() == std::bit_cast<u32>(0.25f),
              "the depth is lost");
      const auto stencil_id = cache.FindImage(stencil); // Takes the plane out of the depth image.
      (void)cache.FindTexture(stencil_id, stencil);
      Require(name, "stencil",
              ReadCachedTexel(name, context, stencil_id, {}, {4, 1, 1}).front() == 0x5a5a5a5au,
              "the stencil is lost");

      // The comparison finds what differs.
      const auto compared = BlockMoverTestAccess::Compared(mover);
      const auto wrong = BlockMoverTestAccess::Wrong(mover);
      Require(name, "difference", BlockMoverTestAccess::MoveImage(mover, color_id, [&] { fill(color_id, 0, 0, 7u); }),
              "an image could not move");
      scheduler.Finish();
      Require(name, "found difference",
              BlockMoverTestAccess::Compared(mover) == compared + 1 && BlockMoverTestAccess::Wrong(mover) == wrong + 1,
              "a changed copy compared equal");

      // What cannot follow stays.
      auto &shown = cache.GetImage(color_id);
      const auto stays = [&] { return BlockMoverTestAccess::WhyStays(cache, color_id); };
      Require(name, "moves", stays() == BlockStay::Moves, "a plain image would stay");
      shown.usage.video_out = true;
      Require(name, "display surface", stays() == BlockStay::Shown, "a display surface would move");
      shown.usage.video_out = false;
      shown.stays = true;
      Require(name, "upscaler", stays() == BlockStay::Upscaler, "an image that an upscaler knows would move");
      shown.stays = false;
      shown.binding.is_bound = true;
      Require(name, "bound", stays() == BlockStay::InUse, "a bound image would move");
      shown.binding.is_bound = false;

      // Whole blocks, without new ones. Buffers keep their addresses and contents.
      auto &buffers = context.GetBufferCache();
      constexpr uint64_t buffer_size = 10ull << 20u;
      std::array<uint64_t, 8> at{};
      for (uint32_t i = 0; i < at.size(); ++i) {
        at[i] = 0x0000000240000000ull + i * 0x1000000ull;
        auto &buffer = buffers.GetBuffer(buffers.FindBuffer(at[i], buffer_size));
        buffer.Fill(buffer_size - 4, 4, 0x71000000u + i);
      }
      const auto blocks = m_runtime_context.GetBlocks().second;
      m_runtime_context.NoteFrame(); // Or small ones would rather get a new block.
      for (uint32_t step = 0; step < 64; ++step) {
        m_runtime_context.NoteFrame();
        BlockMoverTestAccess::Step(mover);
        if (step % 8 == 7) scheduler.Finish();
      }
      BlockMoverTestAccess::Stop(mover);
      Require(name, "no new blocks", m_runtime_context.GetBlocks().second <= blocks, "a move made a new block");
      for (uint32_t i = 0; i < at.size(); ++i) {
        const auto id = BufferCacheTestAccess::PageOwner(buffers, at[i]);
        auto probe = CreateHostBuffer(name, 4, vk::BufferUsageFlagBits::eTransferDst, {});
        const vk::BufferCopy copy{buffer_size - 4, 0, 4};
        scheduler.EndRendering();
        scheduler.Current().Handle().copyBuffer(buffers.GetBuffer(id).Handle(), probe.buffer, 1, &copy);
        const vk::MemoryBarrier written{.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                                        .dstAccessMask = vk::AccessFlagBits::eHostRead};
        scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                                     vk::PipelineStageFlagBits::eHost, {}, 1, &written, 0, nullptr, 0,
                                                     nullptr);
        scheduler.Finish();
        const auto word = ReadBuffer(name, probe, 1).front();
        DestroyBuffer(&probe);
        Require(name, "buffer contents", word == 0x71000000u + i, "a moved buffer lost what the card wrote");
      }
      Require(name, "no difference", BlockMoverTestAccess::Wrong(mover) == wrong + 1, "a move changed contents");
      context.UnmapMemory(base, allocation_size);
      scheduler.Finish();
    }
    Require(name, "release",
            Libs::LibKernel::Memory::KernelMunmap(base, allocation_size) == 0 &&
                Libs::LibKernel::Memory::KernelReleaseDirectMemory(direct_offset, allocation_size) == 0,
            "release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
#endif
