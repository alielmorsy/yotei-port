// Textures whose pages are taken out of RAM: they load again with the same texels, and a store to such a
// page still reaches the image.
void CheckTrimmedTextures(VulkanHarness &vulkan) {
  constexpr const char *name = "TrimmedTextures";
  constexpr uint64_t base = 0x0000000208000000ull, size = 0x400000;
  if (!LibKernel::Memory::g_trims_textures) {
    std::printf("[gpu]     %-32s skipped: not on this system or turned off\n", name);
    return;
  }
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x3, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  // Every block of the BC1 texture is another one.
  std::vector<uint64_t> blocks(size / sizeof(uint64_t));
  for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = (i + 1) * 0x9e3779b97f4a7c15ull;
  std::memcpy(mapped, blocks.data(), size);

  auto &graphics = vulkan.RuntimeContext();
  const auto previous = std::exchange(graphics.skipped_texture_levels, 1u);
  {
    RenderContext context(graphics);
    HW::Context registers{};
    HW::UserConfig user_config{};
    HW::Shader shaders{};
    auto &scheduler = context.GetCommandScheduler();
    scheduler.Begin(registers, user_config, shaders);
    context.InitializeGpu(nullptr);
    LibKernel::Memory::InstallGpuResources(&context);
    context.MapMemory(base, size);
    auto &cache = context.GetTextureCache();

    TextureCache::ImageDesc desc{};
    desc.info.data = {base, 0};
    desc.info.pixel_format = vk::Format::eBc1RgbaUnormBlock;
    desc.info.guest_format = Prospero::BufferFormat::kBc1UNorm;
    desc.info.extent = {2048, 2048, 1};
    desc.info.resources = {12, 1};
    desc.info.bytes_per_block = 8;
    desc.info.tile_mode = Prospero::TileMode::kStandard64KB;
    desc.info.UpdateSize();
    desc.view_info.format = desc.info.pixel_format;
    desc.view_info.type = vk::ImageViewType::e2D;
    desc.view_info.aspect = vk::ImageAspectFlagBits::eColor;
    desc.view_info.level_count = 12;
    desc.view_info.layer_count = 1;
    desc.view_info.usage = vk::ImageUsageFlagBits::eSampled;
    Require(name, "size", desc.info.data.size <= size, "the texture is larger than its memory");

    ImageId id{};
    // The blocks of the levels that are on the card, without those below 4 texels.
    const auto load = [&] {
      auto used = desc;
      id = cache.FindImage(used);
      Require(name, "view", cache.FindTexture(id, used) != nullptr, "the texture has no view");
      std::vector<u32> texels;
      for (u32 level = std::max(cache.GetImage(id).backing.first_level, 1u); level < 10; ++level) {
        const u32 side = 2048u >> level;
        auto part = vulkan.ReadCachedTexel(name, context, id, {}, {side, side, 1}, 0, level);
        texels.insert(texels.end(), part.begin(), part.begin() + (side / 4) * (side / 4) * 2);
      }
      return texels;
    };
    const auto original = load();
    const auto left_out = cache.GetImage(id).LeftOut().size;

    // Its own thread waits for frames, which do not come here.
    MemoryMap memory(graphics, cache, context.GetPageManager());
    const auto trimmed = [&] { return MemoryMapTestAccess::Trimmed(memory); };
    MemoryMapTestAccess::Trim(memory, 1);
    Require(name, "left-out level", trimmed() <= left_out && (trimmed() != 0) == (left_out != 0),
            "other pages than those of the level left out were trimmed at once");
    MemoryMapTestAccess::Trim(memory, 100);
    const auto first = trimmed();
    Require(name, "quiet texture", first > left_out && first <= desc.info.data.size,
            "the pages of a texture without stores were not trimmed");
    MemoryMapTestAccess::Trim(memory, 200);
    Require(name, "nothing left", trimmed() == first, "pages out of RAM were trimmed again");

    const auto prefetches = LibKernel::Memory::g_prefetch_counts.calls.load();
    cache.UnmapMemory(base, size);
    Require(name, "loaded again", load() == original, "a trimmed texture came back with other texels");
    Require(name, "prefetch", LibKernel::Memory::g_prefetch_counts.calls.load() > prefetches,
            "a trimmed texture was not prefetched");
    // The first look watches the pages of the new image, so only the second could take them.
    MemoryMapTestAccess::Trim(memory, 300);
    MemoryMapTestAccess::Trim(memory, 400);
    Require(name, "pages that came back", trimmed() - first <= left_out,
            "pages that were needed again left at once");

    // The first block of level 1.
    const auto at = desc.info.mip_layout[1].offset;
    blocks[at / sizeof(uint64_t)] = 0x0123456789abcdefull;
    LibKernel::Memory::WriteBacking(base + at, &blocks[at / sizeof(uint64_t)], sizeof(uint64_t));
    Require(name, "store", context.InvalidateMemory(base + at, sizeof(uint64_t)), "the texture is not mapped");
    const auto changed = load();
    Require(name, "store to a trimmed page",
            changed[0] == 0x89abcdefu && changed[1] == 0x01234567u &&
                std::equal(changed.begin() + 2, changed.end(), original.begin() + 2),
            "the image did not get just the block that was stored");
    Require(name, "guest memory", std::memcmp(mapped, blocks.data(), size) == 0,
            "guest memory has other bytes");

    context.UnmapMemory(base, size);
    scheduler.Finish();
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
  }
  graphics.skipped_texture_levels = previous;
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
  std::printf("[gpu]     %-32s ok\n", name);
}
