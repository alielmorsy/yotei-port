  // A row past the end of a table of Ghost of Yotei: half the T# of a 256x256 RGBA32F array and then other data,
  // so that it has 1025 layers, 1 GB. A view of one layer must cost no more than that layer.
  void CheckHugeTextureLayer() {
    constexpr const char *name = "HugeTextureLayer";
    constexpr uint64_t base = 0x00000002a0000000ull, slice = 0x100000, layers = 1025, last_view = 1000;
    constexpr uint64_t table = base + layers * slice, table_size = 0x2000;
    constexpr uint64_t allocation_size = 0x40400000, alignment = 0x200000;
    static_assert(table + table_size <= base + allocation_size);
    namespace IR = ShaderRecompiler::IR;
    EnsureRuntimeContext();
    int64_t direct_offset = -1;
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "direct mapping",
            Libs::LibKernel::Memory::KernelAllocateDirectMemory(
                0, Libs::LibKernel::Memory::KernelGetDirectMemorySize(), allocation_size, alignment, 0,
                &direct_offset) == 0 &&
                Libs::LibKernel::Memory::KernelMapDirectMemory(&mapped, allocation_size, 0x3, 0x10,
                                                               direct_offset, alignment) == 0 &&
                mapped == reinterpret_cast<void *>(base),
            "guest allocation failed");
    std::memset(reinterpret_cast<void *>(table), 0, table_size);
    const auto fill = [&](uint64_t layer, float value) {
      std::fill_n(reinterpret_cast<float *>(base + layer * slice), slice / sizeof(float), value);
    };
    fill(0, 1.0f);
    fill(1, 2.0f);
    fill(last_view, 3.0f);
    const auto descriptor = [](uint32_t depth_and_base) {
      return std::array<uint32_t, 8>{
          static_cast<uint32_t>(base >> 8u),
          (static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) << 20u) | (3u << 30u),
          63u | (255u << 14u),
          DstSel(4, 5, 6, 7) | (static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u) |
              (static_cast<uint32_t>(Prospero::ImageType::kColor2DArray) << 28u),
          depth_and_base, 0x400u, 0u, 0u};
    };
    const std::array rows{descriptor(0x400u), descriptor(0x400u | static_cast<uint32_t>(last_view) << 16u)};
    std::memcpy(reinterpret_cast<void *>(table), rows.data(), sizeof(rows));
    auto readback = CreateHostBuffer(name, 4u * sizeof(float), vk::BufferUsageFlagBits::eTransferDst, {});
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
              device.createDescriptorSetLayout(&empty_info, nullptr, &empty) == vk::Result::eSuccess,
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
      IR::ImageHeapView view{};
      // One draw. Returns what it uploaded.
      const auto draw = [&](const char *step) {
        const auto &bytes = PerfDiag::GetStats().texture_upload_bytes;
        const auto before = bytes.load();
        Require(name, step, heap.Acquire({table, table_size, 32u, 0u, table_size / 32u, &sampled}, view),
                "the table was declined");
        heap.Rebind(executor);
        heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
        scheduler.Finish();
        heap.BeginDraw();
        return bytes.load() - before;
      };
      const auto image_of = [&](size_t row) {
        return ImageHeapTestAccess::ImageOf(heap, ImageHeapTestAccess::Slots(heap, 0u)[row * 8u]);
      };
      const auto texel = [&](ImageId id, uint32_t layer, int32_t x, int32_t y) {
        auto &image = textures.GetImage(id);
        image.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, {},
                      scheduler.Current().Handle());
        vk::BufferImageCopy copy{};
        copy.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, layer, 1};
        copy.imageOffset = vk::Offset3D{x, y, 0};
        copy.imageExtent = vk::Extent3D{1, 1, 1};
        scheduler.Current().Handle().copyImageToBuffer(
            image.backing.image, vk::ImageLayout::eTransferSrcOptimal, readback.buffer, 1, &copy);
        vk::BufferMemoryBarrier barrier{};
        barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
        barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = readback.buffer;
        barrier.size = readback.size;
        scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                                     vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1,
                                                     &barrier, 0, nullptr);
        scheduler.Finish();
        return std::bit_cast<float>(ReadBuffer(name, readback, 1)[0]);
      };

      Require(name, "first draw", draw("first draw") <= 2u * slice, "more than the two viewed layers were loaded");
      const auto first = image_of(0), last = image_of(1);
      Require(name, "images", first && last && first != last, "a row got no image of its own");
      for (const auto &[id, layer] : {std::pair{first, uint64_t{0}}, std::pair{last, last_view}}) {
        const auto &image = textures.GetImage(id);
        Require(name, "one layer",
                image.info.data == Libs::Graphics::GuestRange{base + layer * slice, slice} &&
                    image.info.resources.layers == 1u && image.backing.layers == 1u,
                "the image has layers that nothing reads");
      }
      Require(name, "texels", texel(first, 0, 200, 100) == 1.0f && texel(last, 0, 200, 100) == 3.0f,
              "a view reads another layer");

      const float changed = 4.0f;
      const auto write = [&](uint64_t layer) {
        Libs::LibKernel::Memory::WriteBacking(base + layer * slice, &changed, sizeof(changed));
        (void)context.InvalidateMemory(base + layer * slice, sizeof(changed));
      };
      (void)draw("settled"); // The copies above took both images out of their read layout.
      write(500);
      Require(name, "write elsewhere", draw("write elsewhere") == 0u,
              "a write to a layer that nothing reads loaded something");
      write(0);
      Require(name, "write to a viewed layer", draw("write to a viewed layer") <= slice,
              "a write to one layer loaded others");
      Require(name, "written texels", texel(first, 0, 0, 0) == changed && texel(first, 0, 200, 100) == 1.0f,
              "the written layer is wrong");

      // Once the array it is part of is there, the row views that.
      auto array = sampled;
      array.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray;
      array.resource_class = IR::ImageResourceClass::Sampled;
      array.numeric_class = Prospero::TextureNumericClass::Float;
      array.read = true;
      const auto whole = executor.ResolveTexture(array, {.dwords = descriptor(2u), .dword_count = 8u}).image_id;
      Require(name, "array", whole && textures.GetImage(whole).info.resources.layers == 3u && !executor.IsHuge(),
              "a small array lost layers");
      (void)draw("inside the array");
      Require(name, "inside the array",
              image_of(0) == whole && texel(whole, 0, 200, 100) == 1.0f && texel(whole, 1, 200, 100) == 2.0f,
              "the row does not view the array that holds its layer");

      context.UnmapMemory(base, allocation_size);
      scheduler.Finish();
      device.destroyPipelineLayout(layout, nullptr);
      device.destroyDescriptorSetLayout(empty, nullptr);
    }
    DestroyBuffer(&readback);
    Require(name, "release",
            Libs::LibKernel::Memory::KernelMunmap(base, allocation_size) == 0 &&
                Libs::LibKernel::Memory::KernelReleaseDirectMemory(direct_offset, allocation_size) == 0,
            "guest release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
