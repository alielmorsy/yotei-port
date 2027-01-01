  // KYTY_DISPATCH_ORDER: dispatches that only PFP_SYNC_ME or an indirect dispatch parts overlap if nothing known makes
  // one depend on the other, and keep their order if something does.
  void CheckDispatchOrder() {
    constexpr const char *name = "DispatchOrder";
    constexpr uint64_t base = 0x0000000207b00000ull;
    constexpr uint64_t size = 0x100000, block = 0x8000;
    constexpr u32 lanes = 32, slots = 12, arguments = 16, known_arguments = 17, image_block = 18,
                  result = 20;
    const auto saved_front_copies = std::exchange(g_front_copies, 0);
    const auto saved_mode = DispatchOrder::s_mode;
    const auto saved_on = DispatchOrder::s_on;
    const auto set_mode = [](int mode) {
      DispatchOrder::s_mode = mode;
      DispatchOrder::s_on = mode == 1;
    };
    // Each lane: its word of s[8:11] + 1, to s[12:15].
    std::vector<u32> add{EncodeVop2(0x1a, 20, InlineU32(2), 0),
                         EncodeMubuf0(0x0c), EncodeMubuf1(1, 2, 20),
                         EncodeVop2(0x25, 1, InlineU32(1), 1),
                         EncodeMubuf0(0x1c), EncodeMubuf1(1, 3, 20)};
    AppendEnd(&add);
    // Each lane stores lane + s9 to texel lane + s8 of the image s[0:7].
    std::vector<u32> tile{EncodeVop2(0x25, 21, 8, 0), EncodeVop1(0x01, 22, InlineU32(0)),
                          EncodeVop2(0x25, 1, 9, 0),
                          EncodeMimg0(0x08, 1), EncodeMimg1(1, 21)};
    AppendEnd(&tile);
    // Each lane: texel lane + s8 of that image, to s[12:15].
    std::vector<u32> texel{EncodeVop2(0x25, 21, 8, 0), EncodeVop1(0x01, 22, InlineU32(0)),
                           EncodeVop2(0x1a, 20, InlineU32(2), 0),
                           EncodeMimg0(0x00, 1), EncodeMimg1(1, 21), 0xbf8c3f70u,
                           EncodeMubuf0(0x1c), EncodeMubuf1(1, 3, 20)};
    AppendEnd(&texel);
    for (const auto *shader : {&add, &tile, &texel}) {
      ShaderMapUserData(reinterpret_cast<uint64_t>(shader->data()),
                        {.type = Prospero::ShaderBinaryType::kCs,
                         .code_size_bytes = static_cast<u32>(shader->size() * sizeof(u32))});
    }
    EnsureRuntimeContext();
    RenderContext context(m_runtime_context);
    context.InitializeGpu(nullptr);
    void *mapped = reinterpret_cast<void *>(base);
    int64_t direct = -1;
    Require(name, "allocation",
            LibKernel::Memory::KernelAllocateDirectMemory(
                0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
                LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x3, 0x10, direct, 0x10000) == 0,
            "guest allocation failed");
    std::memset(mapped, 0, size);
    const auto words_of = [&](u32 slot) { return reinterpret_cast<u32 *>(base + slot * block); };
    std::fill_n(words_of(known_arguments), 3, 1u);
    std::fill_n(words_of(1), lanes, 10u);
    std::fill_n(words_of(2), lanes, 0xffffffffu);
    LibKernel::Memory::InstallGpuResources(&context);
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
      auto &cache = context.GetBufferCache();
      auto &shaders = processor.GetShCtx();
      for (u32 sgpr = 0; sgpr < 16; ++sgpr) shaders.SetCsUserSgpr(sgpr, 0);
      const auto use = [&](const std::vector<u32> &shader) {
        shaders.SetCsShader({.data_addr = reinterpret_cast<uint64_t>(shader.data()),
                             .num_thread_x = lanes, .num_thread_y = 1, .num_thread_z = 1,
                             .wave_size = 32, .user_sgpr = 16});
      };
      const auto set_buffer = [&](u32 sgpr, u32 slot) {
        ShaderBufferResource buffer{};
        buffer.UpdateAddress48(base + slot * block);
        buffer.fields[2] = lanes * 4u;
        buffer.fields[3] = DstSel(4, 5, 6, 7) |
                           (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u) | 3u << 28u;
        for (u32 i = 0; i < 4; ++i) shaders.SetCsUserSgpr(sgpr + i, buffer.fields[i]);
      };
      const auto set_image = [&] {
        constexpr uint64_t address = base + image_block * block;
        const ShaderTextureResource image{{static_cast<u32>(address >> 8u),
            (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 20u) | (3u << 30u), // 64 x 1
            15u, DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::TileMode::kLinear) << 20u) |
                     (static_cast<u32>(Prospero::ImageType::kColor2D) << 28u),
            0, 0x00700000u, 0, 0}};
        for (u32 i = 0; i < 8; ++i) shaders.SetCsUserSgpr(i, image.fields[i]);
      };
      constexpr u32 mode = 0x41u | 1u << Pm4::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT;
      const auto packets = [&](std::span<const u32> list) {
        Pm4Execution execution;
        Require(name, "packets", processor.Process(execution, list) == Pm4ProcessResult::Complete,
                "a command list was not finished");
      };
      // With a slot for the counts they come from there.
      const auto dispatch = [&](u32 counts) {
        if (counts == 0) {
          packets(std::array<u32, 5>{KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, mode});
          return;
        }
        const auto address = base + counts * block;
        packets(std::array<u32, 4>{KYTY_PM4(4, Pm4::IT_DISPATCH_INDIRECT, 0), static_cast<u32>(address),
                                   static_cast<u32>(address >> 32u), mode});
      };
      const auto adds = [&](u32 from, u32 to, u32 counts = 0) {
        use(add);
        set_buffer(8, from);
        set_buffer(12, to);
        dispatch(counts);
      };
      const auto tiles = [&](u32 first, u32 value, u32 counts = 0) {
        use(tile);
        set_image();
        shaders.SetCsUserSgpr(8, first);
        shaders.SetCsUserSgpr(9, value);
        dispatch(counts);
      };
      const auto texels = [&](u32 first, u32 to) {
        use(texel);
        set_image();
        shaders.SetCsUserSgpr(8, first);
        set_buffer(12, to);
        dispatch(0);
      };
      const auto orders = [&] { // As the game does where it needs an order.
        packets(std::array<u32, 8>{KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), 0, 0, 0, 0, 0, 0, 0});
      };
      const auto sync_me = [&] { packets(std::array<u32, 2>{KYTY_PM4(2, Pm4::IT_PFP_SYNC_ME, 0), 0}); };
      auto &overlaps = PerfDiag::GetStats().compute_overlaps;
      const auto expect = [&](const char *what, uint64_t expected, auto &&work) {
        orders();
        // So that the first one has nothing to overlap with, and CountWork makes no submission among the few of work.
        (void)cache.StampGpuWrites();
        context.GetCommandScheduler().Finish();
        const auto before = overlaps.load();
        work();
        const auto found = overlaps.load() - before;
        orders();
        Require(name, what, found == expected, std::to_string(found) + " dispatches overlapped instead of " +
                                                   std::to_string(expected) + " with KYTY_DISPATCH_ORDER=" +
                                                   std::to_string(DispatchOrder::s_mode));
      };
      const auto check = [&](const char *what, u32 slot, auto &&expected) {
        // From a copy: what this thread has waited for is submitted right behind each later write to it
        // (CommandScheduler::SubmitRecorded), and then nothing overlaps any more, whatever the order.
        std::array<u32, lanes> words{};
        cache.CopyBuffer(base + result * block, base + slot * block, sizeof(words), false, false);
        cache.ReadMemory(base + result * block, sizeof(words));
        LibKernel::Memory::TryReadBacking(base + result * block, words.data(), sizeof(words));
        for (u32 lane = 0; lane < lanes; ++lane) {
          Require(name, what, words[lane] == expected(lane),
                  "word " + std::to_string(lane) + " is " + std::to_string(words[lane]) + " instead of " +
                      std::to_string(expected(lane)) + " with KYTY_DISPATCH_ORDER=" +
                      std::to_string(DispatchOrder::s_mode));
        }
      };
      const auto check_all = [&](const char *what, u32 slot, u32 expected) {
        check(what, slot, [&](u32) { return expected; });
      };
      // Pipelines, buffers and the image, so that nothing but the dispatches is recorded later.
      for (const auto counts : {0u, known_arguments}) {
        for (u32 slot = 3; slot < slots; ++slot) adds(1, slot, counts);
        adds(0, arguments, counts);
        adds(1, result, counts);
        orders();
        tiles(0, 0, counts);
        orders();
        texels(0, 3);
        orders();
      }
      context.GetCommandScheduler().Finish();

      for (const int order : {0, 1, 2}) {
        set_mode(order);
        const bool on = order == 1;
        const u32 value = 100u * static_cast<u32>(order + 1);
        DispatchOrder::g_pairs.clear();
        // Tiles of one image that two dispatches share out.
        expect("tiles behind PFP_SYNC_ME", on ? 3 : 0, [&] {
          tiles(0, value, known_arguments);
          sync_me();
          tiles(32, value + 50, known_arguments);
          sync_me();
          tiles(0, value, known_arguments);
          sync_me();
          tiles(32, value + 50, known_arguments);
        });
        texels(0, 3);
        texels(32, 4);
        check("first tiles", 3, [&](u32 lane) { return value + lane; });
        check("second tiles", 4, [&](u32 lane) { return value + 50 + lane; });
        expect("direct tiles behind PFP_SYNC_ME", on ? 1 : 0, [&] {
          tiles(0, value);
          sync_me();
          tiles(32, value);
        });
        expect("tiles behind an indirect dispatch", on ? 1 : 0, [&] {
          tiles(0, value, known_arguments);
          tiles(32, value);
        });
        expect("tiles that the game orders", 0, [&] {
          tiles(0, value, known_arguments);
          orders();
          tiles(32, value, known_arguments);
        });
        expect("tiles behind both", 0, [&] {
          tiles(0, value, known_arguments);
          orders();
          sync_me();
          tiles(32, value, known_arguments);
        });
        if (order == 2) {
          u32 tiles_listed = 0, behind_indirect = 0;
          for (const auto &[pair, times] : DispatchOrder::g_pairs) {
            if (pair.meets != DispatchOrder::ImagesWritten) continue;
            Require(name, "listed tiles", pair.overlaps && pair.kept == PerfDiag::SoftOrder::None &&
                                              pair.before == pair.after && pair.before != 0,
                    "a pair of tiles is listed as one that stays apart, or without its shader");
            (pair.sync_me ? tiles_listed : behind_indirect) += times;
          }
          // Each later one of the four with each before it, and one.
          Require(name, "list", tiles_listed == 7 && behind_indirect == 1,
                  std::to_string(tiles_listed) + " pairs behind PFP_SYNC_ME and " + std::to_string(behind_indirect) +
                      " behind an indirect dispatch are listed");
          DispatchOrder::g_pairs.clear();
        }

        // What depends on the dispatch before, which the guest does not order.
        expect("bytes behind PFP_SYNC_ME", 0, [&] {
          adds(1, 5);
          sync_me();
          adds(5, 6);
          sync_me();
          adds(6, 7);
        });
        check_all("bytes behind PFP_SYNC_ME", 7, 13);
        expect("bytes behind an indirect dispatch", 0, [&] {
          adds(7, 8, known_arguments);
          adds(8, 9);
        });
        check_all("bytes behind an indirect dispatch", 9, 15);
        expect("bytes written after the read", 0, [&] {
          adds(9, 10);
          sync_me();
          adds(1, 9);
        });
        check_all("bytes written after the read", 10, 16);
        check_all("bytes that were read before", 9, 11);
        expect("texels behind PFP_SYNC_ME", 0, [&] {
          tiles(0, value + 7, known_arguments);
          sync_me();
          texels(0, 11);
        });
        check("texels behind PFP_SYNC_ME", 11, [&](u32 lane) { return value + 7 + lane; });
        if (order == 2) {
          const auto listed = [&](PerfDiag::SoftOrder kept, u32 meets, bool is_sync_me) {
            return std::ranges::any_of(DispatchOrder::g_pairs, [&](const auto &entry) {
              const auto &pair = entry.first;
              return !pair.overlaps && pair.kept == kept && pair.meets == meets && pair.sync_me == is_sync_me;
            });
          };
          using enum PerfDiag::SoftOrder;
          Require(name, "list of dependences",
                  listed(Bytes, DispatchOrder::BytesReadAfter, true) &&
                      listed(Bytes, DispatchOrder::BytesReadAfter, false) &&
                      listed(Bytes, DispatchOrder::BytesWrittenAfter, true) &&
                      listed(Images, DispatchOrder::ImagesReadAfter, true),
                  "a pair that depends is missing or listed as one that would overlap");
          DispatchOrder::Print(stdout, 1.0);
          Require(name, "printed list", DispatchOrder::g_pairs.empty(), "the list does not begin anew");
        }

        // Counts of an indirect dispatch. What was there before would let it do nothing.
        for (const auto writer : {0u, known_arguments}) {
          adds(2, arguments);
          orders();
          adds(1, 5);
          expect("counts written just before", 0, [&] {
            adds(0, arguments, writer);
            if (writer == 0) sync_me();
            adds(5, 6, arguments);
          });
          check_all("counts written just before", 6, 12);
          expect("counts written just after", 0, [&] {
            adds(6, 7, arguments);
            if (writer != 0) sync_me();
            adds(2, arguments);
          });
          check_all("counts written just after", 7, 13);
          adds(1, 6);
          adds(1, 7);
          orders();
        }
        // Nothing in common.
        expect("others behind an indirect dispatch", on ? 2 : 1, [&] {
          adds(1, 5, known_arguments);
          adds(1, 6);
          adds(1, 7);
        });
      }

      // Turned while dispatches are pending, as between two frames.
      for (const bool first : {false, true}) {
        set_mode(3);
        orders();
        DispatchOrder::s_on = first;
        tiles(0, 1000, known_arguments);
        DispatchOrder::s_on = !first;
        sync_me();
        tiles(32, 1000, known_arguments);
        sync_me();
        texels(32, 3);
        check("turned in between", 3, [](u32 lane) { return 1000 + lane; });
      }
      set_mode(0);
      orders();
      context.UnmapMemory(base, size);
      context.GetCommandScheduler().Finish();
    });
    DispatchOrder::s_mode = saved_mode;
    DispatchOrder::s_on = saved_on;
    DispatchOrder::g_pairs.clear();
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
    Require(name, "release",
            LibKernel::Memory::KernelMunmap(base, size) == 0 &&
                LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
            "guest allocation release failed");
    g_front_copies = saved_front_copies;
    std::printf("[gpu]     %-32s ok\n", name);
  }
