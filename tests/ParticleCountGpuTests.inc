  // A particle count that the game has as a bound: the shader gets the GPU's own, the word in the table
  // stays the CPU's, and the count arrives in the emitter's slot. In check mode the shader keeps the
  // word, and a count that differs from the GPU's is noticed. The box comes with the count if asked for.
  void CheckParticleCounts() {
    constexpr const char *name = "ParticleCounts";
    constexpr uint64_t base = 0x0000000207b00000ull, size = 0x100000;
    constexpr uint64_t table = base + 0x1000, record = base + 0x40000, output = base + 0x80000;
    constexpr uint64_t alive = record + ParticleCounts::AliveOffset;
    // Loads the capacity and the count at once, as the game's shaders that spawn particles do.
    std::vector<u32> code{
        EncodeSmem0(0x01, 20, 0), EncodeSmem1(0x2c, 125),
        EncodeVop2(0x1a, 20, InlineU32(3), 0),
        EncodeVop1(0x01, 1, 20), EncodeVop1(0x01, 2, 21),
        EncodeMubuf0(0x1d), EncodeMubuf1(1, 3, 20)};
    AppendEnd(&code);
    ShaderMapUserData(reinterpret_cast<uint64_t>(code.data()),
                      {.type = Prospero::ShaderBinaryType::kCs,
                       .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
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
    LibKernel::Memory::InstallGpuResources(&context);
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
      auto &cache = context.GetBufferCache();
      auto &scheduler = context.GetCommandScheduler();
      auto &shaders = processor.GetShCtx();
      const auto write = [&](uint64_t address, u32 value) {
        (void)cache.ObtainBuffer(address, 4, true);
        cache.FillBuffer(address, 4, value, false);
      };
      const auto read = [&](uint64_t address) {
        u32 value = 0;
        cache.ReadMemory(address, sizeof(value));
        LibKernel::Memory::TryReadBacking(address, &value, sizeof(value));
        return value;
      };
      for (u32 sgpr = 0; sgpr < 16; ++sgpr) shaders.SetCsUserSgpr(sgpr, 0);
      shaders.SetCsUserSgpr(0, static_cast<u32>(table));
      shaders.SetCsUserSgpr(1, static_cast<u32>(table >> 32u));
      ShaderBufferResource target{};
      target.UpdateAddress48(output);
      target.fields[2] = 32u * 8u;
      target.fields[3] = DstSel(4, 5, 6, 7) |
                         (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u);
      for (u32 i = 0; i < 4; ++i) shaders.SetCsUserSgpr(12 + i, target.fields[i]);
      shaders.SetCsShader({.data_addr = reinterpret_cast<uint64_t>(code.data()),
                           .num_thread_x = 32, .num_thread_y = 1, .num_thread_z = 1,
                           .wave_size = 32, .user_sgpr = 16});
      const auto dispatch = [&] {
        processor.DispatchDirect(1, 1, 1,
                                 0x41u | 1u << Pm4::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT);
      };
      const auto land = [&] {
        cache.PublishParticleCounts();
        scheduler.Finish();
        scheduler.DrainPriorityOperations();
      };
      auto &stats = ParticleCounts::g_stats;
      ParticleCounts::Start(ParticleCounts::Mode::On);
      auto *slot = ParticleCounts::g_table.load()->Insert(table);
      Require(name, "slot", slot != nullptr, "a new table had no room");
      *reinterpret_cast<u32 *>(table + ParticleCounts::CapacityOffset) = 50;
      dispatch(); // Builds the shader and its buffers.
      Require(name, "without a hand-over", read(output) == 50 && read(output + 4) == 0,
              "a table the host wrote was read wrong");
      for (u32 round = 0; round < 3; ++round) {
        *reinterpret_cast<u32 *>(table + ParticleCounts::CountOffset) = 40 + round;
        write(alive, 30 + round);
        slot->ledger.total = 100 * round + 7;
        slot->Hand(record, 40 + round);
        const auto copied = stats.copied.load(), compared = stats.compared.load();
        dispatch();
        dispatch(); // The next shader of the emitter gets it too, but it is read back once.
        Require(name, "no readback",
                stats.copied.load() == copied + 2 && cache.HasGpuDirtyBytes(alive, 4),
                "the count was read back, or a dispatch did not get it");
        write(alive, 5); // The next write must not reach the dispatches before it.
        Require(name, "the GPU's count", read(output) == 50 && read(output + 4) == 30 + round,
                "the shader did not get the exact count");
        u32 kept = 0;
        LibKernel::Memory::TryReadBacking(table + ParticleCounts::CountOffset, &kept, sizeof(kept));
        Require(name, "the game's word",
                kept == 40 + round && !cache.HasGpuDirtyBytes(table + ParticleCounts::CountOffset, 4),
                "the word in the table changed or counts as written by the GPU");
        land();
        slot->ledger.total += 2; // Spawned since.
        slot->Learn();
        Require(name, "the slot's count",
                stats.compared.load() == compared + 1 && slot->ledger.Bound(1000) == 32 + round,
                "the count did not arrive in the slot");
      }
      // The box beside the count, as it was at the dispatch.
      const auto write_box = [&](u32 first) {
        ParticleCounts::Box box;
        for (u32 i = 0; i < box.size(); ++i) {
          box[i] = first + i;
          write(record + ParticleCounts::BoxOffsets[i], box[i]);
        }
        return box;
      };
      Require(name, "no box", !slot->KnowsBox(), "a box came without being asked for");
      const auto box = write_box(1000);
      const ParticleCounts::Box unknown {};
      slot->Hand(record, 42, &unknown);
      dispatch();
      (void)write_box(2000);
      land();
      slot->Learn();
      Require(name, "the box", slot->KnowsBox() && slot->LastBox() == box,
              "the box of the step did not arrive in the slot");
      // The game reset the word, or it is another emitter's.
      const auto others = stats.other_value.load();
      *reinterpret_cast<u32 *>(table + ParticleCounts::CountOffset) = 9;
      dispatch();
      Require(name, "another value", read(output + 4) == 9 && stats.other_value.load() == others + 1,
              "a word that was not handed over was replaced");
      slot->Clear();
      dispatch();
      Require(name, "no hand-over", read(output + 4) == 9 && stats.other_value.load() == others + 1,
              "a word of an emitter without a hand-over was replaced");
      ParticleCounts::Start(ParticleCounts::Mode::Check);
      slot = ParticleCounts::g_table.load()->Insert(table);
      const auto wrong = stats.card_wrong.load();
      for (const u32 real : {9u, 8u}) {
        write(alive, real);
        slot->Hand(record, 9);
        dispatch();
        Require(name, "check mode", read(output + 4) == 9, "the check changed what the shader gets");
        land();
        Require(name, "compared copies", stats.card_wrong.load() == wrong + (real == 9 ? 0 : 1),
                "a wrong count was not noticed, or a right one was");
      }
      const auto wrong_boxes = stats.card_boxes_wrong.load();
      for (const bool right : {true, false}) {
        auto expected = write_box(3000);
        expected[5] += right ? 0 : 1;
        write(alive, 9);
        slot->Hand(record, 9, &expected);
        dispatch();
        land();
        Require(name, "compared boxes", stats.card_boxes_wrong.load() == wrong_boxes + (right ? 0 : 1),
                "a wrong box was not noticed, or a right one was");
      }
      ParticleCounts::Start(ParticleCounts::Mode::Off);
      context.UnmapMemory(base, size);
      scheduler.Finish();
    });
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
    Require(name, "release",
            LibKernel::Memory::KernelMunmap(base, size) == 0 &&
                LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
            "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
