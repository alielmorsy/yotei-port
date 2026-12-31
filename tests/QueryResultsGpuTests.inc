// Occlusion queries whose counters the card writes (gpuBackend.queriesOnCard). A dispatch right behind a query copies
// the counters, so what it stores is what a shader of the game would see.
void CheckQueriesOnCard(VulkanHarness &vulkan) {
  constexpr const char *name = "QueriesOnCard";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x400000;
  constexpr uint64_t vertex_at = base + 0x1000, output = base + 0x10000, slots = base + 0x20000;
  constexpr uint64_t depth_at = base + 0x100000, depth_size = 0x100000;
  constexpr u32 width = 1024, height = 128, hidden = 200, words = 4;
  constexpr uint64_t slot_size = OCCLUSION_QUERY_DBS * 16;
  constexpr uint64_t all = uint64_t{width} * height, seen = uint64_t{width - hidden} * height;
  auto &graphics = vulkan.RuntimeContext();
  const bool enabled = std::exchange(graphics.occlusion_queries_enabled, true);
  const bool precise = std::exchange(graphics.occlusion_query_precise_enabled, vulkan.CountsSamplesExactly());
  RenderContext context(graphics);
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  LibKernel::Memory::InstallGpuResources(&context);
  // Copies a word from s[8:11] to s[4:7].
  std::vector<u32> copy{EncodeVop1(0x01, 0, InlineU32(0)), EncodeMubuf0(0x0cu, 0, false, false),
                        EncodeMubuf1(1, 2, 0), EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
  AppendEnd(&copy);
  std::memcpy(mapped, copy.data(), copy.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(copy.size() * sizeof(u32))});
  // A triangle over the whole target, at depth 0.
  std::vector<u32> vertex;
  AppendVMovLiteral(&vertex, 1, 0xbf800000u);
  AppendVMovLiteral(&vertex, 2, 0x40400000u);
  vertex.push_back(EncodeVopc(0xc2, InlineU32(1), 5));
  vertex.push_back(EncodeVop2(0x01, 3, Vgpr(1), 2));
  vertex.push_back(EncodeVopc(0xc2, InlineU32(2), 5));
  vertex.push_back(EncodeVop2(0x01, 4, Vgpr(1), 2));
  AppendVMovU32(&vertex, 0, 0);
  AppendVMovLiteral(&vertex, 6, 0x3f800000u);
  vertex.push_back(EncodeExp0(0x0c, 0xf));
  vertex.push_back(EncodeExp1(3, 4, 0, 6));
  AppendEnd(&vertex);
  std::memcpy(reinterpret_cast<void *>(vertex_at), vertex.data(), vertex.size() * sizeof(u32));
  static ShaderUserData vertex_user_data{};
  ShaderMapUserData(vertex_at, {.type = Prospero::ShaderBinaryType::kGs, .user_data = &vertex_user_data,
                                .code_size_bytes = static_cast<u32>(vertex.size() * sizeof(u32))});
  // The same in every texel, so its layout does not matter.
  std::fill_n(reinterpret_cast<float *>(depth_at), depth_size / sizeof(float), 1.0f);

  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.MapMemory(base, size);
    auto &scheduler = context.GetCommandScheduler();
    auto &executor = context.GetRenderExecutor();
    auto &cache = context.GetBufferCache();
    auto &registers = processor.GetCtx();
    auto &shaders = processor.GetShCtx();
    Require(name, "option", context.GetQueryResults().Enabled(), "the queries are not on the card");

    registers.SetViewportTransformControl(0x300);
    registers.SetViewportScaleOffset(0, width / 2, width / 2, height / 2, height / 2, 1, 0);
    registers.SetViewportZMax(0, 1);
    registers.SetScreenScissor(0, 0, width, height);
    registers.SetWindowScissor(0, 0, width, height, false);
    registers.SetGenericScissor(0, 0, width, height, false);
    registers.SetTargetOutputMode(0, 0);
    HW::DepthRenderTarget depth_target{};
    depth_target.z_info.format = Prospero::DepthFormat::kZ32F;
    depth_target.z_read_base_addr = depth_target.z_write_base_addr = depth_at;
    depth_target.size.x_max = width - 1;
    depth_target.size.y_max = height - 1;
    depth_target.size.valid = true;
    processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriList);
    shaders.SetEsShaderBase(vertex_at);

    const auto draw = [&](bool tests, vk::CompareOp compare, bool writes) {
      registers.SetDepthRenderTarget(tests ? depth_target : HW::DepthRenderTarget{});
      registers.SetDepthControl({.z_enable = tests, .z_write_enable = writes, .zfunc = static_cast<uint8_t>(compare)});
      (void)RenderExecutorTestAccess::DrawAuto(executor, scheduler.Current(),
                                               {.vertex_count = 3, .instance_count = 1});
    };
    const auto partly_hidden = [&] { draw(true, vk::CompareOp::eLess, false); };
    const auto without_target = [&] { draw(false, vk::CompareOp::eAlways, false); };
    // As the game does it: zeros into the results, then the two dumps.
    const auto query = [&](u32 slot, auto &&draws) {
      const std::array<u32, slot_size / sizeof(u32)> zeros{};
      const auto address = slots + slot * slot_size;
      processor.WriteData(address, zeros.data(), static_cast<u32>(zeros.size()), 0x40000200u);
      processor.TriggerEvent(0x39u, 1u, address);
      draws();
      processor.TriggerEvent(0x39u, 1u, address + 8u);
    };
    const auto dispatch = [&](uint64_t from, uint64_t to) {
      const u32 format = DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u) | 3u << 28u;
      const std::array<u32, 8> data{static_cast<u32>(to),   static_cast<u32>(to >> 32u),   4u, format,
                                    static_cast<u32>(from), static_cast<u32>(from >> 32u), 4u, format};
      shaders.SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1, .num_thread_z = 1,
                           .wave_size = 64, .user_sgpr = 12});
      for (u32 i = 0; i < data.size(); ++i) shaders.SetCsUserSgpr(4u + i, data[i]);
      executor.DispatchDirect(scheduler.Current(), 1, 1, 1, 0x41u, false);
    };
    // Both counters of DB 0, as a shader sees them now.
    u32 copies = 0;
    const auto look = [&](u32 slot) {
      for (u32 word = 0; word < words; ++word) {
        dispatch(slots + slot * slot_size + word * sizeof(u32), output + (copies * words + word) * sizeof(u32));
      }
      return copies++;
    };

    // What hides a part of the others: depth 0 in the first columns.
    registers.SetGenericScissor(0, 0, hidden, height, false);
    draw(true, vk::CompareOp::eAlways, true);
    registers.SetGenericScissor(0, 0, width, height, false);
    // Makes the buffers and pipelines; the second round is as in the game.
    std::vector<std::pair<u32, uint64_t>> expected;
    for (u32 round = 0; round < 3; ++round) {
      const auto tick = scheduler.CurrentTick();
      query(0, partly_hidden);
      query(1, without_target);
      expected.emplace_back(look(0), seen);
      expected.emplace_back(look(1), all);
      // The same slot again in the same frame, with more draws, and with none.
      query(0, [&] {
        partly_hidden();
        without_target();
        partly_hidden();
      });
      expected.emplace_back(look(0), 2 * seen + all);
      query(0, [] {});
      expected.emplace_back(look(0), 0);
      Require(name, "no wait", round == 0 || scheduler.CurrentTick() == tick,
              "a query submitted the work recorded so far, as only a wait for the card does");
      scheduler.Finish();
    }
    // Outside a query nothing is drawn without a target.
    without_target();
    Require(name, "no target", scheduler.Current().OpenPass() == 0, "a draw without a target was recorded");

    cache.ReadMemory(output, copies * words * sizeof(u32));
    for (const auto &[at, samples] : expected) {
      std::array<uint64_t, 2> counters{};
      LibKernel::Memory::TryReadBacking(output + at * words * sizeof(u32), counters.data(), sizeof(counters));
      const bool ready = (counters[0] & counters[1] & OCCLUSION_QUERY_READY) != 0;
      const auto counted = counters[1] - counters[0];
      Require(name, "samples", ready && (vulkan.CountsSamplesExactly() ? counted == samples
                                                                      : (counted == 0) == (samples == 0)),
              "copy " + std::to_string(at) + ": expected " + std::to_string(samples) + ", got " +
                  std::to_string(counted) + (ready ? "" : ", not ready"));
    }

    // The CPU gets the same, and so does SET_PREDICATION: slot 0 is of the query without draws.
    cache.ReadMemory(slots, 2 * slot_size);
    std::array<uint64_t, 4 * OCCLUSION_QUERY_DBS> results{};
    LibKernel::Memory::TryReadBacking(slots, results.data(), sizeof(results));
    std::array<uint64_t, 2> sums{};
    for (u32 db = 0; db < 2 * OCCLUSION_QUERY_DBS; ++db) {
      Require(name, "ready", (results[2 * db] & results[2 * db + 1] & OCCLUSION_QUERY_READY) != 0,
              "a counter has no valid bit");
      sums[db / OCCLUSION_QUERY_DBS] += results[2 * db + 1] - results[2 * db];
    }
    Require(name, "for the CPU", sums[0] == 0 && sums[1] != 0, "the CPU got other counters");
    for (const u32 slot : {0u, 1u}) {
      processor.SetPredication(1, 1, 0, reinterpret_cast<const void *>(slots + slot * slot_size));
      Require(name, "predication", processor.ShouldSkipPredicatedPackets() == (slot == 0),
              "SET_PREDICATION chose by another result");
    }
    processor.SetPredication(0, 0, 0, nullptr);
    context.UnmapMemory(base, size);
    scheduler.Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  graphics.occlusion_queries_enabled = enabled;
  graphics.occlusion_query_precise_enabled = precise;
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
  std::printf("[gpu]     %-32s ok\n", name);
}
