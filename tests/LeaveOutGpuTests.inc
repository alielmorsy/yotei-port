// Draws left out while their pipeline is built (--auto-pause-on-compile), and those that must wait.
void CheckLeftOutDraws(VulkanHarness &vulkan) {
  constexpr const char *name = "LeftOutDraws";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x400000;
  constexpr uint64_t color_at = base + 0x100000, depth_at = base + 0x200000, htile_at = base + 0x300000;
  constexpr u32 width = 1024, height = 128, object = 9;
  // This suite checks the strict (pre-KYTY_ASYNC_SKIP_NONPAUSING) wait reasons.
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  _putenv_s("KYTY_ASYNC_SKIP_NONPAUSING", "0");
#else
  setenv("KYTY_ASYNC_SKIP_NONPAUSING", "0", 1);
#endif
  Config::Load({.auto_pause_on_compile = true, .printf_direction = Config::LogDirection::Silent});
  Common::GuestPause::Initialize();
  Require(name, "option", Common::GuestPause::Automatic() && Common::GuestPause::LeavesOutDraws(),
          "the option does not turn it on");

  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  constexpr uint64_t records_at = base, indices_at = base + 0x10000;
  *reinterpret_cast<vk::DrawIndexedIndirectCommand *>(records_at) = vk::DrawIndexedIndirectCommand{object, 1, 0, 0, 0};
  for (u32 i = 0; i < object; ++i) reinterpret_cast<u32 *>(indices_at)[i] = i;

  // A triangle over the whole target; later vertices are all at one corner.
  static const auto vertex = [] {
    std::vector<u32> code;
    AppendVMovLiteral(&code, 1, 0xbf800000u);
    AppendVMovLiteral(&code, 2, 0x40400000u);
    code.push_back(EncodeVopc(0xc2, InlineU32(1), 5));
    code.push_back(EncodeVop2(0x01, 3, Vgpr(1), 2));
    code.push_back(EncodeVopc(0xc2, InlineU32(2), 5));
    code.push_back(EncodeVop2(0x01, 4, Vgpr(1), 2));
    AppendVMovU32(&code, 0, 0);
    AppendVMovLiteral(&code, 6, 0x3f800000u);
    code.push_back(EncodeExp0(0x0c, 0xf));
    code.push_back(EncodeExp1(3, 4, 0, 6));
    AppendEnd(&code);
    return code;
  }();
  // Exports s[0:3]. The second one does so by another way.
  static const std::vector<u32> pixel{EncodeVop1(0x01, 0, 0), EncodeVop1(0x01, 1, 1),
                                      EncodeVop1(0x01, 2, 2), EncodeVop1(0x01, 3, 3),
                                      EncodeExp0(0x00, 0xf),  EncodeExp1(0, 1, 2, 3),
                                      EncodeSopp(0x01)};
  static const std::vector<u32> other_pixel{EncodeVop1(0x01, 4, 0), EncodeVop1(0x01, 5, 1),
                                            EncodeVop1(0x01, 6, 2), EncodeVop1(0x01, 7, 3),
                                            EncodeExp0(0x00, 0xf),  EncodeExp1(4, 5, 6, 7),
                                            EncodeSopp(0x01)};
  static ShaderUserData vertex_user_data{};
  const auto map = [](const std::vector<u32> &code, Prospero::ShaderBinaryType type,
                      ShaderUserData *user_data = nullptr) {
    ShaderMapUserData(reinterpret_cast<uint64_t>(code.data()),
                      {.type = type, .user_data = user_data,
                       .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
    return reinterpret_cast<uint64_t>(code.data());
  };
  const auto vertex_address = map(vertex, Prospero::ShaderBinaryType::kGs, &vertex_user_data);
  const auto pixel_address = map(pixel, Prospero::ShaderBinaryType::kPs);
  const auto other_address = map(other_pixel, Prospero::ShaderBinaryType::kPs);

  const auto store = std::filesystem::temp_directory_path() /
                     fmt::format("kyty_awaited_{}", std::chrono::steady_clock::now().time_since_epoch().count()) /
                     "TEST00000.shaders";
  const auto awaited_file = store.parent_path() / "TEST00000.shaders.awaited";
  {
    RenderContext context(vulkan.RuntimeContext(), store);
    HW::Context registers{};
    HW::UserConfig user_config{};
    HW::Shader shaders{};
    auto &scheduler = context.GetCommandScheduler();
    scheduler.Begin(registers, user_config, shaders);
    context.MapMemory(base, size);
    auto &cache = context.GetTextureCache();
    auto &executor = context.GetRenderExecutor();
    auto &stats = executor.GetLeaveOutStats();

    registers.SetViewportTransformControl(0x300);
    registers.SetViewportScaleOffset(0, width / 2, width / 2, height / 2, height / 2, 1, 0);
    registers.SetViewportZMax(0, 1);
    const auto scissor = [&](u32 left, u32 right, u32 bottom) {
      registers.SetGenericScissor(static_cast<int>(left), 0, static_cast<int>(right),
                                  static_cast<int>(bottom), false);
    };
    registers.SetScreenScissor(0, 0, width, height);
    registers.SetWindowScissor(0, 0, width, height, false);
    scissor(0, width, height);
    registers.SetRenderTargetMask(0xf);
    registers.SetShaderMask(0xf);
    registers.SetTargetOutputMode(0, 4);
    registers.SetPsInputEna(2);
    registers.SetPsInputAddr(2);
    registers.SetPsInControl(1);
    registers.SetColorBase(0, {.addr = color_at});
    registers.SetColorInfo(0, {.format = Prospero::ChannelLayout::k8_8_8_8,
                               .channel_type = Prospero::ChannelType::kUNorm,
                               .channel_order = Prospero::ChannelOrder::kStandard});
    registers.SetColorAttrib2(0, {.height = height - 1, .width = width - 1});
    registers.SetColorAttrib3(0, {.tile_mode = Prospero::TileMode::kRenderTarget, .dimension = 1,
                                  .metadata_pipe_aligned = true});
    HW::DepthRenderTarget depth_target{};
    depth_target.z_info.format = Prospero::DepthFormat::kZ32F;
    depth_target.z_info.texture_compatibility = Prospero::TextureCompatiblePlaneCompression::kEnable;
    depth_target.z_info.htile_acceleration = true;
    depth_target.z_info.z_compare_base = Prospero::ZCompareBase::kZMax;
    depth_target.z_read_base_addr = depth_target.z_write_base_addr = depth_at;
    depth_target.htile_data_base_addr = htile_at;
    depth_target.size.x_max = width - 1;
    depth_target.size.y_max = height - 1;
    depth_target.size.valid = true;
    registers.SetDepthRenderTarget(depth_target);
    registers.SetDepthClearValue(0.25f);
    const HW::DepthControl usual_depth{.z_enable = true, .z_write_enable = true,
                                       .zfunc = static_cast<uint8_t>(vk::CompareOp::eLessOrEqual)};
    registers.SetDepthControl(usual_depth);
    user_config.SetPrimitiveType(Prospero::PrimitiveType::kTriList);
    shaders.SetEsShaderBase(vertex_address);
    shaders.SetPsShaderResource2({.user_sgpr = 4});

    constexpr u32 red = 0xff0000ffu, green = 0xff00ff00u, blue = 0xffff0000u;
    bool indirect = false;
    const auto draw = [&](uint64_t shader, u32 color, u32 vertices = object) {
      shaders.SetPsShaderBase(shader);
      for (u32 i = 0; i < 4; ++i) {
        shaders.SetPsUserSgpr(i, (color >> (8 * i) & 0xffu) != 0 ? 0x3f800000u : 0u);
      }
      if (indirect) {
        (void)RenderExecutorTestAccess::DrawIndex(
            executor, scheduler.Current(),
            {.index_count = vertices, .index_addr = reinterpret_cast<const void *>(indices_at),
             .index_type_and_size = 1, .indirect = {records_at, 1, sizeof(vk::DrawIndexedIndirectCommand)}});
        return;
      }
      (void)RenderExecutorTestAccess::DrawAuto(executor, scheduler.Current(),
                                               {.vertex_count = vertices, .instance_count = 1});
    };
    draw(other_address, green, 3); // Makes the images.
    RenderColorInfo color{};
    RenderDepthInfo depth{};
    RenderExecutorTestAccess::ResolveRenderColorTarget(executor, scheduler.Current(), color, 0);
    RenderExecutorTestAccess::ResolveRenderDepthTarget(executor, scheduler.Current(), depth);
    RenderExecutorTestAccess::ResetBindings(executor);
    const auto clear_depth = [&] {
      Require(name, "HTile clear", cache.ClearMeta(htile_at, depth.desc.info.metadata.range.size),
              "the depth target has no HTile");
    };
    const auto shows = [&](ImageId id, auto &&expected) {
      const auto texels = vulkan.ReadCachedTexel(name, context, id, {}, {width, height, 1});
      for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
          if (texels[y * width + x] != expected(x)) return false;
        }
      }
      return true;
    };
    const auto all = [](u32 value) { return [value](u32) { return value; }; };
    const auto frame = [&] {
      executor.EndFrame();
      clear_depth();
      draw(other_address, green, 3);
    };
    const auto wait_built = [&]() -> PipelineCache::Pipeline & {
      auto &pipeline = PipelineCacheTestAccess::LastPipeline(context.GetPipelineCache());
      pipeline.Wait();
      return pipeline;
    };
    // As if the last draw's pipeline had just been asked for. Returns the finished one.
    const auto hold = [&](PipelineCache::Pipeline &pipeline, uint64_t words = 1000) {
      scheduler.Finish(); // Nothing recorded still binds it.
      const auto built = pipeline.pipeline;
      pipeline.Publish(nullptr);
      pipeline.awaited = pipeline.left_out = false;
      pipeline.words = words;
      stats = {};
      return built;
    };

    draw(pixel_address, red);
    auto &late = wait_built();
    for (u32 i = 0; i < 9; ++i) frame();

    // Left out: the target keeps the earlier draw, the pass and its depth clear are as if it had run,
    // and so is what the next draw relies on, here another scissor.
    executor.EndFrame();
    clear_depth();
    const auto built = hold(late);
    draw(pixel_address, red);
    Require(name, "left out", stats.draws_left_out == 1 && stats.pipelines[0] == 1 && !late.awaited,
            "a draw into the scene waited for its pipeline");
    Require(name, "clear", !cache.IsMetaCleared(htile_at, 0) && shows(color.image_id, all(green)) &&
                shows(depth.image_id, all(0x3e800000u)),
            "a left-out draw changed the color, or its pass did not clear the depth");
    draw(other_address, green, 3);
    scissor(0, width - 200, height);
    draw(pixel_address, red);
    draw(other_address, blue);
    draw(pixel_address, red);
    scissor(0, width, height);
    Require(name, "next draw", stats.draws_left_out == 3 && stats.pipelines[0] == 1 &&
                shows(color.image_id, [&](u32 x) { return x < width - 200 ? blue : green; }) &&
                shows(depth.image_id, all(0u)),
            "a left-out draw was drawn with another pipeline or spoiled the state of the next one");
    late.Publish(built);
    draw(pixel_address, red);
    Require(name, "after the build", stats.draws_left_out == 3 && shows(color.image_id, all(red)),
            "the first draw after the build did not use the pipeline");

    // A pass that is cut in the middle, once by each way, against one that is not: its second draw
    // passes the depth test only where the first one was, and the HTile clear comes before both.
    {
      const auto saved = std::exchange(g_submit_in_pass, 1);
      const auto split = [&](u32 way) {
        draw(pixel_address, red);
        executor.EndFrame();
        clear_depth();
        scheduler.Finish();
        const auto tick = scheduler.CurrentTick();
        scissor(0, width - 200, height);
        scheduler.CountWork();
        draw(other_address, green, 3);
        const auto pass = scheduler.Current().OpenPass();
        Require(name, "cut pass, first half", pass != 0 && scheduler.CurrentTick() == tick,
                "the first draw left no open pass");
        if (way == 1) {
          for (u32 work = 0; work < 100 && scheduler.CurrentTick() == tick; ++work) scheduler.CountWork();
        } else if (way == 2) {
          scheduler.SubmitRecorded();
        }
        Require(name, "cut pass", scheduler.CurrentTick() == tick + (way != 0 ? 1 : 0),
                "the pass was not cut as intended");
        scissor(0, width, height);
        registers.SetDepthControl({.z_enable = true, .z_write_enable = true,
                                   .zfunc = static_cast<uint8_t>(vk::CompareOp::eEqual)});
        draw(other_address, blue, 3);
        registers.SetDepthControl(usual_depth);
        Require(name, "cut pass, second half",
                scheduler.Current().OpenPass() != 0 && (way != 0) == (scheduler.Current().OpenPass() != pass),
                "the second draw did not go on in the pass, or not in one of its own after the cut");
        return std::pair{vulkan.ReadCachedTexel(name, context, color.image_id, {}, {width, height, 1}),
                         vulkan.ReadCachedTexel(name, context, depth.image_id, {}, {width, height, 1})};
      };
      const auto whole = split(0);
      const auto expect = [&](const auto &texels, u32 inside, u32 outside) {
        for (u32 at = 0; at < width * height; ++at)
          if (texels[at] != (at % width < width - 200 ? inside : outside)) return false;
        return true;
      };
      Require(name, "whole pass", expect(whole.first, blue, red) && expect(whole.second, 0u, 0x3e800000u),
              "the scene does not show the clear, the first draw and the depth test");
      for (u32 round = 0; round < 20; ++round) {
        Require(name, "cut pass, contents", split(1 + round % 2) == whole,
                "a cut pass lost or repeated its clear, or its second half did not see the first");
      }
      g_submit_in_pass = saved;
    }

    // Two render passes in a row (pass 1 long): submitBetweenPasses submits at the pass change,
    // never inside the open pass, respects the per-frame cap, and keeps order, labels and pixels.
    {
      constexpr uint64_t color2_at = base + 0x180000;
      const auto saved_in_pass = std::exchange(g_submit_in_pass, 0);
      const bool saved_between = g_submit_between_passes;
      const auto saved_cap = CommandScheduler::s_max_pass_change_submits;
      const auto saved_diag = std::exchange(PerfDiag::g_enabled, true);
      auto &perf = PerfDiag::GetStats();
      registers.SetColorBase(0, {.addr = color2_at});
      draw(other_address, green, 3);
      RenderColorInfo color2{};
      RenderExecutorTestAccess::ResolveRenderColorTarget(executor, scheduler.Current(), color2, 0);
      RenderExecutorTestAccess::ResetBindings(executor);
      registers.SetColorBase(0, {.addr = color_at});
      scheduler.Finish();
      const auto run_two_passes = [&](bool enabled) {
        g_submit_between_passes = enabled;
        CommandScheduler::s_max_pass_change_submits = 12;
        scheduler.EndTrialFrame();
        registers.SetColorBase(0, {.addr = color_at});
        draw(other_address, green, 3);
        registers.SetColorBase(0, {.addr = color2_at});
        draw(other_address, green, 3);
        registers.SetColorBase(0, {.addr = color_at});
        clear_depth();
        scheduler.Finish();
        const auto tick = scheduler.CurrentTick();
        const auto count_before = perf.submits_between_passes.load();
        std::vector<u32> label_order;
        // Long pass 1 (20 draws on color_at), including mid-pass DepthControl change: never cuts.
        for (u32 i = 0; i < 20; ++i) {
          if (i == 10) {
            registers.SetDepthControl({.z_enable = true, .z_write_enable = true,
                                       .zfunc = static_cast<uint8_t>(vk::CompareOp::eEqual)});
          }
          const bool changed = executor.ChangesPass(scheduler.Current());
          Require(name, "open pass unchanged", i == 0 || !changed,
                  "ChangesPass fired inside an open pass");
          scheduler.CountWork(0, changed);
          draw(other_address, i < 10 ? red : blue, 3);
        }
        registers.SetDepthControl(usual_depth);
        Require(name, "no cut inside pass", scheduler.CurrentTick() == tick && scheduler.Current().OpenPass() != 0,
                "pass 1 was cut while still open");
        scheduler.DeferPriorityOperation([&] { label_order.push_back(1); });
        // Pass 2 on color2_at: pass changes, so CountWork submits only when enabled.
        registers.SetColorBase(0, {.addr = color2_at});
        const bool changed = executor.ChangesPass(scheduler.Current());
        Require(name, "pass change detected", changed, "ChangesPass missed the switch to color2");
        scheduler.CountWork(0, changed);
        Require(name, "submit at pass change",
                scheduler.CurrentTick() == tick + (enabled ? 1u : 0u) &&
                    perf.submits_between_passes.load() == count_before + (enabled ? 1u : 0u) &&
                    (!enabled || scheduler.Current().OpenPass() == 0),
                "pass-change submission count or tick did not match setting");
        draw(other_address, blue, 3);
        scheduler.DeferPriorityOperation([&] { label_order.push_back(2); });
        scheduler.Finish();
        scheduler.DrainPriorityOperations();
        Require(name, "pass-change label order",
                label_order.size() == 2 && label_order[0] == 1 && label_order[1] == 2,
                "deferred labels ran out of order across pass-change submission");
        return std::pair{vulkan.ReadCachedTexel(name, context, color.image_id, {}, {width, height, 1}),
                         vulkan.ReadCachedTexel(name, context, color2.image_id, {}, {width, height, 1})};
      };
      const auto ref = run_two_passes(false);
      const auto cut = run_two_passes(true);
      Require(name, "two passes contents", cut == ref,
              "submitting between passes changed the rendered pixels");
      // Per-frame cap limits extra pass-change submissions until EndTrialFrame resets it.
      g_submit_between_passes = true;
      CommandScheduler::s_max_pass_change_submits = 2;
      scheduler.EndTrialFrame();
      scheduler.Finish();
      const auto cap_before = perf.submits_between_passes.load();
      for (u32 pass_idx = 0; pass_idx < 4; ++pass_idx) {
        registers.SetColorBase(0, {.addr = (pass_idx & 1u) == 0 ? color_at : color2_at});
        const bool changed = executor.ChangesPass(scheduler.Current());
        scheduler.CountWork(0, changed);
        draw(other_address, (pass_idx & 1u) == 0 ? red : blue, 3);
        for (u32 d = 1; d < 18; ++d) {
          scheduler.CountWork(0, false);
          draw(other_address, (pass_idx & 1u) == 0 ? red : blue, 3);
        }
      }
      Require(name, "pass-change frame cap", perf.submits_between_passes.load() == cap_before + 2u,
              "pass-change submissions exceeded the per-frame cap");
      registers.SetColorBase(0, {.addr = color_at});
      CommandScheduler::s_max_pass_change_submits = saved_cap;
      g_submit_between_passes = saved_between;
      g_submit_in_pass = saved_in_pass;
      PerfDiag::g_enabled = saved_diag;
      scheduler.EndTrialFrame();
      scheduler.Finish();
    }

    // Draws that wait. The build ends on another thread, as only that lets the draw go on.
    const auto waits = [&](const char *what, LeaveOut::Wait reason, u32 vertices, uint64_t words,
                           bool visible, auto &&change) {
      frame();
      change();
      draw(pixel_address, red, vertices);
      auto &pipeline = wait_built();
      const auto handle = hold(pipeline, words);
      std::jthread build([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        pipeline.Publish(handle);
      });
      draw(pixel_address, blue, vertices);
      scheduler.Finish();
      Require(name, what, stats.draws_left_out == 0 && pipeline.awaited &&
                  stats.pipelines[static_cast<size_t>(reason)] == 1,
              "a draw that must wait for its pipeline was left out, or for another reason");
      if (visible) {
        const auto texel = vulkan.ReadCachedTexel(name, context, color.image_id).front();
        Require(name, what, texel == blue, "a draw that waited for its pipeline is missing");
      }
      registers.SetDepthControl(usual_depth);
      registers.SetRenderTargetMask(0xf);
      registers.SetRenderControl({});
      scissor(0, width, height);
      user_config.SetPrimitiveType(Prospero::PrimitiveType::kTriList);
      indirect = false;
    };
    using LeaveOut::Wait;
    const auto compare = [&](bool test, bool write, vk::CompareOp op) {
      registers.SetDepthControl({.z_enable = test, .z_write_enable = write,
                                 .zfunc = static_cast<uint8_t>(op)});
    };
    waits("large", Wait::Size, object, Common::GuestPause::LeftOutDrawWords() + 1, true, [] {});
    waits("unknown size", Wait::Size, object, 0, true, [] {});
    waits("few vertices", Wait::FewVertices, 3, 1000, true, [] {});
    waits("no depth test", Wait::NoDepthTest, object, 1000, true,
          [&] { compare(false, false, vk::CompareOp::eAlways); });
    waits("depth clear", Wait::NoDepthTest, object, 1000, false,
          [&] { registers.SetRenderControl({.depth_clear_enable = true}); });
    waits("depth from an earlier pass", Wait::EarlierDepth, object, 1000, true,
          [&] { compare(true, true, vk::CompareOp::eEqual); });
    waits("opaque without depth", Wait::EarlierDepth, object, 1000, true,
          [&] { compare(true, false, vk::CompareOp::eLessOrEqual); });
    waits("depth only", Wait::DepthOnly, object, 1000, false,
          [&] { registers.SetRenderTargetMask(0); });
    waits("same depth after a depth pass", Wait::EarlierDepth, object, 1000, true, [&] {
      compare(true, true, vk::CompareOp::eGreaterOrEqual);
      registers.SetRenderTargetMask(0);
      draw(pixel_address, red);
      registers.SetRenderTargetMask(0xf);
    });
    waits("indirect", Wait::FewVertices, object, 1000, true, [&] { indirect = true; });
    waits("tile", Wait::PartOfTarget, object, 1000, true, [&] { scissor(0, width / 2, height); });
    waits("no clear", Wait::NotEveryFrame, object, 1000, true, [&] { executor.EndFrame(); });
    waits("new target", Wait::NotEveryFrame, object, 1000, true, [&] {
      for (u32 i = 0; i < 40; ++i) executor.EndFrame();
      clear_depth();
    });
    for (u32 i = 0; i < 9; ++i) frame();
    if (auto &queries = context.GetOcclusionQueries(); queries.Enabled()) {
      alignas(16) static uint64_t counters[32]{};
      const auto address = reinterpret_cast<uint64_t>(counters);
      waits("occlusion query", Wait::Query, object, 1000, true, [&] { queries.Dump(address); });
      queries.Dump(address + 8);
      queries.Publish();
    }

    // A pipeline whose draws were left out can be waited for after all.
    frame();
    draw(pixel_address, red);
    auto &both = wait_built();
    const auto handle = hold(both);
    draw(pixel_address, blue);
    std::jthread build([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      both.Publish(handle);
    });
    draw(pixel_address, blue, 3);
    Require(name, "left out, then waited for", stats.draws_left_out == 1 && both.awaited &&
                shows(color.image_id, all(blue)),
            "a draw that must wait did not wait for a pipeline whose other draws are left out");
    build.join();

    // Nor are they left out for ever.
    frame();
    draw(pixel_address, red);
    auto &slow = wait_built();
    const auto slow_handle = hold(slow);
    for (u32 i = 0; i < LeaveOut::MaxFrames; ++i) {
      draw(pixel_address, red);
      frame();
    }
    Require(name, "left out for long", stats.draws_left_out == LeaveOut::MaxFrames && !slow.awaited,
            "a draw waited too early");
    std::jthread slow_build([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      slow.Publish(slow_handle);
    });
    draw(pixel_address, red);
    Require(name, "left out for too long", stats.draws_left_out == LeaveOut::MaxFrames &&
                slow.awaited && stats.pipelines[static_cast<size_t>(Wait::TooLong)] == 1 &&
                shows(color.image_id, all(red)),
            "a draw was left out without end");
    slow_build.join();

    // A wait during which the game is paused is noted for the next starts. A large compile, which only
    // GuestPause sees, brings the pause.
    frame();
    draw(pixel_address, red);
    auto &stalled = wait_built();
    const auto stalled_handle = hold(stalled);
    std::jthread stalled_build([&] {
      const auto compile = Common::GuestPause::BeginCompile(1'000'000);
      while (Common::GuestPause::PausedForNs() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      stalled.Publish(stalled_handle);
      Common::GuestPause::EndCompile(compile);
    });
    draw(pixel_address, blue, 3);
    scheduler.Finish();
    stalled_build.join();

    context.UnmapMemory(base, size);
    scheduler.Finish();
  }
  Common::GuestPause::Shutdown();
  Require(name, "shutdown", !Common::GuestPause::LeavesOutDraws(), "draws are still left out");
  Config::Load({.printf_direction = Config::LogDirection::Silent});
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");

  // The next starts keep the pipelines the game was paused for, though no list of used ones names them.
  Config::Load({.pipelines_on_demand = true, .printf_direction = Config::LogDirection::Silent});
  Require(name, "awaited file", std::filesystem::exists(awaited_file) &&
              std::filesystem::file_size(awaited_file) >= 2 * sizeof(uint64_t),
          "a pause for a pipeline was not noted");
  const auto kept = [&] {
    RenderContext context(vulkan.RuntimeContext(), store, false);
    auto &cache = context.GetPipelineCache();
    PipelineCacheTestAccess::UseDriverCache(cache, store.parent_path() / "TEST00000.bin");
    cache.RunWarmUp();
    return PipelineCacheTestAccess::Pipelines(cache)[0];
  };
  Require(name, "awaited pipelines", kept() != 0, "a start did not keep a pipeline that the game was paused for");
  {
    ScopedEnv off("KYTY_AWAITED_PIPELINES", "0");
    Require(name, "awaited pipelines off", kept() == 0, "a start kept a pipeline that nobody used lately");
  }
  Require(name, "awaited pipelines again", kept() != 0, "a start without the option lost the file");
  std::ofstream(awaited_file, std::ios::binary) << "damaged file!";
  Require(name, "damaged awaited file", kept() == 0, "a damaged file of awaited pipelines was believed");
  Config::Load({.printf_direction = Config::LogDirection::Silent});
  std::error_code error;
  std::filesystem::remove_all(store.parent_path(), error);
  std::printf("[gpu]     %-32s ok\n", name);
}

// A texture that leaves out its two finest levels: the others get the texels that they have in a whole one, and
// stores, maps and unmaps of the bytes left out do not concern it.
void CheckLeftOutLevels(VulkanHarness &vulkan) {
  constexpr const char *name = "LeftOutLevels";
  constexpr uint64_t base = 0x0000000208000000ull, size = 0xc00000;
  constexpr u32 side = 4096, levels = 13;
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
  const auto previous = std::exchange(graphics.skipped_texture_levels, 2u);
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
    desc.info.extent = {side, side, 1};
    desc.info.resources = {levels, 1};
    desc.info.bytes_per_block = 8;
    desc.info.tile_mode = Prospero::TileMode::kStandard64KB;
    desc.info.UpdateSize();
    desc.view_info.format = desc.info.pixel_format;
    desc.view_info.type = vk::ImageViewType::e2D;
    desc.view_info.aspect = vk::ImageAspectFlagBits::eColor;
    desc.view_info.level_count = levels;
    desc.view_info.layer_count = 1;
    desc.view_info.usage = vk::ImageUsageFlagBits::eSampled;
    Require(name, "size", desc.info.data.size <= size && desc.info.first_tail_level < levels,
            "the texture is larger than its memory or has no mip tail");

    const auto find = [&](bool all_levels) {
      auto used = desc;
      used.info.all_levels = all_levels;
      const auto id = cache.FindImage(used);
      Require(name, "view", cache.FindTexture(id, used) != nullptr, "the texture has no view");
      return id;
    };
    // The blocks of these levels, without those below 4 texels.
    const auto read = [&](ImageId id, u32 first, u32 end) {
      std::vector<u32> texels;
      for (u32 level = first; level < end; ++level) {
        const u32 width = side >> level;
        auto part = vulkan.ReadCachedTexel(name, context, id, {}, {width, width, 1}, 0, level);
        texels.insert(texels.end(), part.begin(), part.begin() + (width / 4) * (width / 4) * 2);
      }
      return texels;
    };
    const auto store = [&](uint64_t at, uint64_t bytes, uint64_t block) {
      const std::vector<uint64_t> stored(bytes / sizeof(block), block);
      LibKernel::Memory::WriteBacking(at, stored.data(), bytes);
      Require(name, "store", context.InvalidateMemory(at, bytes), "the texture is not mapped");
    };

    const auto partial = find(false);
    const auto loaded_end = cache.GetImage(partial).LoadedEnd();
    if (cache.GetImage(partial).backing.first_level == 0) {
      std::printf("[gpu]     %-32s skipped: this device gives every level memory\n", name);
    } else {
      const auto is_clean = [&] {
        return TextureCacheTestAccess::Contains(cache, partial) && !cache.GetImage(partial).IsCpuDirty();
      };
      Require(name, "levels", cache.GetImage(partial).backing.first_level == 2 &&
                  loaded_end == base + desc.info.mip_layout[1].offset,
              "other levels than the two finest are left out");
      const auto original = read(partial, 2, 11);

      // The game takes back a part of level 1 and fills both levels anew.
      context.UnmapMemory(loaded_end, 0x10000);
      Require(name, "unmap of a level left out", is_clean(), "the texture went with a level that it does not have");
      context.MapMemory(loaded_end, 0x10000);
      constexpr uint64_t finer = 0x0123456789abcdefull, last = 0xfedcba9876543210ull;
      store(loaded_end, desc.info.data.End() - loaded_end, finer);
      Require(name, "store to the levels left out", is_clean(), "the texture would load again");
      Require(name, "the same texture", find(false) == partial && read(partial, 2, 11) == original,
              "levels that nothing wrote have other texels");

      // The last block of level 2 is the last one it has.
      store(loaded_end - sizeof(last), sizeof(last), last);
      Require(name, "store to the last level loaded", !is_clean(), "the store was missed");
      Require(name, "loaded again", find(false) == partial, "a store made a second texture");
      const auto changed = read(partial, 2, 11);
      size_t differ = 0;
      for (size_t i = 0; i < changed.size(); i += 2) {
        differ += changed[i] != original[i] || changed[i + 1] != original[i + 1];
      }
      Require(name, "texels after the store", differ == 1, "not just the block that was stored changed");

      const auto whole = find(true);
      Require(name, "every level", cache.GetImage(whole).backing.first_level == 0,
              "a use of all levels got the texture without the finest");
      Require(name, "texels of the levels loaded", read(whole, 2, 11) == changed,
              "they differ from those of a whole texture");
      const auto finest = read(whole, 0, 2);
      bool current = true;
      for (size_t i = 0; i < finest.size(); i += 2) {
        current &= finest[i] == static_cast<u32>(finer) && finest[i + 1] == static_cast<u32>(finer >> 32u);
      }
      Require(name, "texels of the finest levels", current, "they are not what guest memory holds now");
      std::printf("[gpu]     %-32s ok\n", name);
    }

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
}
