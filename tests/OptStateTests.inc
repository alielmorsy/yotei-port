// What a draw keeps from the one before, and what must outdate it: mapped shaders, the pixel
// stage's inputs, the pipeline and the samplers.
void CheckDrawState(VulkanHarness &vulkan) {
  constexpr const char *name = "DrawState";
  // Runs something that has to take a planted wrong value. Check mode must report exactly that one,
  // which then does not count.
  const auto with_planted = [&](auto &&run) {
    const auto result = run();
    return result;
  };
  // v_mov_b32 v0..v3, s0..s3; exp mrt0 v0..v3
  std::vector<u32> pixel{EncodeVop1(0x01, 0, 0), EncodeVop1(0x01, 1, 1),
                         EncodeVop1(0x01, 2, 2), EncodeVop1(0x01, 3, 3),
                         EncodeExp0(0x00, 0xf), EncodeExp1(0, 1, 2, 3), EncodeSopp(0x01)};
  auto other_pixel = pixel;
  other_pixel[3] = EncodeVop1(0x01, 3, 0);
  // v_mov_b32 v0, 0; exp pos0 v0, v0, v0, v0
  const std::vector<u32> vertex{EncodeVop1(0x01, 0, InlineU32(0)), EncodeExp0(0x0c, 0xf),
                                EncodeExp1(0, 0, 0, 0), EncodeSopp(0x01)};
  static ShaderUserData vertex_user_data{};
  const auto address = [](const std::vector<u32> &code) {
    return reinterpret_cast<uint64_t>(code.data());
  };
  const auto map = [&](const std::vector<u32> &code, Prospero::ShaderBinaryType type,
                       ShaderUserData *user_data = nullptr) {
    ShaderMapUserData(address(code),
                      {.type = type, .user_data = user_data,
                       .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  };

  // Mapped shaders. Two programs 64 KiB apart share a place among the known ones.
  std::vector<u32> programs(0x4000 + 1, EncodeSopp(0x01));
  programs[0] = EncodeSopp(0x00);
  const auto map_word = [&](size_t word) {
    ShaderMapUserData(reinterpret_cast<uint64_t>(&programs[word]),
                      {.type = Prospero::ShaderBinaryType::kCs, .code_size_bytes = sizeof(u32)});
  };
  const auto hash = [&](size_t word) {
    HW::ComputeShaderInfo regs{};
    regs.cs_regs.data_addr = reinterpret_cast<uint64_t>(&programs[word]);
    ShaderComputeInputInfo input{};
    return PrepareProgram(regs, input).hash;
  };
  map_word(0);
  map_word(0x4000);
  const auto near_hash = hash(0), far_hash = hash(0x4000);
  Require(name, "known shaders", near_hash != far_hash && hash(0) == near_hash && hash(0) == near_hash,
          "a program was taken for another one");
  programs[0] = EncodeSopp(0x00, 1);
  map_word(0);
  Require(name, "remapped shader", hash(0) != near_hash && hash(0x4000) == far_hash,
          "a program mapped at the address of another one was not seen");

  // Only full-precision custom inputs that the registers enable are interpolated by the shader.
  std::array<ShaderSemantic, 3> semantics{};
  semantics[1].is_custom = semantics[2].is_custom = 1;
  semantics[2].is_f16 = 1;
  ShaderMapUserData(address(other_pixel),
                    {.type = Prospero::ShaderBinaryType::kPs, .input_semantics = semantics.data(),
                     .num_input_semantics = 3,
                     .code_size_bytes = static_cast<u32>(other_pixel.size() * sizeof(u32))});
  const auto custom_inputs = [&](u32 inputs) {
    HW::PixelShaderInfo regs{};
    regs.ps_regs.data_addr = address(other_pixel);
    HW::ShaderRegisters sh{};
    sh.ps_in_control = inputs;
    ShaderPixelInputInfo input{};
    (void)PrepareProgram(regs, sh, std::array<Prospero::ColorComponentMapping, 8>{}, input);
    return input.custom_interpolation_mask;
  };
  Require(name, "custom inputs", custom_inputs(3) == 2 && custom_inputs(1) == 0,
          "the custom inputs do not follow from the semantics and the input count");

  map(pixel, Prospero::ShaderBinaryType::kPs);
  map(other_pixel, Prospero::ShaderBinaryType::kPs);
  map(vertex, Prospero::ShaderBinaryType::kGs, &vertex_user_data);
  RenderContext context(vulkan.RuntimeContext());
  HW::Context registers{};
  HW::UserConfig user_config{};
  HW::Shader shaders{};
  auto &scheduler = context.GetCommandScheduler();
  scheduler.Begin(registers, user_config, shaders);
  auto &cache = context.GetPipelineCache();
  auto &last_pixel = PipelineCacheTestAccess::LastPixel(cache);
  HW::ColorInfo color{};
  color.format = Prospero::ChannelLayout::k8_8_8_8;
  registers.SetColorBase(0, {0x10000});
  registers.SetColorInfo(0, color);
  registers.SetRenderTargetMask(0xf);
  registers.SetShaderMask(0xf);
  registers.SetTargetOutputMode(0, 4);
  registers.SetPsInputEna(2);
  registers.SetPsInputAddr(2);
  registers.SetPsInControl(1);
  registers.SetViewportTransformControl(0x300);
  user_config.SetPrimitiveType(Prospero::PrimitiveType::kTriList);
  shaders.SetEsShaderBase(address(vertex));
  shaders.SetPsShaderBase(address(pixel));
  shaders.SetPsShaderResource2({.user_sgpr = 4});

  // The pipeline.
  const auto pipeline = [&](vk::PrimitiveTopology topology, bool same_registers = false) {
    DrawRenderState state{.topology = topology};
    cache.GetGraphicsPrograms(scheduler.Current(), state);
    return cache.GetGraphicsPipeline(scheduler.Current(), state, {}, same_registers).Wait();
  };
  const auto list = pipeline(vk::PrimitiveTopology::eTriangleList);
  Require(name, "pipeline",
          list != nullptr && pipeline(vk::PrimitiveTopology::eTriangleList) == list &&
              pipeline(vk::PrimitiveTopology::eTriangleStrip) != list &&
              pipeline(vk::PrimitiveTopology::eTriangleList) == list,
          "a draw got the pipeline of another state");
  // With the registers of the last draw only the rest is compared, and all of that.
  auto &kept = PerfDiag::GetStats().pipelines_kept;
  const auto kept_before = kept.load();
  Require(name, "kept pipeline",
          pipeline(vk::PrimitiveTopology::eTriangleList, true) == list && kept == kept_before + 1 &&
              pipeline(vk::PrimitiveTopology::eTriangleStrip, true) != list && kept == kept_before + 1 &&
              pipeline(vk::PrimitiveTopology::eTriangleList, true) == list && kept == kept_before + 1,
          "a draw kept the pipeline of another topology, or did not keep its own");

  // The pixel stage.
  struct Stage {
    uint64_t module = 0;
    std::vector<u32> key, user_data;
    bool kills = false, per_sample = false;
    u32 shader_mask = 0;
    bool operator==(const Stage &) const = default;
  };
  const auto draw = [&] {
    DrawRenderState state{.topology = vk::PrimitiveTopology::eTriangleList};
    cache.GetGraphicsPrograms(scheduler.Current(), state);
    const auto &input = state.ps_input_info;
    Require(name, "pixel stage", state.ps_active && input.stage, "a draw had no pixel stage");
    Stage stage{.module = input.stage.module->id,
                .user_data = input.stage.resources->user_data,
                .kills = input.ps_pixel_kill_enable,
                .per_sample = input.ps_sample_shading,
                .shader_mask = input.target_shader_mask};
    BuildStageStaticKey(input, stage.key);
    return stage;
  };
  const auto first = draw();
  // Shows in the next draw if that takes the inputs of this one.
  last_pixel.info.ps_sample_shading = !first.per_sample;
  shaders.SetPsUserSgpr(1, 77);
  registers.SetStencilClearValue(9);
  auto expected = first;
  expected.per_sample = !first.per_sample;
  expected.user_data[1] = 77;
  Require(name, "same registers", with_planted(draw) == expected,
          "other user data did not reach the shader or its inputs were worked out again");
  last_pixel = {};

  const auto changes = [&](const char *what, auto &&change) {
    const auto before = draw();
    change();
    const auto after = draw();
    last_pixel = {};
    const auto full = draw();
    Require(name, what, full != before, "the change does not show in the pixel stage");
    Require(name, what, after == full, "the pixel stage was kept over the change");
  };
  changes("interpolator", [&] { registers.SetPsInputSettings(0, 0x400); });
  changes("input count", [&] { registers.SetPsInControl(2); });
  changes("system inputs", [&] {
    registers.SetPsInputEna(3);
    registers.SetPsInputAddr(3);
  });
  changes("front face", [&] { registers.SetBarycCntl(0x01000000u); });
  changes("output mode", [&] { registers.SetTargetOutputMode(0, 9); });
  changes("pixel kill", [&] { registers.SetDepthShaderControl({.shader_kill_enable = true}); });
  changes("early depth", [&] { registers.SetDepthShaderControl({.shader_z_behavior = 1}); });
  changes("alpha to mask", [&] { registers.SetAlphaToMaskEnable(true); });
  registers.SetAlphaToMaskEnable(false);
  changes("channel order", [&] {
    color.channel_order = Prospero::ChannelOrder::kReversed;
    registers.SetColorInfo(0, color);
  });
  changes("unbound target", [&] { registers.SetColorBase(0, {0}); });
  changes("bound target", [&] { registers.SetColorBase(0, {0x10000}); });
  constexpr auto source_alpha = static_cast<uint8_t>(Prospero::BlendFactor::kSrcAlpha);
  constexpr auto other_alpha = static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrcAlpha);
  changes("blend", [&] {
    registers.SetBlendControl(0, {.color_srcblend = source_alpha, .color_destblend = other_alpha,
                                  .separate_alpha_blend = false, .enable = true});
  });
  changes("blend bypass", [&] {
    color.blend_bypass = true;
    registers.SetColorInfo(0, color);
  });
  registers.SetBlendControl(0, {});
  changes("integer target", [&] {
    color.channel_type = Prospero::ChannelType::kUInt;
    registers.SetColorInfo(0, color);
  });
  changes("shader mask", [&] { registers.SetShaderMask(0xff); });
  registers.SetTargetOutputMode(1, 9);
  registers.SetColorBase(1, {0x20000});
  registers.SetColorInfo(1, color);
  changes("target mask", [&] { registers.SetRenderTargetMask(0xff); });
  changes("second target", [&] {
    color.channel_type = Prospero::ChannelType::kSInt;
    registers.SetColorInfo(1, color);
  });
  changes("provoking vertex", [&] { registers.SetModeControl({.provoking_vtx_last = true}); });
  changes("rectangle list", [&] {
    user_config.SetPrimitiveType(Prospero::PrimitiveType::kRectList);
  });
  user_config.SetPrimitiveType(Prospero::PrimitiveType::kTriList);
  changes("float mode", [&] { shaders.SetPsShaderResource1({.float_mode = 0x40}); });
  changes("user data count", [&] { shaders.SetPsShaderResource2({.user_sgpr = 5}); });
  changes("shader address", [&] { shaders.SetPsShaderBase(address(other_pixel)); });
  changes("shader mapped again", [&] {
    other_pixel[3] = EncodeVop1(0x01, 3, 1);
    map(other_pixel, Prospero::ShaderBinaryType::kPs);
  });

  // The samplers.
  ShaderModule module;
  module.id = 1;
  module.info.stage = ShaderType::Pixel;
  module.info.info.samplers.emplace_back();
  ShaderRecompiler::IR::ResourceSnapshot snapshot;
  auto &value = snapshot.samplers.emplace_back();
  value.dword_count = 4;
  const ShaderStageRuntime runtime{&module, &snapshot};
  PreparedBindings bindings;
  const auto sampler = [&](bool planted) {
    if (planted) bindings.samplers[0] = nullptr;
    context.GetRenderExecutor().PrepareBindings(runtime, bindings);
    Require(name, "sampler count", bindings.samplers.size() == 1, "a sampler is missing or left over");
    return bindings.samplers[0];
  };
  const auto wrapping = sampler(false);
  Require(name, "same sampler", wrapping != nullptr && with_planted([&] { return sampler(true); }) == nullptr,
          "an unchanged sampler was looked up again");
  value.dwords[0] = 1; // Mirrored in x.
  const auto mirrored = sampler(true);
  Require(name, "sampler words", mirrored != nullptr && mirrored != wrapping,
          "a changed S# kept its sampler");
  module.id = 2;
  Require(name, "sampler module", sampler(true) == mirrored, "another module kept the samplers");
  scheduler.Finish();
  std::printf("[gpu]     %-32s ok\n", name);
}

// The depth bias of a D32 target in both modes of the guest, against the depth it gives, and what the
// probes for wrong shadows count.
void CheckDepthBias(VulkanHarness &vulkan) {
  constexpr const char *name = "DepthBias";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x400000;
  constexpr uint64_t color_at = base + 0x100000, depth_at = base + 0x200000;
  constexpr u32 side = 128;
  Config::Load({.printf_direction = Config::LogDirection::Silent});
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);

  // A triangle over the whole target at z 0.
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
  static const std::vector<u32> pixel{EncodeVop1(0x01, 0, 0), EncodeVop1(0x01, 1, 1),
                                      EncodeVop1(0x01, 2, 2), EncodeVop1(0x01, 3, 3),
                                      EncodeExp0(0x00, 0xf),  EncodeExp1(0, 1, 2, 3),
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
  auto &graphics = vulkan.RuntimeContext();
  const bool control = graphics.depth_bias_control_enabled;
  {
    RenderContext context(graphics);
    HW::Context registers{};
    HW::UserConfig user_config{};
    HW::Shader shaders{};
    auto &scheduler = context.GetCommandScheduler();
    scheduler.Begin(registers, user_config, shaders);
    context.MapMemory(base, size);
    auto &executor = context.GetRenderExecutor();
    registers.SetViewportTransformControl(0x300);
    registers.SetViewportScaleOffset(0, side / 2, side / 2, side / 2, side / 2, 1, 0.25f);
    registers.SetViewportZMax(0, 1);
    registers.SetScreenScissor(0, 0, side, side);
    registers.SetWindowScissor(0, 0, side, side, false);
    registers.SetGenericScissor(0, 0, side, side, false);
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
    registers.SetColorAttrib2(0, {.height = side - 1, .width = side - 1});
    registers.SetColorAttrib3(0, {.tile_mode = Prospero::TileMode::kRenderTarget, .dimension = 1,
                                  .metadata_pipe_aligned = true});
    HW::DepthRenderTarget depth_target{};
    depth_target.z_info.format = Prospero::DepthFormat::kZ32F;
    depth_target.z_info.texture_compatibility = Prospero::TextureCompatiblePlaneCompression::kEnable;
    depth_target.z_info.z_compare_base = Prospero::ZCompareBase::kZMax;
    depth_target.z_read_base_addr = depth_target.z_write_base_addr = depth_at;
    depth_target.size.x_max = depth_target.size.y_max = side - 1;
    depth_target.size.valid = true;
    registers.SetDepthRenderTarget(depth_target);
    registers.SetDepthControl({.z_enable = true, .z_write_enable = true,
                               .zfunc = static_cast<uint8_t>(vk::CompareOp::eAlways)});
    registers.SetModeControl({.poly_offset_front_enable = true, .poly_offset_back_enable = true});
    user_config.SetPrimitiveType(Prospero::PrimitiveType::kTriList);
    shaders.SetEsShaderBase(vertex_address);
    shaders.SetPsShaderBase(pixel_address);
    shaders.SetPsShaderResource2({.user_sgpr = 4});
    const auto draw = [&] {
      (void)RenderExecutorTestAccess::DrawAuto(executor, scheduler.Current(),
                                               {.vertex_count = 3, .instance_count = 1});
    };
    // The step at depth 0.25, which is 2^-2: 2^(-2 + bits) for a float bias, 2^bits for a fixed-point one.
    const auto adds = [&](const char *what, bool is_float, int bits, float factor, float expected) {
      registers.SetPolyOffset({.neg_num_db_bits = static_cast<int8_t>(bits), .db_is_float_fmt = is_float,
                               .front_offset = factor, .back_offset = factor});
      draw();
      RenderDepthInfo depth{};
      RenderExecutorTestAccess::ResolveRenderDepthTarget(executor, scheduler.Current(), depth);
      RenderExecutorTestAccess::ResetBindings(executor);
      const auto texel = vulkan.ReadCachedTexel(name, context, depth.image_id, {side / 2, side / 2, 0});
      const auto added = std::bit_cast<float>(texel.front()) - 0.25f;
      Require(name, what, std::abs(added - expected) <= std::abs(expected) / 16.0f,
              fmt::format("the bias added {:g}, not {:g}", added, expected));
    };
    adds("float", true, -23, 1024.0f, 0x1p-15f);
    adds("float of other bits", true, -20, 128.0f, 0x1p-15f);
    if (control) {
      // The factor of the first case: then only the representation changes.
      adds("fixed-point 24 bits", false, -24, 1024.0f, 0x1p-14f);
      adds("float after fixed-point", true, -23, 1024.0f, 0x1p-15f);
      adds("fixed-point 16 bits", false, -16, 8.0f, 0x1p-13f);
      adds("negative fixed-point", false, -24, -1024.0f, -0x1p-14f);
    }
    // Without the extension the factor counts steps of the target's own format.
    graphics.depth_bias_control_enabled = false;
    adds("fixed-point without the extension", false, -24, 1024.0f, 0x1p-15f);
    graphics.depth_bias_control_enabled = control;

    using Counts = std::array<uint64_t, 4>;
    const uint64_t kinds = control ? 5 : 3;
    Require(name, "kinds", RenderExecutorTestAccess::ShadowCounts(executor) == Counts{kinds, 0, 0, 0},
            "the kinds of depth bias were not counted once each");
    user_config.SetPrimitiveType(Prospero::PrimitiveType::kPatch);
    draw();
    registers.SetRenderTargetMask(0);
    draw();
    Require(name, "tessellation", RenderExecutorTestAccess::ShadowCounts(executor) == Counts{kinds, 2, 1, 0},
            "dropped tessellation draws were not counted, or not those into depth alone");
    context.UnmapMemory(base, size);
    scheduler.Finish();
  }
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
  std::printf("[gpu]     %-32s ok\n", name);
}
