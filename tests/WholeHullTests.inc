// Whole hull shaders (kHs): each part does what the half does, and what cannot be told apart is refused
// with a reason and with its code in the log.
void CheckWholeHullPrograms() {
  using namespace ShaderRecompiler;
  constexpr const char *name = "WholeHullPrograms";
  const auto programs = MakeHullPrograms(5.0f);
  const auto analyze = [](const std::vector<u32> &local, const std::vector<u32> &control) {
    ShaderTessellationInputInfo tess{.input_control_points = 4, .output_control_points = 4,
                                     .domain = 2, .partitioning = 0, .output_topology = 2};
    AnalyzeTessellationPrograms(local, control, tess, 32);
    return tess;
  };
  const auto split = analyze(programs.local, programs.control);
  Require(name, "layout of the halves", split.ls_stride == 16 && split.hs_stride == 16,
          "the test's own halves have another layout");
  const auto ls = CompileTessellationStage(name, programs.local, ShaderType::Local, split);
  const auto hs = CompileTessellationStage(name, programs.control, ShaderType::TessellationControl, split);
  for (const auto &whole : programs.whole) {
    const auto tess = analyze(whole, whole);
    Require(name, "layout", tess.ls_stride == split.ls_stride && tess.hs_stride == split.hs_stride &&
                                tess.patch_base == split.patch_base && tess.patch_size == split.patch_size,
            "a whole hull shader gave another layout than its halves");
    const auto local = CompileTessellationStage(name, whole, ShaderType::Local, tess);
    const auto control = CompileTessellationStage(name, whole, ShaderType::TessellationControl, tess);
    Require(name, "accesses", local.addresses == ls.addresses && control.addresses == hs.addresses,
            "a part of a whole hull shader reads or writes other places than the half");
    Require(name, "parts", local.assembly.find("OpControlBarrier") == std::string::npos &&
                               control.assembly.find("VertexIndex") == std::string::npos,
            "one part has something of the other");
  }
  const auto refusal = [&](const std::vector<u32> &code) {
    const auto failed = Common::FailedCheck([&] { (void)analyze(code, code); });
    return failed ? failed->text : std::string{};
  };
  Require(name, "passed register", refusal(programs.passes_register).find("reads v4") != std::string::npos,
          "a register of the LS was read as if it held something: " + refusal(programs.passes_register));
  std::vector<u32> no_lds{EncodeVop1(0x01, 10, Vgpr(5)), EncodeMubuf0(0x1c), EncodeMubuf1(10, 2, 1, 2)};
  AppendEnd(&no_lds);
  Require(name, "no LDS", refusal(no_lds).find("stores nothing in LDS") != std::string::npos,
          "a program without LDS was taken: " + refusal(no_lds));
  std::vector<u32> no_border{EncodeVop2(0x0b, 16, InlineU32(16), 3), EncodeDs0(0x0e, 1u << 8u),
                             EncodeDs1Ex(0, 4, 4, 16), EncodeDs0(0x37, 1u << 8u), EncodeDs1(10, 0, 16)};
  AppendEnd(&no_border);
  Require(name, "no border", refusal(no_border).find("no border") != std::string::npos,
          "a program without a border was taken: " + refusal(no_border));
  std::printf("[host]    %-32s ok\n", name);
}

void CheckWholeHullRefusalLog(VulkanHarness &vulkan) {
  constexpr const char *name = "WholeHullRefusalLog";
  static const auto programs = MakeHullPrograms(5.0f);
  static const std::vector<u32> evaluation{EncodeExp0(0x0c, 0xf), EncodeExp1(5, 6, 5, 6), EncodeSopp(0x01)};
  static ShaderUserData user_data{};
  const auto map = [](const std::vector<u32> &code, Prospero::ShaderBinaryType type) {
    ShaderMapUserData(reinterpret_cast<uint64_t>(code.data()),
                      {.type = type, .user_data = &user_data,
                       .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  };
  map(programs.whole[0], Prospero::ShaderBinaryType::kHs);
  map(programs.passes_register, Prospero::ShaderBinaryType::kHs);
  map(programs.local, Prospero::ShaderBinaryType::kHsFront);
  map(evaluation, Prospero::ShaderBinaryType::kGs);
  const auto refused = reinterpret_cast<uint64_t>(programs.passes_register.data());
  ShaderNoteHeader(refused, "sh=148:0,149:0");

  const auto path = std::filesystem::temp_directory_path() /
                    fmt::format("kyty_whole_hull_{}.txt", static_cast<const void *>(&vulkan));
  Config::Load({.printf_direction = Config::LogDirection::File, .printf_output_file = path});
  Log::Initialize();
  std::array<TessDropReason, 5> drops{};
  {
    RenderContext context(vulkan.RuntimeContext(), {}, false);
    HW::Context registers{};
    HW::UserConfig user_config{};
    HW::Shader shaders{};
    auto &scheduler = context.GetCommandScheduler();
    scheduler.Begin(registers, user_config, shaders);
    user_config.SetPrimitiveType(Prospero::PrimitiveType::kPatch);
    registers.SetShaderStages(0x0060210du); // LS+HS+TES, wave32
    registers.SetLsHsConfig(0x00010401u);   // Four control points in and out.
    registers.SetTfParam(0x42u);
    shaders.SetEsShaderBase(reinterpret_cast<uint64_t>(evaluation.data()));
    shaders.SetHsShaderBase(0);
    const auto draw = [&](const std::vector<u32> &code) {
      shaders.SetLsShaderBase(reinterpret_cast<uint64_t>(code.data()));
      DrawRenderState state{};
      context.GetPipelineCache().GetGraphicsPrograms(scheduler.Current(), state);
      return state.tess_drop;
    };
    drops = {draw(programs.whole[0]), draw(programs.passes_register), draw(programs.passes_register),
             draw(programs.local), draw(programs.whole[0])};
    scheduler.Finish();
  }
  Config::Load({.printf_direction = Config::LogDirection::Silent});
  Log::Initialize();
  Require(name, "drops",
          drops == std::array{TessDropReason::None, TessDropReason::Layout, TessDropReason::Layout,
                              TessDropReason::MissingShader, TessDropReason::None},
          "a whole hull shader without an HS address was dropped, or a refused one was not");
  std::ifstream file(path);
  std::string line, code;
  u32 refusals = 0, states = 0, headers = 0;
  const auto &words = programs.passes_register;
  const auto hash = XXH3_64bits(words.data(), words.size() * sizeof(u32));
  while (std::getline(file, line)) {
    refusals += line.starts_with("TESS_DROP: reason=layout") && line.find("reads v4") != std::string::npos;
    states += line.starts_with("TESS_DROP_STATE: stages=0x60210d ls_hs_config=0x10401");
    headers += line.find(fmt::format("type=3 hash=0x{:016x}", hash)) != std::string::npos &&
               line.find("sh=148:0,149:0") != std::string::npos;
    const auto prefix = fmt::format("REFUSED_CODE {:016x} ", hash);
    if (line.starts_with(prefix)) code += line.substr(line.find(": ") + 2, 512);
  }
  file.close();
  std::error_code ignored;
  std::filesystem::remove(path, ignored);
  std::vector<u32> logged;
  for (size_t i = 0; i + 8 <= code.size(); i += 8) {
    logged.push_back(static_cast<u32>(std::stoul(code.substr(i, 8), nullptr, 16)));
  }
  Require(name, "log", refusals == 1 && states == 2 && headers == 1,
          fmt::format("the refusal was not told once: {} {} {}", refusals, states, headers));
  Require(name, "code", logged == words, "the logged code is not that of the shader");
  std::printf("[gpu]     %-32s ok\n", name);
}
