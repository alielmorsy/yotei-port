// One shader whose registers alone are open, and one whose buffer comes from user data.
void CheckShaderGaps() {
  constexpr const char *name = "ShaderGaps";
  const auto find = [](const std::vector<u32> &code) {
    constexpr std::array<u32, 4> user_data{};
    const ShaderPixelInputInfo pixel{};
    ShaderRecompiler::CompileOptions options{.stage = ShaderType::Pixel, .dump_ir = false, .user_data = user_data};
    options.input_info.pixel = &pixel;
    const auto translated = ShaderRecompiler::TranslateProgram(code, options);
    return FindShaderGaps(translated.program, options.input_info);
  };
  // v_mov_b32 v1, 0; exp mrt0 v1, v1, v1, v1
  const auto full = find({EncodeVop1(0x01, 1, InlineU32(0)), EncodeExp0(0x00, 0xf), EncodeExp1(1, 1, 1, 1),
                          EncodeSopp(0x01)});
  Require(name, "full", full == GapSet(ShaderGap::Registers) && FullWithRegisters(full),
          "a shader without resources has a gap besides its registers");
  // v_mov_b32 v0, 0; buffer_load_dword v1, v0, s[0:3] idxen; exp mrt0 v1, v1, v1, v1
  const auto incomplete = find({EncodeVop1(0x01, 0, InlineU32(0)), EncodeMubuf0(0x0cu, 0, true, false),
                                EncodeMubuf1(1, 0, 0), EncodeExp0(0x00, 0xf), EncodeExp1(1, 1, 1, 1),
                                EncodeSopp(0x01)});
  Require(name, "incomplete",
          incomplete == GapSet(ShaderGap::Registers, ShaderGap::Buffer) && !FullWithRegisters(incomplete),
          "the stride of a buffer in user data is not the one gap");
  std::printf("[cpu]     %-32s ok\n", name);
}

// What a shader list has of a guest shader for one set of registers.
struct ListedRegisters {
  PipelineCacheTestAccess::ModuleInputs inputs; // Of the last record.
  std::map<uint64_t, std::set<uint64_t>> variants; // Push-data windows by HashSpecialization.
  ShaderGaps gaps;

  // Where the window decides nothing, records that differ only in it are one version.
  size_t Versions() const {
    if ((gaps & GapSet(ShaderGap::OtherStages, ShaderGap::NotAnalysed)).none()) return variants.size();
    size_t versions = 0;
    for (const auto &[specialization, windows] : variants) versions += windows.size();
    return versions;
  }
};

// Translated as PipelineCache::RebuildModule does it, but for the default profile: no gap depends on it.
std::optional<ShaderRecompiler::CompileOptions> ListedOptions(const PipelineCacheTestAccess::ModuleInputs &inputs) {
  static constexpr std::array<u32, 40> user_data{};
  if (inputs.code.empty() || inputs.user_data_count > user_data.size()) return {};
  ShaderRecompiler::CompileOptions options{.stage = inputs.stage,
                                           .shader_hash = inputs.hash,
                                           .dump_ir = false,
                                           .user_data = std::span(user_data).first(inputs.user_data_count),
                                           .back_code = inputs.back_code};
  if (inputs.stage == ShaderType::Pixel) {
    options.wave_size = inputs.pixel.wave_size;
    options.input_info.pixel = &inputs.pixel;
  } else if (inputs.stage == ShaderType::Compute) {
    options.wave_size = inputs.compute.wave_size;
    options.input_info.compute = &inputs.compute;
  } else {
    const bool mesh = inputs.stage == ShaderType::Mesh;
    options.wave_size = mesh ? inputs.vertex.mesh.wave_size : inputs.vertex.wave_size;
    options.user_data_base = mesh || inputs.stage == ShaderType::TessellationControl ? 0 : 8;
    options.input_info.vertex = &inputs.vertex;
  }
  return options;
}

ShaderGaps FindListedGaps(const PipelineCacheTestAccess::ModuleInputs &inputs) {
  auto gaps = GapSet(ShaderGap::Registers, ShaderGap::NotAnalysed);
  const auto listed = ListedOptions(inputs);
  if (!listed) return gaps;
  const auto &options = *listed;
  (void)Common::FailedCheck([&] {
    const auto source = ShaderRecompiler::PrepareShaderSource(inputs.code, options);
    if (source.unsupported_call_pc != UINT32_MAX || !source.calls.empty()) {
      gaps = GapSet(ShaderGap::Registers, ShaderGap::CalledCode);
      return;
    }
    const auto translated = ShaderRecompiler::TranslateProgram(source.decoded, options);
    const auto &info = translated.program.info;
    // The top bit of the images only marks one that is bound as 2D and 3D.
    const std::array<u32, 3> counts{inputs.resource_counts[0], inputs.resource_counts[1] & ~(1u << 31u),
                                    inputs.resource_counts[2]};
    if (counts != std::array{static_cast<u32>(info.buffers.size()), static_cast<u32>(info.images.size()),
                             static_cast<u32>(info.samplers.size())}) return; // Listed by a build that found others.
    gaps = FindShaderGaps(translated.program, options.input_info);
  });
  return gaps;
}

// Reads one record of a module. The same as IoInputs and InputsIdentity in pipelineSerialization.cpp, which
// nothing else can use. Gives the registers, or nothing for a record that does not read right.
std::optional<std::vector<u32>> ReadListedInputs(std::span<const uint8_t> record,
                                                 PipelineCacheTestAccess::ModuleInputs &inputs) {
  using ShaderRecompiler::IR::IoAll;
  ShaderRecompiler::IR::Reader reader{.bytes = record};
  IoAll(reader, inputs.id, inputs.stage, inputs.hash, inputs.user_data_count, inputs.code, inputs.back_code,
        inputs.resource_counts, inputs.specialization, inputs.push_data);
  std::vector<u32> registers;
  switch (inputs.stage) {
  case ShaderType::Pixel:
    IoAll(reader, inputs.pixel);
    if (inputs.pixel.input_num > std::size(inputs.pixel.interpolator_settings)) return {};
    BuildStageStaticKey(inputs.pixel, registers);
    registers.insert(registers.end(), {inputs.push_data.begin, inputs.push_data.end});
    break;
  case ShaderType::Compute:
    IoAll(reader, inputs.compute);
    BuildStageStaticKey(inputs.compute, registers);
    break;
  default:
    IoAll(reader, inputs.vertex);
    if (inputs.vertex.resources_num < 0 || inputs.vertex.resources_num > ShaderVertexInputInfo::RES_MAX) return {};
    BuildStageStaticKey(inputs.vertex, registers);
    break;
  }
  if (!reader.ok || !reader.bytes.empty()) return {};
  registers.push_back(inputs.user_data_count);
  for (auto &image : inputs.specialization.images) image.skip_degamma = false; // Older builds set it.
  return registers;
}

// Calls each with the inputs and registers of every module in a shader list, which is only read.
bool ForEachListed(const char *path, const auto &each) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    std::printf("cannot read %s\n", path);
    return false;
  }
  const std::vector<uint8_t> bytes(std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{});
  struct Frame {
    uint32_t compressed_size, raw_size;
    uint64_t checksum;
  };
  constexpr uint8_t module_inputs = 3; // Record::ModuleInputs
  size_t modules = 0, skipped = 0;
  std::vector<uint8_t> raw;
  auto records = std::span(bytes);
  while (records.size() >= sizeof(Frame)) {
    Frame frame;
    std::memcpy(&frame, records.data(), sizeof(frame));
    const auto rest = records.subspan(sizeof(frame));
    if (rest.size() < frame.compressed_size) break;
    const auto packed = rest.first(frame.compressed_size);
    if (XXH3_64bits(packed.data(), packed.size()) != frame.checksum ||
        ZSTD_getFrameContentSize(packed.data(), packed.size()) != frame.raw_size) break;
    raw.resize(frame.raw_size);
    if (ZSTD_decompress(raw.data(), raw.size(), packed.data(), packed.size()) != raw.size()) break;
    records = rest.subspan(packed.size());
    if (raw.empty() || raw[0] != module_inputs) continue;
    modules++;
    PipelineCacheTestAccess::ModuleInputs inputs;
    const auto registers = ReadListedInputs(std::span(raw).subspan(1), inputs);
    if (!registers) {
      skipped++;
      continue;
    }
    each(std::move(inputs), *registers);
  }
  std::printf("%s: %zu records of modules, %zu not readable, %zu damaged bytes at the end\n", path, modules, skipped,
              records.size());
  return true;
}

// Prints what keeps compute shaders of a shader list from running the halves of their waves apart: of one
// shader for each of its variants, or for hash 0 how many shaders each reason keeps.
bool ReportWholeWaves(const char *path, uint64_t hash) {
  std::vector<PipelineCacheTestAccess::ModuleInputs> modules;
  std::set<uint64_t> seen;
  if (!ForEachListed(path, [&](auto &&inputs, const std::vector<u32> &) {
        if (inputs.stage != ShaderType::Compute || inputs.compute.wave_size != 64u) return;
        if (hash != 0 ? inputs.hash != hash : !seen.insert(inputs.hash).second) return;
        modules.push_back(std::move(inputs));
      })) return false;
  std::vector<std::string> reasons(modules.size(), "not compiled");
  Common::ParallelFor(modules.size(), [&](size_t i) {
    const auto options = ListedOptions(modules[i]);
    if (!options) return;
    (void)Common::FailedCheck([&] {
      auto source = ShaderRecompiler::PrepareShaderSource(modules[i].code, *options);
      if (source.unsupported_call_pc != UINT32_MAX || !source.calls.empty()) return;
      const auto compiled = ShaderRecompiler::CompileProgram(
          ShaderRecompiler::TranslateProgram(source.decoded, *options), *options, modules[i].specialization,
          modules[i].push_data);
      reasons[i] = ShaderRecompiler::Spirv::WhyWholeWaves(compiled.program, &modules[i].compute);
      if (reasons[i].empty()) reasons[i] = "none, they run apart";
    });
  });
  std::map<std::string, size_t> counts;
  for (size_t i = 0; i < modules.size(); ++i) {
    // The place in the code differs for each shader.
    const auto &reason = reasons[i];
    counts[hash != 0 || !reason.starts_with("guest code") ? reason : reason.substr(reason.find(": ") + 2)]++;
  }
  for (const auto &[reason, count] : counts) std::printf("  %4zu %s\n", count, reason.c_str());
  return !modules.empty();
}

// Prints which guest shaders of a shader list are full, and what the others lack. Only reads the file.
// False if a shader that counts as full has more than one version.
bool ReportShaderGaps(const char *path) {
  using Shader = std::map<std::vector<u32>, ListedRegisters>; // By registers.
  std::map<std::pair<ShaderType, uint64_t>, Shader> shaders;
  if (!ForEachListed(path, [&](auto &&inputs, const std::vector<u32> &registers) {
        auto &listed = shaders[{inputs.stage, inputs.hash}][registers];
        listed.variants[ShaderRecompiler::IR::HashSpecialization(inputs.specialization)].insert(
            uint64_t{inputs.push_data.begin} << 32u | inputs.push_data.end);
        listed.inputs = std::move(inputs);
      })) return false;

  std::vector<ListedRegisters *> all;
  for (auto &[key, shader] : shaders)
    for (auto &[registers, listed] : shader) all.push_back(&listed);
  Common::ParallelFor(all.size(), [&](size_t i) { all[i]->gaps = FindListedGaps(all[i]->inputs); });

  struct Row {
    ShaderType stage;
    uint64_t hash;
    ShaderGaps gaps; // With any of its registers.
    size_t versions = 0, registers = 0;
  };
  std::vector<Row> rows;
  for (const auto &[key, shader] : shaders) {
    auto &row = rows.emplace_back(Row{.stage = key.first, .hash = key.second});
    row.registers = shader.size();
    for (const auto &[registers, listed] : shader) {
      row.gaps |= listed.gaps;
      row.versions += listed.Versions();
    }
  }

  static constexpr std::array kinds{ShaderType::Compute, ShaderType::Vertex, ShaderType::Pixel};
  const auto print = [&](const char *name, const auto &has) {
    std::array<std::array<size_t, 2>, kinds.size() + 2> counts{}; // Shaders and versions; other, then all.
    for (const auto &row : rows) {
      if (!has(row)) continue;
      const auto kind = static_cast<size_t>(std::ranges::find(kinds, row.stage) - kinds.begin());
      for (const auto column : {kind, kinds.size() + 1}) {
        counts[column][0]++;
        counts[column][1] += row.versions;
      }
    }
    std::printf("%-40s", name);
    for (const auto &[count, versions] : counts) std::printf(" %6zu /%6zu", count, versions);
    std::printf("\n");
  };
  const auto needs_registers = [](const Row &row) { return row.gaps.any() && FullWithRegisters(row.gaps); };
  const auto is_incomplete = [](const Row &row) { return !FullWithRegisters(row.gaps); };
  std::printf("%-40s %14s %14s %14s %14s %14s\n", "shaders / versions", "compute", "vertex", "pixel", "other", "all");
  print("listed", [](const Row &) { return true; });
  print("full from the code alone", [](const Row &row) { return row.gaps.none(); });
  print("full if the registers are known", needs_registers);
  print("  of these with one set of registers", [&](const Row &row) { return needs_registers(row) && row.registers == 1; });
  print("incomplete", is_incomplete);
  print("  of these with one version", [&](const Row &row) { return is_incomplete(row) && row.versions == 1; });
  print("  one version per set of registers",
        [&](const Row &row) { return is_incomplete(row) && row.versions == row.registers; });
  print("  one gap besides the registers", [&](const Row &row) {
    return (row.gaps & ~GapSet(ShaderGap::Registers)).count() == 1;
  });
  std::printf("shaders with each gap, and those with no other besides the registers\n");
  for (size_t i = 0; i < ShaderGaps{}.size(); ++i) {
    const auto gap = static_cast<ShaderGap>(i);
    print(ShaderGapName(gap), [&](const Row &row) { return row.gaps.test(i); });
    if (gap != ShaderGap::Registers)
      print("  alone", [&](const Row &row) { return (row.gaps | GapSet(ShaderGap::Registers)) == GapSet(ShaderGap::Registers, gap); });
  }

  const auto describe = [](const Row &row) {
    std::string text = fmt::format("{} 0x{:016x}: {} versions, {} sets of registers;",
                                   ShaderRecompiler::StageName(row.stage), row.hash, row.versions, row.registers);
    for (size_t i = 0; i < row.gaps.size(); ++i)
      if (row.gaps.test(i)) text += fmt::format(" [{}]", ShaderGapName(static_cast<ShaderGap>(i)));
    return text;
  };
  size_t violations = 0;
  for (const auto &row : rows) {
    if (is_incomplete(row) || row.versions == (row.gaps.none() ? 1u : row.registers)) continue;
    violations++;
    std::printf("VIOLATION: full, but %s\n", describe(row).c_str());
  }
  std::printf("proof check: %zu full shaders have more than one version\n", violations);

  std::ranges::stable_sort(rows, std::greater{}, &Row::versions);
  std::printf("most versions\n");
  for (const auto &row : std::span(rows).first(std::min<size_t>(rows.size(), 20)))
    std::printf("  %s\n", describe(row).c_str());
  return violations == 0;
}

// Translates the modules of a shader list for an NVIDIA card of 32 lanes, checks the SPIR-V, and writes
// a line for each to <folder>/modules.txt: stage, hash, id, words, instructions, blocks, and whether it is
// valid. Also writes the SPIR-V of the hashes that follow. Reads the list only, runs nothing on the card.
// `half_turns` is the setting of that name. `whole` gives an upper bound: threads of 64 lanes, without halves.
bool WriteListedSpirv(const char *path, const std::filesystem::path &folder, const std::set<uint64_t> &hashes,
                      uint32_t half_turns, bool whole, bool amd) {
  static constexpr ShaderProfile Base{.maintenance8 = true, .native_float_min_max = true,
                                      .device_clock_period_ps = 1000000u, .robust_buffer_access = true,
                                      .flushes_f32_denorms = true, .native_f16 = true, .ray_query = true,
                                      .vulkan_memory_model = true, .native_i16 = true};
  auto profile = Base;
  if (amd) { // What vulkanWindow.cpp finds on RDNA cards, as far as it changes the SPIR-V.
    profile.denorm_flush_f32 = profile.robust_image_access = profile.float_controls2 = true;
    profile.demote_to_helper = profile.workgroup_explicit_layout = profile.require_full_subgroups = true;
  }
  std::set<uint64_t> written;
  ShaderRecompiler::Spirv::g_half_turns = half_turns;
  // As in the game.
  if (half_turns == ShaderRecompiler::Spirv::HalfTurnsLeast)
    ShaderRecompiler::Spirv::g_half_turns_words = ShaderRecompiler::Spirv::HalfTurnsWords;
  ShaderRecompiler::IR::g_threads_reconverge = true;
  std::vector<PipelineCacheTestAccess::ModuleInputs> modules;
  if (!ForEachListed(path, [&](auto &&inputs, const std::vector<u32> &) {
        if (!hashes.empty() && !hashes.contains(inputs.hash)) return;
        if (whole && inputs.stage == ShaderType::Compute) inputs.compute.host_subgroup_size = 64u;
        if (amd && inputs.stage == ShaderType::Mesh) inputs.vertex.mesh.host_subgroup_size = 64u;
        modules.push_back(std::move(inputs));
      })) return false;
  std::filesystem::create_directories(folder);
  std::vector<std::string> lines(modules.size());
  std::atomic_size_t failed = 0, invalid = 0;
  // Which ones were in work if the run ends early: begun ones without an end.
  std::mutex progress_mutex;
  std::ofstream progress(folder / "progress.txt");
  const auto note = [&](const char *what, size_t i) {
    const std::scoped_lock lock(progress_mutex);
    progress << fmt::format("{} {} {:016x} {:016x}", what, i, modules[i].hash, modules[i].id) << std::endl;
  };
  Common::ParallelFor(modules.size(), [&](size_t i) {
    const auto &inputs = modules[i];
    note("begin", i);
    const auto name = fmt::format("{} {:016x} {:016x}", ShaderRecompiler::StageName(inputs.stage), inputs.hash, inputs.id);
    auto options = ListedOptions(inputs);
    if (!options) return;
    options->profile = &profile;
    const auto failure = Common::FailedCheck([&] {
      auto source = ShaderRecompiler::PrepareShaderSource(inputs.code, *options);
      if (source.unsupported_call_pc != UINT32_MAX || !source.calls.empty()) {
        lines[i] = name + " calls code of the game";
        return;
      }
      auto spirv = ShaderRecompiler::CompileProgram(ShaderRecompiler::TranslateProgram(source.decoded, *options),
                                                    *options, inputs.specialization, inputs.push_data).spirv;
      OptimizeShaderSpirv(spirv, true); // As the driver gets it.
      size_t instructions = 0, blocks = 0;
      for (size_t at = 5; at < spirv.size(); at += spirv[at] >> spv::WordCountShift) {
        instructions++;
        blocks += (spirv[at] & spv::OpCodeMask) == spv::OpLabel;
      }
      spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
      std::string message;
      tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &, const char *text) {
        if (message.empty()) message = text;
      });
      spvtools::ValidatorOptions rules;
      rules.SetScalarBlockLayout(true);
      rules.SetAllowOffsetTextureOperand(profile.maintenance8);
      const bool valid = tools.Validate(spirv.data(), spirv.size(), rules);
      if (!valid) invalid++;
      lines[i] = fmt::format("{} {} {} {} {}", name, spirv.size(), instructions, blocks, valid ? "ok" : message);
      const bool first = [&] {
        const std::scoped_lock lock(progress_mutex);
        return written.insert(inputs.hash).second;
      }();
      if (!hashes.empty() || (amd && first)) {
        const auto stage = amd ? std::string(ShaderRecompiler::StageName(inputs.stage)) + "_" : std::string();
        std::ofstream(folder / fmt::format("{}{:016x}_{:016x}.spv", stage, inputs.hash, inputs.id), std::ios::binary)
            .write(reinterpret_cast<const char *>(spirv.data()), static_cast<std::streamsize>(spirv.size() * sizeof(u32)));
      }
    });
    if (failure) {
      failed++;
      lines[i] = fmt::format("{} failed {}:{} {}", name, failure->file, failure->line, failure->text);
    }
    note("end", i);
  });
  std::ofstream text(folder / "modules.txt");
  for (const auto &line : lines) text << line << '\n';
  std::printf("%zu modules, %zu failed, %zu not valid\n", modules.size(), failed.load(), invalid.load());
  return failed == 0 && invalid == 0;
}
