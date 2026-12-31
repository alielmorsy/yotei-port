void TestTrinityStackInstruction() {
  namespace D = ShaderRecompiler::Decoder;
  const std::array code{0xdb840008u, 0x01010a09u,
                        0xdb840010u, 0x02010a09u, EncodeSopp(0x01)};
  D::Program decoded;
  D::DecodeProgram(code, decoded);
  const auto& first = decoded.instructions.front();
  Check(first.opcode == D::Opcode::DS_BVH_STACK_PUSH8_POP1_RTN_B32 &&
            first.src_count == 3 && first.offset == 8 && first.dst.reg == 1 &&
            first.src0.reg == 9 && first.src1.reg == 10 && first.src2.reg == 1,
        "Trinity stack operands or capacity were not decoded");
  ShaderComputeInputInfo compute{};
  compute.lds_size_dwords = 1024;
  auto options = MakeCompileOptions(ShaderType::Compute);
  options.input_info.compute = &compute;
  const auto result = RecompileForTest(code, options);
  Check(CountSourceOccurrences(result.ir_dump, " = BvhStack ") == 2 &&
            result.program.info.uses_lds && result.program.info.bvh_stack &&
            !result.program.info.shared_int64_atomics,
        "unused stack results discarded LDS writes or selected 64-bit atomics");
  Check(SpirvInstructionOpcodeCount(result.spirv, 54u) == 2 &&
            SpirvInstructionOpcodeCount(result.spirv, 246u) == 1,
        "Trinity stack calls duplicated the function or unrolled its eight pushes");
  CheckSpirvBinaryValidates(result.spirv);
  compute.lds_storage = true;
  CheckSpirvBinaryValidates(RecompileForTest(code, options).spirv);
  options = MakeCompileOptions(ShaderType::Pixel);
  CheckSpirvBinaryValidates(RecompileForTest(code, options).spirv);
  for (const auto words : {std::array{0xdb860008u, 0x01010a09u},
                           std::array{0xdb840007u, 0x01010a09u},
                           std::array{0xdb840020u, 0x01010a09u},
                           std::array{0xdb840008u, 0x01f90a09u},
                           std::array{0xdb840008u, 0x09010a09u}}) {
    const std::array invalid{words[0], words[1], EncodeSopp(0x01)};
    D::DecodeProgram(invalid, decoded);
    Check(decoded.instructions[0].opcode == D::Opcode::UNSUPPORTED,
          "unsupported stack encoding was silently accepted");
  }
}

void TestTrinityBvhInstruction() {
  namespace D = ShaderRecompiler::Decoder;
  const std::array code{0xf1949f05u, 0x00010000u, 0x0a030201u, 0x0000040du,
      EncodeMubuf0(0x1e, 0, false), EncodeMubuf1(0, 0, 0),
      EncodeMubuf0(0x1e, 16, false), EncodeMubuf1(4, 0, 0),
      EncodeMubuf0(0x1d, 32, false), EncodeMubuf1(8, 0, 0),
      EncodeMubuf0(0x1e, 40, false), EncodeMubuf1(10, 0, 0),
      EncodeMubuf0(0x1d, 56, false), EncodeMubuf1(14, 0, 0), EncodeSopp(0x01)};
  D::Program decoded;
  D::DecodeProgram(code, decoded);
  const auto& inst = decoded.instructions.front();
  Check(inst.opcode == D::Opcode::IMAGE_BVH8_INTERSECT_RAY && inst.word_count == 4 &&
            inst.data_dwords == 10 && inst.image_address_components == 11 &&
            inst.image_nsa_addr[3] == 10 && inst.image_nsa_addr[5] == 12 &&
            inst.image_nsa_addr[6] == 13 && inst.image_nsa_addr[8] == 15 &&
            inst.image_nsa_addr[9] == 4 && inst.src1.reg == 4,
        "Trinity BVH8 grouped ray registers were not decoded");
  const auto result = RecompileForTest(code, MakeCompileOptions(ShaderType::Compute));
  Check(result.program.info.bvh8 && !result.program.info.bvh &&
            result.program.info.uses_dma && result.program.info.images.empty(),
        "Trinity BVH8 did not use its separate raw-memory helper");
  Check(CountSourceOccurrences(result.ir_dump, " = Bvh8Intersect ") == 1,
        "Trinity BVH8 result and ray writes duplicated the intersection");
  CheckSpirvBinaryValidates(result.spirv);
  Check(SpirvInstructionOpcodeCount(result.spirv, 54u) == 5 &&
            SpirvInstructionOpcodeCount(result.spirv, 246u) == 0,
        "Trinity BVH8 should have 5 functions (inlined shared_exponent) and unrolled 4-child boxes");
  Check(SpirvInstructionOpcodeCount(result.spirv, 254u) == 2,
        "a Trinity BVH8 helper besides get_bda_pointer returned its result by value");
  {
    const auto disasm = DisassembleSpirvBinary(result.spirv);
    Check(CountSourceOccurrences(disasm, "OpVectorInsertDynamic") == 0,
          "Trinity BVH8 still emitted OpVectorInsertDynamic");
    Check(CountSourceOccurrences(disasm, "trinity_shared_exponent") == 0,
          "Trinity BVH8 still emitted trinity_shared_exponent helper");
    // Ensure no Trinity helper OpTypeFunction takes a %bool parameter.
    std::unordered_map<std::string, std::string> fn_types;
    std::unordered_map<std::string, std::string> names;
    std::vector<std::pair<std::string, std::string>> fn_decls;
    size_t pos = 0;
    bool in_box_slot = false;
    uint32_t box_slot_psb_loads = 0;
    std::string box_slot_id;
    while (pos < disasm.size()) {
      const auto end = disasm.find('\n', pos);
      auto line = disasm.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      pos = end == std::string::npos ? disasm.size() : end + 1;
      if (line.find("OpName ") != std::string::npos) {
        const auto id_pos = line.find('%');
        const auto sp = line.find(' ', id_pos);
        const auto q1 = line.find('"', sp);
        const auto q2 = line.find('"', q1 + 1);
        if (id_pos != std::string::npos && sp != std::string::npos &&
            q1 != std::string::npos && q2 != std::string::npos) {
          const auto id = line.substr(id_pos, sp - id_pos);
          const auto name = line.substr(q1 + 1, q2 - q1 - 1);
          names.emplace(id, name);
          if (name == "trinity_box_slot") box_slot_id = id;
        }
      }
      if (line.find("= OpTypeFunction ") != std::string::npos) {
        const auto eq = line.find('=');
        const auto id_start = line.find('%');
        const auto id_end = line.find(' ', id_start);
        if (id_start != std::string::npos && id_end < eq) {
          fn_types.emplace(line.substr(id_start, id_end - id_start), line.substr(eq + 2));
        }
      }
      if (line.find("= OpFunction ") != std::string::npos) {
        const auto id_start = line.find('%');
        const auto id_end = line.find(' ', id_start);
        const auto last_sp = line.rfind(' ');
        if (id_start != std::string::npos && id_end != std::string::npos &&
            last_sp != std::string::npos) {
          const auto id = line.substr(id_start, id_end - id_start);
          const auto ty = line.substr(last_sp + 1);
          fn_decls.emplace_back(id, ty);
          if (!box_slot_id.empty() && id == box_slot_id) in_box_slot = true;
        }
      } else if (in_box_slot && line.find("OpFunctionEnd") != std::string::npos) {
        in_box_slot = false;
      } else if (in_box_slot && line.find("= OpLoad ") != std::string::npos) {
        box_slot_psb_loads++;
      }
    }
    for (const auto& [fn_id, ty_id] : fn_decls) {
      const auto nit = names.find(fn_id);
      if (nit == names.end() || !nit->second.starts_with("trinity_")) continue;
      const auto tit = fn_types.find(ty_id);
      Check(tit != fn_types.end(), "missing OpTypeFunction for Trinity helper");
      const auto params_pos = tit->second.find("OpTypeFunction ");
      const auto after_op = params_pos + std::string_view("OpTypeFunction ").size();
      const auto after_ret = tit->second.find(' ', after_op);
      if (after_ret != std::string::npos) {
        const auto params = tit->second.substr(after_ret + 1);
        Check(params.find("%bool") == std::string::npos,
              "Trinity helper OpTypeFunction still has a bool parameter");
      }
    }
    Check(!box_slot_id.empty() && box_slot_psb_loads <= 24u,
          "trinity_box_slot exceeded PhysicalStorageBuffer load budget");
  }
  CheckSpirvBinaryValidates(RecompileForTest(code, MakeCompileOptions(ShaderType::Pixel)).spirv);
  for (const auto words : {std::array{0xf1949f05u, 0x40010000u, 0x0a030201u, 0x0000040du},
                           std::array{0xf1949f05u, 0x0001f700u, 0x0a030201u, 0x0000040du},
                           std::array{0xf1949f05u, 0x00010000u, 0xfe030201u, 0x0000040du},
                           std::array{0xf1949f05u, 0x00010700u, 0x0a030201u, 0x0000040du},
                           std::array{0xf1949f05u, 0x00010000u, 0x0a030201u, 0x0000040bu}}) {
    const std::array invalid{words[0], words[1], words[2], words[3], EncodeSopp(0x01)};
    D::DecodeProgram(invalid, decoded);
    Check(decoded.instructions[0].opcode == D::Opcode::UNSUPPORTED,
          "Trinity BVH8 accepted truncated ray or destination registers");
  }
}

void TestRayQueryContextLoadReuse() {
  using namespace ShaderRecompiler::IR;
  namespace Spirv = ShaderRecompiler::Spirv;
  auto count_offset24_loads = [](const std::string& disasm) {
    uint32_t count = 0;
    size_t pos = 0;
    while (pos < disasm.size()) {
      const auto end = disasm.find('\n', pos);
      auto line = disasm.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      pos = end == std::string::npos ? disasm.size() : end + 1;
      if (line.find("= OpIAdd %ulong ") != std::string::npos &&
          line.find("%ulong_24") != std::string::npos) {
        count++;
      }
    }
    return count;
  };
  auto emit_case = [&](bool proceed_between) {
    Program program;
    program.stage = ShaderType::Compute;
    program.wave_size = 32u;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.block_storage.push_back(std::make_unique<Block>());
    auto* block = program.block_storage.back().get();
    program.blocks.push_back(block);
    block->terminator.kind = Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;

    block->AppendNewInst(ValueOpcode::RayQueryInitialize,
                         {Value(0u), Value(0u), Value(0u), Value(0u), Value(0u), Value(0x3f800000u),
                          Value(0x3f800000u), Value(0xffu), Value(true)});
    const auto inst1 = Value(&block->AppendNewInst(ValueOpcode::RayQueryCandidateInstance,
                                                   {Value(true)}));
    if (proceed_between) {
      auto& proc = block->AppendNewInst(ValueOpcode::RayQueryProceed, {Value(true)});
      block->AppendNewInst(ValueOpcode::Reference, {Value(&proc)});
    }
    const auto inst2 = Value(&block->AppendNewInst(ValueOpcode::RayQueryCandidateInstance,
                                                   {Value(true)}));
    const auto cmp1 = Value(&block->AppendNewInst(ValueOpcode::INotEqual64, {inst1, Value(uint64_t{0})}));
    const auto cmp2 = Value(&block->AppendNewInst(ValueOpcode::INotEqual64, {inst2, Value(uint64_t{0})}));
    block->AppendNewInst(ValueOpcode::Reference, {cmp1});
    block->AppendNewInst(ValueOpcode::Reference, {cmp2});

    ShaderComputeInputInfo compute_info{};
    compute_info.threads_num[0] = compute_info.wave_size = 32u;
    compute_info.threads_num[1] = compute_info.threads_num[2] = 1u;
    CollectShaderInfo(program, {.compute = &compute_info});
    const auto spv = Spirv::EmitProgram(program, {.compute = &compute_info}, {});
    CheckSpirvBinaryValidates(spv);
    return DisassembleSpirvBinary(spv);
  };
  Check(count_offset24_loads(emit_case(false)) == 1u,
        "RayQueryCandidateInstance reloaded ContextAddress+24 in the same basic block");
  Check(count_offset24_loads(emit_case(true)) == 2u,
        "RayQueryProceed did not invalidate cached ContextAddress+24 load");
}

void TestRayTracingInstructions() {
  TestTrinityBvhInstruction();
  TestTrinityStackInstruction();
  TestRayQueryContextLoadReuse();
  namespace D = ShaderRecompiler::Decoder;
  const std::array code{
      0xf1989f01u, 0x00081014u,
      EncodeMubuf0(0x1e, 0, false), EncodeMubuf1(16, 0, 0),
      0xf1989f07u, 0x00071001u, 0x3d3e3c15u, 0x38095851u, 0x00003a39u,
      EncodeMubuf0(0x1e, 16, false), EncodeMubuf1(16, 0, 0),
      0xf19c9f01u, 0x00081014u,
      EncodeMubuf0(0x1e, 32, false), EncodeMubuf1(16, 0, 0),
      // Captured 016c1ab44ee6a526: pointer v2:v7 and final inverse component v5.
      0xf19c9f07u, 0x00090202u, 0x28263607u, 0x221f1e29u, 0x00050403u,
      EncodeMubuf0(0x1e, 48, false), EncodeMubuf1(2, 0, 0),
      EncodeSopp(0x01)};
  D::Program decoded;
  D::DecodeProgram(code, decoded);
  Check(decoded.instructions.size() == 9 &&
            decoded.instructions.back().opcode == D::Opcode::S_ENDPGM,
        "decoder stopped before instructions following BVH intersections");
  for (const auto index : {0u, 2u}) {
    const auto &inst = decoded.instructions[index];
    Check(inst.opcode == D::Opcode::IMAGE_BVH_INTERSECT_RAY &&
              inst.image_address_components == 11 && inst.data_dwords == 4 && inst.image_r128,
          "BVH32 instruction lost its ray or descriptor width");
  }
  for (const auto index : {4u, 6u}) {
    const auto &inst = decoded.instructions[index];
    Check(inst.opcode == D::Opcode::IMAGE_BVH_INTERSECT_RAY && inst.opcode_id == 0xe7 &&
              inst.image_address_components == 12 && inst.data_dwords == 4 && inst.image_r128,
          "BVH64 instruction lost its full node pointer or ray width");
  }
  Check(decoded.instructions[6].word_count == 5 &&
            decoded.instructions[6].image_nsa_addr[0] == 7 &&
            decoded.instructions[6].image_nsa_addr[10] == 5,
        "captured BVH64 NSA pointer or final ray component was not decoded");
  Check(decoded.instructions[2].image_nsa_addr[9] == 58,
        "BVH NSA ray components were not decoded");
  const auto result = RecompileForTest(code, MakeCompileOptions(ShaderType::Compute));
  Check(CountSourceOccurrences(result.ir_dump, "BvhIntersect") == 4 &&
            result.program.info.uses_dma && result.program.info.images.empty() &&
            result.program.info.samplers.empty(),
        "BVH intersections did not use GPU descriptors and raw guest memory");
  CheckSpirvBinaryValidates(result.spirv);

  const std::array literal{EncodeSMovB32(0, 255), 0xf1989f01u, EncodeSopp(0x01)};
  D::DecodeProgram(literal, decoded);
  Check(decoded.instructions.size() == 2 && decoded.instructions[0].opcode == D::Opcode::S_MOV_B32,
        "BVH-shaped scalar literal was decoded as an instruction");
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
  for (const auto words : {std::array{0xf19c9f01u, 0x40081014u}, // BVH64 A16
                           std::array{0xf1989f01u, 0x40081014u}, // BVH32 A16
                           std::array{0xf1981f01u, 0x00081014u}, // not R128
                           std::array{0xf1989f01u, 0x80081014u}}) { // D16
    const std::array unsupported{words[0], words[1], EncodeSopp(0x01)};
    ExpectFatal([&]() { (void)RecompileForTest(unsupported, MakeCompileOptions(ShaderType::Compute)); },
                "unsupported BVH encoding was silently accepted");
  }
  for (const auto encoding : {0xf1989f01u, 0xf19c9f01u}) {
    for (const auto nsa : {1u, 2u}) {
      std::array<uint32_t, 5> truncated{encoding | (nsa << 1), 0x00081014u};
      truncated[2 + nsa] = EncodeSopp(0x01);
      ExpectFatal([&]() {
        (void)RecompileForTest(std::span(truncated).first(3 + nsa), MakeCompileOptions(ShaderType::Compute));
      }, "BVH NSA instruction accepted an incomplete ray address");
    }
  }
#endif
}
