// Where a draw's buffers lie. The range [base, base + size) is mapped and ends the memory there.
void CheckBufferRanges(const char *name, const GraphicContext &graphics, uint64_t base, uint64_t size) {
  using namespace ShaderRecompiler::IR;
  constexpr u32 all = UINT32_MAX;
  struct Case {
    uint64_t address;
    u32 stride, records;
    bool written;
  };
  // Finite, null, open until the memory ends, and open until a table that the other stage read.
  // Then what a slot the game did not fill may hold: a finite range at an address no guest memory can
  // have, and an open and an oversized one where nothing is mapped. Those bind nothing.
  const std::array<Case, 7> cases{{{base + 0x100, 16, 8, true}, {0, 16, 8, false},
                                   {base + size - 0x1000, 0, all, false}, {base + 0x2000, 0, all, true},
                                   {0x0000012345678900ull, 0, 100, true},
                                   {base + size + 0x1000, 0, all, false},
                                   {base + size + 0x1000, 0x100, 0x800000, false}}};
  ShaderModule module, other;
  ResourceSnapshot resources, other_resources;
  module.info.bindings.descriptor_counts[static_cast<size_t>(DescriptorBindingKind::Buffers)] = cases.size();
  for (u32 i = 0; i < cases.size(); ++i) {
    const auto &value = cases[i];
    BufferResource resource;
    resource.descriptor_index = static_cast<u32>(cases.size()) - 1u - i;
    resource.written = value.written;
    module.info.info.buffers.push_back(resource);
    resources.buffers.push_back({.dwords = {static_cast<u32>(value.address),
                                            static_cast<u32>(value.address >> 32u) | value.stride << 16u,
                                            value.records, 0},
                                 .dword_count = 4});
  }
  other_resources.specialization_reads = {{base + 0x3000, 16}, {base + 0x1000, 16}};
  const ShaderStageRuntime stage{.module = &module, .resources = &resources};
  const ShaderStageRuntime reader{.module = &other, .resources = &other_resources};
  const std::array<const ShaderStageRuntime *, 2> stages{&stage, &reader};
  std::vector<ShaderBufferRange> ranges{{1, 1}};
  DescribeBuffers(graphics, stages, stage, ranges);
  Require(name, "buffer ranges",
          ranges == std::vector<ShaderBufferRange>{{}, {}, {}, {base + 0x2000, 0x1000},
                                                   {base + size - 0x1000, 0x1000}, {}, {base + 0x100, 0x80}},
          "a buffer range is wrong");
  // Vertices of 52 bytes whose attribute of 8 bytes begins at byte 44: the array of the attribute ends 44
  // bytes past them, but the shader reaches only to their end.
  {
    constexpr uint64_t appends = 0xd930a34f06ae16cfull;
    const ShaderBufferResource vertices{{static_cast<u32>(base) + 44u, 52u << 16u, 100u,
                                         static_cast<u32>(Prospero::BufferFormat::k16_16_16_16Float) << 12u}};
    BufferResource attribute;
    attribute.written = attribute.formatted = true;
    attribute.max_byte_extent = 16;
    auto position = attribute;
    position.formatted = false;
    position.max_byte_extent = 12;
    auto counter = attribute;
    counter.atomic = true;
    Require(name, "stored end",
            StoredEnd(appends, attribute, vertices, 5200) == 5156u && StoredEnd(appends, position, vertices, 5200) == 5160u &&
                StoredEnd(appends, counter, vertices, 5200) == 0u && StoredEnd(appends, attribute, vertices, 5148) == 0u &&
                StoredEnd(appends + 1u, attribute, vertices, 5200) == 0u &&
                StoredEnd(0x8b91c681006e0586ull, attribute, vertices, 5200) == 5156u,
            "the bytes a shader leaves alone at the end of a buffer are wrong");
  }
  DescribeBuffers(graphics, stages, reader, ranges);
  Require(name, "no buffers", ranges.empty(), "a stage without buffers got ranges");

  // Out of order, two that touch, one without records and one past the end of the memory.
  ShaderVertexInputInfo input;
  const std::array<Case, 4> buffers{{{base + size - 0x100, 16, 0x100, false}, {base + 0x1100, 4, 0x40, false},
                                     {base, 16, 0, false}, {base + 0x1000, 16, 0x10, false}}};
  input.buffers_num = static_cast<int>(buffers.size());
  for (size_t i = 0; i < buffers.size(); ++i) {
    input.buffers[i].addr = buffers[i].address;
    input.buffers[i].stride = buffers[i].stride;
    input.buffers[i].num_records = buffers[i].records;
  }
  VertexRanges vertices;
  DescribeVertexBuffers(input, vertices);
  Require(name, "vertex ranges",
          vertices.count == 2 && vertices.ranges[0].begin == base + 0x1000 &&
              vertices.ranges[0].end == base + 0x1200 && vertices.ranges[1].begin == base + size - 0x100 &&
              vertices.ranges[1].end == base + size && vertices.sizes[0] == 0x1000 &&
              vertices.sizes[1] == 0x100 && vertices.sizes[2] == 0 && vertices.sizes[3] == 0x100,
          "a vertex buffer range is wrong");
}

} // namespace

struct DrawRunsTestAccess {
  static void Close(DrawRuns &runs, uint64_t window) { runs.CloseForReaders(window); }
  // Returns whether the threads came to all that is noted, within some seconds.
  static bool WaitPrepared(const DrawRuns &runs) {
    const auto start = std::chrono::steady_clock::now();
    for (auto number = runs.m_recorded; number < runs.m_added; ++number) {
      while (runs.At(number).progress.load(std::memory_order_acquire) != DrawRuns::Progress::Done) {
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(5)) return false;
        std::this_thread::yield();
      }
    }
    return true;
  }
  // Only while the runs are empty.
  static void PlantDifference(DrawRuns &runs, bool plant) { runs.m_plants_difference = plant; }
  // 1: another number of vertices, 2: another word to push, 0: none.
  static void PlantInRecipes(DrawRuns &runs, u32 what) { runs.m_plants_recipe = what; }
  // How many of the draws that wait have a recipe. open_tables: with table words that the GPU thread has to compare.
  static u32 Made(const DrawRuns &runs, bool open_tables = false) {
    u32 made = 0;
    for (auto number = runs.m_recorded; number < runs.m_added; ++number) {
      const auto &draw = runs.At(number).draw;
      made += draw.ready && draw.look.made && (!open_tables || draw.ahead.open_tables) ? 1u : 0u;
    }
    return made;
  }
  // Of the first one that has none: what the draw threads left in DrawLook, as the numbers of its enums.
  static std::string WhyNotMade(const DrawRuns &runs) {
    for (auto number = runs.m_recorded; number < runs.m_added; ++number) {
      const auto &draw = runs.At(number).draw;
      const auto &look = draw.look;
      if (!draw.ready) {
        return std::string("not prepared: ") + PerfDiag::kRunMissNames[static_cast<size_t>(draw.miss)];
      }
      if (look.made) continue;
      return "looked at " + std::to_string(look.done) + ", refusal " + std::to_string(static_cast<u32>(look.refusal)) +
             ", unknown image " + std::to_string(static_cast<u32>(look.unknown)) + ", buffers known " +
             std::to_string(look.buffers_known) + ", room " + std::to_string(look.room) + ", stores made " +
             std::to_string(look.stores_made) + ", image heap " + std::to_string(draw.ahead.heap);
    }
    return "none";
  }
  // Whether the last draw was in the run of the one before it, without a context register between them.
  static bool LastContinued(const DrawRuns &runs) {
    return runs.At(runs.m_added - 1u).draw.context_number == runs.At(runs.m_added - 2u).draw.context_number;
  }
};

namespace {

// The draw threads' lookups of a whole test, of which the GPU thread must have used some.
void StartLookedAhead() {
  auto &stats = PerfDiag::GetStats();
  stats.ahead_images = stats.ahead_images_checked = stats.ahead_buffers = stats.ahead_buffers_checked = 0;
}
void CheckLookedAhead(const char *name, bool prepared) {
  auto &stats = PerfDiag::GetStats();
  const auto images = stats.ahead_images.exchange(0), images_checked = stats.ahead_images_checked.exchange(0);
  const auto buffers = stats.ahead_buffers.exchange(0), buffers_checked = stats.ahead_buffers_checked.exchange(0);
  std::printf("%s: stages looked up ahead: images used %llu, not %llu | buffers used %llu, not %llu\n", name,
              static_cast<unsigned long long>(images), static_cast<unsigned long long>(images_checked),
              static_cast<unsigned long long>(buffers), static_cast<unsigned long long>(buffers_checked));
  const char *ranges = std::getenv("KYTY_DRAW_RANGES");
  const bool looks = g_look_ahead != 0 && prepared, describes = ranges == nullptr || std::strcmp(ranges, "0") != 0;
  Require(name, "look ahead", (!prepared && g_look_ahead != 0) ||
                                  ((images != 0) == looks && (buffers != 0) == (looks && describes)),
          "no lookup of a draw thread was used, or one was with it off");
  Require(name, "look ahead check", stats.ahead_wrong == 0, "a lookup of a draw thread was wrong");
}

// Draws that other threads prepare. The packets change the scissor of some draws and the color
// table of all, a write in the middle changes tables that draws on both sides of it use, and there
// are more draws than one run holds. Some take their arguments from memory: most are noted like the others,
// some have to be drawn at once, behind those noted before. Every pixel must show the last draw over it.
// Pairs of dispatches lie between some draws, half of them behind the scissor of the draw that follows:
// a run of them must not take the changed context from that draw, and has its own user registers.
// long_runs: nothing ends a run before the write, so that it is recorded in parts. Most of its draws share one
// context, and those behind them have many.
void CheckDrawRuns(VulkanHarness &vulkan, bool long_runs = false) {
  const char *const name = long_runs ? "DrawRunsLong" : "DrawRuns";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t lists = base + 0x10000, tables = base + 0x80000, target = base + 0x100000;
  constexpr u32 side = 16, count = 300, colors = 170, write_at = 160, rewritten = 40;
  constexpr uint64_t outputs = base + 0x180000;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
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
  CheckBufferRanges(name, context.GetGraphics(), base, size);

  // A triangle over the whole target.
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
  // s_load_dwordx4 s[4:7], s[0:1]; exports the four words.
  static const std::vector<u32> pixel{
      EncodeSmem0(0x02, 4, 0),  EncodeSmem1(0, 125),      EncodeVop1(0x01, 0, 4),
      EncodeVop1(0x01, 1, 5),   EncodeVop1(0x01, 2, 6),   EncodeVop1(0x01, 3, 7),
      EncodeExp0(0x00, 0xf),    EncodeExp1(0, 1, 2, 3),   EncodeSopp(0x01)};
  static ShaderUserData vertex_user_data{};
  // Stores s2 through s[4:7].
  static const auto compute = [] {
    std::vector<u32> code{EncodeVop1(0x01, 0, InlineU32(0)), EncodeVop1(0x01, 1, 2),
                          EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
    AppendEnd(&code);
    return code;
  }();
  // The packets hold bits 8 and up of an address.
  const auto store = [&](const std::vector<u32> &code, uint64_t offset) {
    std::memcpy(reinterpret_cast<void *>(base + offset), code.data(), code.size() * sizeof(u32));
    return base + offset;
  };
  const auto vertex_address = store(vertex, 0), pixel_address = store(pixel, 0x1000);
  const auto compute_address = store(compute, 0x3000);
  ShaderMapUserData(compute_address, {.type = Prospero::ShaderBinaryType::kCs,
                                      .code_size_bytes = static_cast<u32>(compute.size() * sizeof(u32))});
  ShaderMapUserData(vertex_address, {.type = Prospero::ShaderBinaryType::kGs,
                                     .user_data = &vertex_user_data,
                                     .code_size_bytes = static_cast<u32>(vertex.size() * sizeof(u32))});
  ShaderMapUserData(pixel_address, {.type = Prospero::ShaderBinaryType::kPs,
                                    .code_size_bytes = static_cast<u32>(pixel.size() * sizeof(u32))});

  const auto color = [](u32 table, bool after) {
    std::array<u32, 4> words{};
    for (u32 i = 0; i < 4; ++i) words[i] = std::bit_cast<u32>(static_cast<float>(table * 8 + i + (after ? 5000 : 1)));
    return words;
  };
  const auto table_of = [](u32 draw) { return draw % colors; };
  static_assert(rewritten < write_at && rewritten + colors < count);
  constexpr uint64_t records = base + 0x70000;
  *reinterpret_cast<vk::DrawIndirectCommand *>(records) = vk::DrawIndirectCommand{3, 1, 0, 0};
  u32 indirect = 0, at_once = 0, dispatched = 0;
  std::vector<u32> list;
  std::vector<size_t> draw_at;
  const auto shader = [&](u32 lo, u32 rsrc2, uint64_t address, u32 user_sgprs) {
    list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), lo, static_cast<u32>(address >> 8u),
                             static_cast<u32>(address >> 40u),
                             KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), rsrc2, user_sgprs << 1u});
  };
  shader(Pm4::SPI_SHADER_PGM_LO_ES, Pm4::SPI_SHADER_PGM_RSRC2_GS, vertex_address, 0);
  shader(Pm4::SPI_SHADER_PGM_LO_PS, Pm4::SPI_SHADER_PGM_RSRC2_PS, pixel_address, 2);
  shader(Pm4::COMPUTE_PGM_LO, Pm4::COMPUTE_PGM_RSRC2, compute_address, 8);
  const auto stored_word = [](u32 dispatch) { return 7000u + dispatch; };
  std::array<std::array<u32, 4>, side * side> expected{};
  u32 left = 0, top = 0;
  for (u32 i = 0; i < count; ++i) {
    if (i == write_at) {
      const auto address = tables + rewritten * step;
      list.insert(list.end(), {KYTY_PM4(8, Pm4::IT_WRITE_DATA, 0), 0, static_cast<u32>(address),
                               static_cast<u32>(address >> 32u)});
      const auto words = color(rewritten, true);
      list.insert(list.end(), words.begin(), words.end());
    }
    if (long_runs && i < write_at ? i == 0 || i > 100 : i % 4 == 0) {
      left = i % side, top = i / side % side;
      list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_CONTEXT_REG, 0), Pm4::PA_SC_GENERIC_SCISSOR_TL,
                               left | top << 16u | 0x80000000u, side | side << 16u});
    }
    for (u32 pair = 0; pair < (i >= (long_runs ? write_at : 32u) && (i % 32 == 8 || i % 32 == 10) ? 2u : 0u); ++pair, ++dispatched) {
      const auto address = outputs + dispatched * step;
      list.insert(list.end(), {KYTY_PM4(10, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0, 0, 0,
                               stored_word(dispatched), 0, static_cast<u32>(address),
                               static_cast<u32>(address >> 32u), 4,
                               DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u),
                               KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
    }
    const auto table = tables + table_of(i) * step;
    if (i >= write_at && i % 16 == 12) {
      // A label of the list and a wait for it, and registers read from a list behind that.
      const auto label = base + 0x78000 + i * 0x10, pairs = base + 0x7c000 + i * 0x20;
      const std::array<u32, 4> words{Pm4::SPI_SHADER_USER_DATA_PS_0, static_cast<u32>(table),
                                     Pm4::SPI_SHADER_USER_DATA_PS_0 + 1, static_cast<u32>(table >> 32u)};
      std::memcpy(reinterpret_cast<void *>(pairs), words.data(), sizeof(words));
      const auto low = static_cast<u32>(label), high = static_cast<u32>(label >> 32u);
      list.insert(list.end(), {KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x28u | 5u << 8u, 1u << 29u, low, high, i, 0, 0,
                               KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13u, low, high, i, 0xffffffffu, 4u,
                               KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), static_cast<u32>(pairs),
                               static_cast<u32>(pairs >> 32u), 0, 2});
    } else {
      list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::SPI_SHADER_USER_DATA_PS_0,
                               static_cast<u32>(table), static_cast<u32>(table >> 32u)});
    }
    // The library marks both ends of some draws. The marks do nothing, so they do not end a run either.
    const auto mark = [&](u32 tag) {
      if (i % 4 == 2) list.insert(list.end(), {KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, 1), Pm4::SQ_THREAD_TRACE_USERDATA_2, tag});
    };
    mark(0xc6000006u);
    draw_at.push_back(list.size());
    if (i >= 16 && i % 4 == 1) {
      // Offsets for registers of another stage than the vertex shader's are for the CPU to write.
      const bool cpu = i % 32 == 17 && (!long_runs || i >= write_at);
      list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_BASE, 0), 1, static_cast<u32>(records),
                               static_cast<u32>(records >> 32u), KYTY_PM4(5, Pm4::IT_DRAW_INDIRECT, 0), 0,
                               cpu ? Pm4::SPI_SHADER_USER_DATA_HS_0 + 9 : Pm4::SH_NOP, Pm4::SH_NOP, 2,
                               KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0), 1});
      ++(cpu ? at_once : indirect);
    } else {
      list.insert(list.end(), {KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3, 2});
    }
    mark(0xc6000000u);
    if (i % 4 == 2) {
      list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_PUSH_MARKER), 'M',
                               KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_POP_MARKER), 0});
    }
    // Draws up to the write use the old words of the table, draws behind it the new ones.
    const auto drawn = color(table_of(i), table_of(i) == rewritten && i >= write_at);
    for (u32 y = top; y < side; ++y) {
      for (u32 x = left; x < side; ++x) expected[y * side + x] = drawn;
    }
  }
  std::memcpy(reinterpret_cast<void *>(lists), list.data(), list.size() * sizeof(u32));

  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares draws");
  uint64_t by_threads = 0;
  StartLookedAhead();
  PerfDiag::GetStats().pipelines_kept = 0;
  PerfDiag::GetStats().indirect_noted = PerfDiag::GetStats().indirect_at_once = 0;
  PerfDiag::GetStats().dispatches_noted = PerfDiag::GetStats().run_parts = 0;
  PerfDiag::GetStats().run_waits_noted = PerfDiag::GetStats().run_lists_behind = PerfDiag::GetStats().run_goes_back = 0;
  const bool counted = std::exchange(DispatchRepeats::g_enabled, true);
  DispatchRepeats::EndFrame();
  (void)DispatchRepeats::Take();
  constexpr u32 rounds = 40;
  for (u32 round = 0; round < rounds; ++round) {
    for (u32 table = 0; table < colors; ++table) {
      const auto words = color(table, false);
      context.GetGpu().SendCommandSync([&] {
        std::memcpy(reinterpret_cast<void *>(tables + table * step), words.data(), sizeof(words));
      });
    }
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      DispatchRepeats::EndFrame();
      context.GetBufferCache().FillBuffer(outputs, dispatched * step, 0, false);
      processor.GetShCtx().SetCsShader({.data_addr = compute_address, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 8});
      auto &registers = processor.GetCtx();
      registers.SetViewportTransformControl(0x300);
      registers.SetViewportScaleOffset(0, side / 2, side / 2, side / 2, side / 2, 1, 0);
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
      registers.SetColorBase(0, {.addr = target});
      registers.SetColorInfo(0, {.format = Prospero::ChannelLayout::k32_32_32_32,
                                 .channel_type = Prospero::ChannelType::kFloat,
                                 .channel_order = Prospero::ChannelOrder::kStandard});
      registers.SetColorAttrib2(0, {.height = side - 1, .width = side - 1});
      registers.SetColorAttrib3(0, {.tile_mode = Prospero::TileMode::kLinear, .dimension = 1});
      processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriList);

      const std::span commands{reinterpret_cast<const u32 *>(lists), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      // Every other round the helper may still be reading.
      const auto start = std::chrono::steady_clock::now();
      while (round % 2 == 0 && ahead->TakeCounts().lists == 0 &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      Require(name, "run end", runs->Empty(), "a list ended with draws that were not recorded");
      static_assert(count % 4 == 0); // A marker lies before the last draw.
      Require(name, "marker", DrawRunsTestAccess::LastContinued(*runs) != g_guest_markers,
              "a marker that nobody follows ended a run, or one that is followed did not");
      Require(name, "runs recorded in parts",
              (PerfDiag::GetStats().run_parts.exchange(0) != 0) == (long_runs && !g_guest_markers),
              "a long run was recorded as a whole, or a short one in parts");
      const auto noted_now = PerfDiag::GetStats().indirect_noted.exchange(0);
      Require(name, "indirect draws",
              (DrawRuns::s_breaks_points != 0 ? noted_now >= indirect : noted_now == indirect) &&
                  PerfDiag::GetStats().indirect_at_once.exchange(0) == at_once,
              "draws with arguments in memory were noted that must not be, or the other way round");
      (void)ahead->TakeCounts();
      runs->CollectCounts();
      const auto taken = ahead->TakeCounts();
      by_threads += taken.used + taken.read_here;

      RenderColorInfo resolved{};
      RenderExecutorTestAccess::ResolveRenderColorTarget(
          context.GetRenderExecutor(), context.GetCommandScheduler().Current(), resolved, 0);
      const auto pixels = vulkan.ReadCachedTexel(name, context, resolved.image_id, {}, {side, side, 1});
      Require(name, "pixels", std::memcmp(pixels.data(), expected.data(), sizeof(expected)) == 0,
              "a draw was lost, out of order, or used other registers or tables than its own");
      std::vector<u32> words(dispatched * step / sizeof(u32));
      context.GetBufferCache().ReadMemory(outputs, words.size() * sizeof(u32));
      Require(name, "readback", LibKernel::Memory::TryReadBacking(outputs, words.data(), words.size() * sizeof(u32)),
              "what the dispatches stored could not be read back");
      for (u32 i = 0; i < dispatched; ++i) {
        const auto got = words[i * step / sizeof(u32)];
        Require(name, "dispatches between draws", got == stored_word(i),
                "round " + std::to_string(round) + " dispatch " + std::to_string(i) + " stored " + Hex(got));
      }
      if (round + 1 != rounds) return;

      // A page the guest writes after a draw was prepared from it outdates the draw. Stores to it
      // are only seen while a buffer holds it, which a small range does not get.
      (void)context.GetBufferCache().ObtainBuffer(tables, 0x10000, false);
      const auto again = ahead->Submit(0, commands);
      while (ahead->TakeCounts().lists == 0) std::this_thread::yield();
      ahead->Begin(again.get());
      processor.GetShCtx().SetPsUserSgpr(0, static_cast<u32>(tables));
      processor.GetShCtx().SetPsUserSgpr(1, static_cast<u32>(tables >> 32u));
      constexpr u32 noted = 16; // Enough to wake a thread. Only the first is at its place.
      for (u32 i = 0; i < noted; ++i) {
        runs->Add(DrawAutoArgs{.vertex_count = 3, .instance_count = 1},
                  {again.get(), commands.data() + draw_at[i]}, Pm4::IT_DRAW_INDEX_AUTO,
                  {processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx()}, i == 0);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      auto &pipelines = context.GetPipelineCache();
      const auto &buffer = context.GetCommandScheduler().Current();
      for (u32 i = 0; i < noted; ++i) {
        auto &draw = runs->Next();
        // The others find nothing of theirs at their place, so the thread reads their table itself.
        const auto &user_data = draw.tables.pixel.resources.user_data;
        Require(name, "own place",
                draw.ready == (i == 0 || g_worker_reads != 0) &&
                    (!draw.ready || (user_data.size() == 2 && user_data[0] == static_cast<u32>(tables))),
                "a draw took the tables of another one");
        if (i == 0 && g_worker_reads == 2) {
          // The check notices a wrong register, attribute or word.
          auto &wrong = PerfDiag::GetStats().draws_wrong;
          const auto noticed = [&](auto &value) {
            const auto right = std::exchange(value, value ^ 1u);
            const auto earlier = wrong.load();
            (void)pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
            value = right;
            return wrong.exchange(earlier) == earlier + 1;
          };
          Require(name, "check of the check",
                  noticed(draw.state.mrt_mask) && noticed(draw.state.vertex_info[0].buffers[0].stride) &&
                      noticed(draw.state.ps_input_info.input_num) &&
                      noticed(draw.tables.pixel.resources.flattened_srt.at(0)),
                  "a wrong result went unnoticed");
        }
        if (i == 0) {
          const bool before = pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
          *reinterpret_cast<u32 *>(tables + 0x3000) = 1; // Beside what the draw read.
          const bool beside = pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
          *reinterpret_cast<u32 *>(tables + 4) = 1;
          const bool after = pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
          Require(name, "current", before && beside, "a draw was outdated though nothing it read changed");
          Require(name, "outdated", !after,
                  "a table written after a draw was prepared from it was not noticed");
          Require(name, "ranges",
                  draw.state.vertex_ranges == &draw.vertex_buffers &&
                      draw.state.vertex_info[0].stage.buffer_ranges == &draw.vertex_stage_buffers &&
                      draw.state.ps_input_info.stage.buffer_ranges == &draw.pixel_stage_buffers,
                  "a draw was prepared without the ranges of its buffers");
        }
        runs->Done();
      }
      // While a run goes on, a new context must not take the place of one that a waiting draw still has.
      const auto add = [&](u32 mark, bool changed) {
        registers.SetViewportZMax(0, static_cast<float>(mark));
        runs->Add(DrawAutoArgs{.vertex_count = 3, .instance_count = 1},
                  {again.get(), commands.data() + draw_at[0]}, Pm4::IT_DRAW_INDEX_AUTO,
                  {registers, processor.GetUcfg(), processor.GetShCtx()}, changed);
      };
      std::deque<u32> marks;
      const auto take = [&] {
        Require(name, "own context",
                runs->Next().context->GetScreenViewport().viewports[0].zmax == static_cast<float>(marks.front()),
                "a waiting draw lost its context");
        runs->Done();
        marks.pop_front();
      };
      for (u32 i = 0; i < 1000; ++i) {
        // Runs of one context and of one for each draw, in turn.
        const bool changed = i == 0 || i % 300 >= 150;
        marks.push_back(changed ? i : marks.back());
        add(marks.back(), changed);
        if (!runs->Full()) continue;
        while (runs->Pending() > DrawRuns::MaxDraws - DrawRuns::DrawsPerPart) take();
      }
      while (!runs->Empty()) take();
      registers.SetViewportZMax(0, 1);
      ahead->End(true);

      // The first reader by address of a draw window closes the pages the guest wrote, once.
      if (g_close_for_readers) {
        const bool closes = std::exchange(context.closes_pages_ahead, true);
        const auto open_after = [&](uint64_t window) {
          (void)context.HandleFault(PageFaultAccess::Write, tables + 0x3000);
          DrawRunsTestAccess::Close(*runs, window);
          return (context.GetPageManager().Stamp(tables + 0x3000) & 1u) == 0;
        };
        constexpr uint64_t window = uint64_t{1} << 40u;
        Require(name, "closed for a reader",
                !open_after(window) && open_after(window) && !open_after(window + 1) &&
                    open_after(window),
                "the pages were not closed exactly once per draw window");
        context.closes_pages_ahead = closes;
      }

      // Indices that the GPU wrote right before the draw, on a page whose close still waits, and that
      // the GPU thread reads itself: 8-bit ones, and those it searches for an unusual restart index.
      // Guest memory holds indices that draw nothing, and the restart index.
      auto &pages = context.GetPageManager();
      auto &cache = context.GetBufferCache();
      pages.HoldLateCloses(true);
      const auto draw_indices = [&](uint64_t offset, std::array<u32, 2> stale, std::array<u32, 2> written,
                                    Prospero::IndexType type, u32 table) {
        const auto address = base + offset;
        std::memcpy(reinterpret_cast<void *>(address), stale.data(), sizeof(stale));
        const auto words = color(table, true);
        std::memcpy(reinterpret_cast<void *>(tables + table * step), words.data(), sizeof(words));
        processor.GetShCtx().SetPsUserSgpr(0, static_cast<u32>(tables + table * step));
        processor.GetShCtx().SetPsUserSgpr(1, static_cast<u32>((tables + table * step) >> 32u));
        (void)cache.ObtainBuffer(address, sizeof(written), true);
        for (u32 i = 0; i < written.size(); ++i) cache.FillBuffer(address + i * 4u, 4, written[i], false);
        const bool late = pages.AwaitsClose(address, sizeof(written));
        (void)RenderExecutorTestAccess::DrawIndex(
            context.GetRenderExecutor(), context.GetCommandScheduler().Current(),
            {.index_count = 3, .index_addr = reinterpret_cast<const void *>(address), .instance_count = 1,
             .index_type_and_size = static_cast<u32>(type)});
        const auto shown = vulkan.ReadCachedTexel(name, context, resolved.image_id, {}, {side, side, 1});
        std::array<std::array<u32, 4>, side * side> wanted;
        wanted.fill(words);
        Require(name, "indices written by the GPU",
                std::memcmp(shown.data(), wanted.data(), sizeof(wanted)) == 0,
                "a draw took the indices from before a GPU write");
        return late;
      };
      registers.SetGenericScissor(0, 0, side, side, false);
      const bool bytes = draw_indices(0x40000, {0, 0}, {0x00020100, 0}, Prospero::IndexType::kIndex8, 20);
      registers.SetPrimitiveResetIndex(7);
      processor.GetUcfg().SetPrimitiveResetControl(1);
      processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriStrip);
      const bool strip = draw_indices(0x42000, {0x00070007, 0x00070007}, {0x00010000, 0x00020002},
                                      Prospero::IndexType::kIndex16, 21);
      pages.HoldLateCloses(false);

      // A draw whose pixels store a word to the page on which its indices end. The buffer around both takes
      // the place of the one bound for the store, which must not go to the old one.
      {
        // s_load_dwordx4 s[4:7], s[0:1]; stores the literal through them and exports it.
        const auto storing_of = [](u32 literal) {
          std::vector<u32> code{EncodeSmem0(0x02, 4, 0), EncodeSmem1(0, 125), EncodeVop1(0x01, 0, InlineU32(0))};
          AppendVMovLiteral(&code, 1, literal);
          code.insert(code.end(), {EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0),
                                   EncodeExp0(0x00, 0xf), EncodeExp1(1, 1, 1, 1), EncodeSopp(0x01)});
          return code;
        };
        static const auto storing = storing_of(0x3f800000u);
        constexpr uint64_t page = base + 0x64000, word = page + 0x800, indices = page - 2, table = tables + 0x8000;
        const auto address = store(storing, 0x2000);
        ShaderMapUserData(address, {.type = Prospero::ShaderBinaryType::kPs,
                                    .code_size_bytes = static_cast<u32>(storing.size() * sizeof(u32))});
        const std::array<uint16_t, 3> triangle{0, 1, 2};
        std::memcpy(reinterpret_cast<void *>(indices), triangle.data(), sizeof(triangle));
        const std::array<u32, 4> descriptor{
            static_cast<u32>(word), static_cast<u32>(word >> 32u), 4,
            DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u)};
        std::memcpy(reinterpret_cast<void *>(table), descriptor.data(), sizeof(descriptor));
        processor.GetShCtx().SetPsShaderBase(address);
        processor.GetShCtx().SetPsUserSgpr(0, static_cast<u32>(table));
        processor.GetShCtx().SetPsUserSgpr(1, static_cast<u32>(table >> 32u));
        processor.GetUcfg().SetPrimitiveResetControl(0);
        processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriList);
        const auto tables_before = cache.PageTableChanges();
        (void)RenderExecutorTestAccess::DrawIndex(
            context.GetRenderExecutor(), context.GetCommandScheduler().Current(),
            {.index_count = 3, .index_addr = reinterpret_cast<const void *>(indices), .instance_count = 1,
             .index_type_and_size = static_cast<u32>(Prospero::IndexType::kIndex16)});
        // One buffer made for the store, which goes away for another one.
        Require(name, "replaced buffer", cache.PageTableChanges() >= tables_before + 6u,
                "the indices did not replace the buffer of the store, so nothing was tested");
        u32 stored = 0;
        cache.ReadMemory(word, sizeof(stored));
        Require(name, "store to a replaced buffer",
                LibKernel::Memory::TryReadBacking(word, &stored, sizeof(stored)) && stored == 0x3f800000u,
                "a store went to a buffer that the indices of the same draw had replaced, got " + Hex(stored));

        // A list of registers behind a wait, whose only offset is none until the draw before the wait has stored
        // one that does nothing. Read too early it must lead back, and not end the emulator.
        static const auto mending = storing_of(Pm4::SH_NOP);
        constexpr uint64_t pairs = base + 0x66000, packets = base + 0x68000, label = base + 0x69000;
        const auto mender = store(mending, 0x2800);
        ShaderMapUserData(mender, {.type = Prospero::ShaderBinaryType::kPs,
                                   .code_size_bytes = static_cast<u32>(mending.size() * sizeof(u32))});
        const std::array<u32, 2> unknown{0x3ffu, 0};
        static_assert(Pm4::SH_NUM <= 0x3ffu);
        std::memcpy(reinterpret_cast<void *>(pairs), unknown.data(), sizeof(unknown));
        const std::array<u32, 2> to_pairs{static_cast<u32>(pairs), static_cast<u32>(pairs >> 32u)};
        std::memcpy(reinterpret_cast<void *>(table), to_pairs.data(), sizeof(to_pairs));
        processor.GetShCtx().SetPsShaderBase(mender);
        const auto low = static_cast<u32>(label), high = static_cast<u32>(label >> 32u);
        const std::array<u32, 27> behind{
            KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3, 2,
            KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x28u | 5u << 8u, 1u << 29u, low, high, 1, 0, 0,
            KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13u, low, high, 1, 0xffffffffu, 4u,
            KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), to_pairs[0], to_pairs[1], 0, 1,
            KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3, 2,
            0x80000000u};
        std::memcpy(reinterpret_cast<void *>(packets), behind.data(), sizeof(behind));
        cache.EndDrawWindow();
        auto &went_back = PerfDiag::GetStats().run_goes_back;
        const auto earlier = went_back.load();
        Pm4Execution mended;
        Require(name, "list that a draw mends",
                processor.Process(mended, {reinterpret_cast<const u32 *>(packets), behind.size()}) ==
                        Pm4ProcessResult::Complete && runs->Empty(),
                "the list did not finish");
        const bool passes = g_runs_past_waits != 0 && DrawRuns::s_notes_stores;
        Require(name, "list that a draw mends", (went_back.load() != earlier) == passes,
                "it was not read too early, so nothing was tested, or it was with the setting off");
        went_back.store(earlier);
      }

      // The check of buffers that a shader writes in part: a download finds bytes that changed though they
      // should not have.
      {
        const auto address = base + 0x44000;
        const auto wrong = cache.WrongParts();
        (void)cache.ObtainBuffer(address, 0x100, true);
        cache.ExpectUnwritten(address + 0x80, 0x80);
        cache.ReadMemory(address, 0x100);
        const auto unchanged = cache.WrongParts() - wrong;
        (void)cache.ObtainBuffer(address, 0x100, true); // So that the GPU makes the fills.
        for (u32 i = 0; i < 2; ++i) cache.FillBuffer(address + 0x80 * i, 4, 5, false);
        cache.ExpectUnwritten(address + 0x80, 0x80);
        cache.ReadMemory(address, 0x100);
        Require(name, "written parts check", unchanged == 0 && cache.WrongParts() - wrong == 1,
                "a write where none was expected went unnoticed, or bytes that kept their value did not");
      }
      const char *setting = std::getenv("KYTY_LATE_CLOSES");
      Require(name, "late index pages", (bytes && strip) || (setting != nullptr && setting[0] == '0'),
              "the pages of the indices did not wait, so nothing was tested");
    });
  }
  const auto repeats = DispatchRepeats::Take();
  DispatchRepeats::g_enabled = counted;
  const auto &before = repeats.repeats[1];
  Require(name, "repeated dispatches",
          repeats.dispatches == rounds * dispatched && repeats.repeats[0].same == 0 &&
              before.same == (rounds - 1) * dispatched && before.unchanged == before.same && before.wrong == 0,
          "dispatches that repeat those of the frame before were not counted as such");
  Require(name, "noted dispatches", (PerfDiag::GetStats().dispatches_noted != 0) == (g_dispatch_runs != 0),
          "no dispatch between draws was noted, or one was with the runs off");
  std::printf("%s: other threads prepared %llu of %u stages\n", name,
              static_cast<unsigned long long>(by_threads), rounds * count * 2);
  Require(name, "use", by_threads > rounds * count / 2, "other threads prepared hardly any draw");
  Require(name, "check mode", PerfDiag::GetStats().draws_wrong == 0,
          "other threads found something else than the GPU thread");
  Require(name, "kept pipelines", PerfDiag::GetStats().pipelines_kept != 0,
          "no draw kept the pipeline of the last one, so nothing was tested");
  if (g_parallel_draws == 1 && g_worker_reads == 1 && g_look_ahead == 1 && g_finish_buffers != 2 && g_front_copies != 2) {
    const auto shorts = context.GetRenderExecutor().GetDrawCount().sums.shorts;
    std::printf("%s: %llu draws from recipes of the draw threads\n", name, static_cast<unsigned long long>(shorts));
    Require(name, "short way", shorts != 0, "no draw was recorded from a recipe that a draw thread made");
  }
  if (g_parallel_draws == 2) {
    const auto &drawn = context.GetRenderExecutor().GetDrawCount();
    const auto wrong = std::accumulate(drawn.wrong.begin(), drawn.wrong.end(), uint64_t{0});
    std::printf("%s: %llu draws could move, nothing to do for %llu, wrong %llu\n", name,
                static_cast<unsigned long long>(drawn.sums.movable),
                static_cast<unsigned long long>(drawn.sums.doubts[0]), static_cast<unsigned long long>(wrong));
    Require(name, "short test", drawn.sums.movable != 0 && wrong == 0,
            "no draw counted as one that can move, or a draw had work left that the short test did not see");
  }
  CheckLookedAhead(name, true);
  const auto passed = PerfDiag::GetStats().run_waits_noted.load(), behind = PerfDiag::GetStats().run_lists_behind.load(),
             back = PerfDiag::GetStats().run_goes_back.load();
  const bool passes = g_runs_past_waits != 0 && DrawRuns::s_notes_stores;
  Require(name, "waits in runs", (passed != 0) == passes && (behind != 0) == passes &&
                                     (back != 0) == (passes && DrawRuns::s_breaks_points != 0),
          std::to_string(passed) + " waits and " + std::to_string(behind) + " lists behind one in runs, gone back " +
              std::to_string(back) + " times");

  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Dispatches that other threads prepare, more than one run holds. Each stores its own word through a
// descriptor of its own. In the last round one dispatch stores to the descriptor of a later one of the
// same run, which was prepared before that store was recorded and has to follow the new address.
// Each also adds a texel. Every fourth names a tile mode that does not exist and gets zero for it, no
// matter which thread read its descriptor.
// Every fifth stands behind a flush and a cache wait, which end the draw window but not the run.
// gpu_words: each adds a word of its table too that the GPU wrote just before the run, but for one
// dispatch, which finds the CPU's. The threads have to leave out the word of all but that one.
void CheckDispatchRuns(VulkanHarness &vulkan, bool gpu_words = false) {
  const char *const name = gpu_words ? "DispatchRunsGpuWords" : "DispatchRuns";
  constexpr u32 by_cpu = 7;
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t lists = base + 0x10000, tables = base + 0x80000, output = base + 0x100000;
  constexpr uint64_t texture = base + 0x180000;
  constexpr u32 count = 150, rounds = 12, writer = 20, redirected = 100, spare = count, texel = 0x10000;
  const auto describes_nothing = [](u32 i) { return i % 4 == 0; };
  static_assert(writer % 4 == 0 && redirected % 4 == 0);
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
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

  // s_load_dwordx4 s[4:7], s[0:1]; s_load_dwordx8 s[8:15], s[0:1], 0x20; s_load_dword s3, s[0:1], 0x10;
  // stores s2 plus s3 plus a texel.
  static const auto code = [] {
    std::vector<u32> words{EncodeSmem0(0x02, 4, 0), EncodeSmem1(0, 125), EncodeSmem0(0x03, 8, 0),
                           EncodeSmem1(0x20, 125), EncodeSmem0(0x00, 3, 0), EncodeSmem1(0x10, 125),
                           EncodeVop1(0x01, 0, InlineU32(0)),
                           EncodeVop1(0x01, 1, InlineU32(0)), EncodeMimg0(0x00, 1), EncodeMimg1(2, 0, 2),
                           EncodeVop2(0x25, 1, 2, 2), EncodeVop2(0x25, 1, 3, 1),
                           EncodeMubuf0(0x1cu, 0, false, false),
                           EncodeMubuf1(1, 1, 0)};
    AppendEnd(&words);
    return words;
  }();
  std::memcpy(reinterpret_cast<void *>(base), code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});

  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  const auto target = [](u32 i) { return output + i * step; };
  std::fill_n(reinterpret_cast<u32 *>(texture), 0x400, texel);
  auto &prepared = PerfDiag::GetStats().dispatches_prepared;
  auto &refused = PerfDiag::GetStats().textures_refused;
  auto &waits = PerfDiag::GetStats().run_wait_ns;
  prepared = refused = 0;
  auto &noted = PerfDiag::GetStats().dispatches_noted;
  auto &misses = PerfDiag::GetStats().run_misses[1];
  noted = 0;
  for (auto &miss : misses) miss = 0;
  StartLookedAhead();
  std::chrono::nanoseconds recording{}; // Reading the packets and recording the dispatches.
  for (u32 round = 0; round < rounds; ++round) {
    const bool last = round + 1 == rounds;
    const auto value = [&](u32 i) {
      return last && i == writer ? static_cast<u32>(target(spare)) : round * 1000u + i + 1u;
    };
    std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                          static_cast<u32>(base >> 8u), static_cast<u32>(base >> 40u),
                          KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 3u << 1u};
    std::vector<u32> descriptors(count * step / sizeof(u32));
    for (u32 i = 0; i < count; ++i) {
      const auto at = last && i == writer ? tables + redirected * step : target(i);
      auto *words = descriptors.data() + i * step / sizeof(u32);
      words[0] = static_cast<u32>(at);
      words[1] = static_cast<u32>(at >> 32u);
      words[2] = 4;
      words[3] = DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u);
      words[8] = static_cast<u32>(texture >> 8u);
      words[9] = static_cast<u32>(texture >> 40u) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 20u);
      words[10] = 3u | 3u << 14u;
      words[11] = DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::ImageType::kColor2D) << 28u) |
                  (describes_nothing(i) ? 2u << 20u : 0u);
      const auto table = tables + i * step;
      if (i % 5 == 4) {
        list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x407u,
                                 KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), 0, 0, 0, 0, 0, 0, 0});
      }
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                               static_cast<u32>(table), static_cast<u32>(table >> 32u), value(i),
                               KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
    }
    // As the guest does, which waits here for what the GPU wrote.
    std::memcpy(reinterpret_cast<void *>(tables), descriptors.data(), descriptors.size() * sizeof(u32));
    context.GetGpu().SendCommandSync([&] {
      std::memcpy(reinterpret_cast<void *>(lists), list.data(), list.size() * sizeof(u32));
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 3});
      const std::span commands{reinterpret_cast<const u32 *>(lists), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      const auto start = std::chrono::steady_clock::now();
      while (ahead->TakeCounts().lists == 0 &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      // The writer's sum is an address in the last round.
      const auto word = [&](u32 i) {
        return gpu_words && i != by_cpu && !(last && i == writer) ? (round + 1u) * 0x1000000u + i : 0u;
      };
      context.GetBufferCache().EndDrawWindow(); // As before every list.
      context.GetBufferCache().ApplyHostStores();
      for (u32 i = 0; i < count; ++i) {
        if (word(i) == 0u) continue;
        (void)context.GetBufferCache().ObtainBuffer(tables + i * step + 0x10, 4, true);
        context.GetBufferCache().FillBuffer(tables + i * step + 0x10, 4, word(i), false);
      }
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      const auto began = std::chrono::steady_clock::now();
      const auto window = context.GetBufferCache().DrawWindow(), kept = PerfDiag::GetStats().run_flushes.load();
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      Require(name, "draw windows", context.GetBufferCache().DrawWindow() == window + count / 5 * 2,
              "a flush did not end its draw window, or ended two");
      Require(name, "flushes within runs",
              g_dispatch_runs == 0 || round == 0 || PerfDiag::GetStats().run_flushes.load() > kept,
              "every flush ended a run");
      if (round == 1) waits = 0;
      if (round > 1) recording += std::chrono::steady_clock::now() - began;
      ahead->End(true);
      Require(name, "run end", runs->Empty(), "a list ended with dispatches that were not recorded");
      runs->CollectCounts();
      auto &cache = context.GetBufferCache();
      std::vector<u32> actual((count + 1) * step / sizeof(u32));
      cache.ReadMemory(output, actual.size() * sizeof(u32));
      Require(name, "readback",
              LibKernel::Memory::TryReadBacking(output, actual.data(), actual.size() * sizeof(u32)),
              "the output could not be read back");
      for (u32 i = 0; i <= count; ++i) {
        // What the writer and the redirected dispatch stored in the round before is still there.
        const bool elsewhere = last && (i == writer || i == redirected);
        const u32 before = gpu_words && i != by_cpu ? round * 0x1000000u + i : 0u; // Of the last round.
        const u32 expected = i == spare ? (last ? value(redirected) + word(redirected) : 0u)
                             : elsewhere ? (round - 1u) * 1000u + i + 1u + before
                                         : value(i) + word(i) + (describes_nothing(i) ? 0u : texel);
        const auto got = actual[i * step / sizeof(u32)];
        Require(name, "stored words", got == expected,
                "round " + std::to_string(round) + " dispatch " + std::to_string(i) + " expected " +
                    Hex(expected) + ", got " + Hex(got));
      }
    });
  }
  const auto by_threads = prepared.load();
  std::printf("%s: other threads prepared %llu of %u dispatches, %.2f us each on the GPU thread, %.2f of it waiting for them\n", name,
              static_cast<unsigned long long>(by_threads), rounds * count,
              static_cast<double>(recording.count()) / 1e3 / ((rounds - 2) * count),
              static_cast<double>(waits.exchange(0)) / 1e3 / ((rounds - 2) * count));
  const char *assumes = std::getenv("KYTY_ASSUME_GPU_WORDS");
  const bool none = g_dispatch_runs == 0 || (gpu_words && assumes != nullptr && assumes[0] == '0');
  Require(name, "use", none ? by_threads <= rounds : by_threads > rounds * count / 4,
          "other threads prepared hardly any dispatch, or did with the runs off");
  uint64_t missed = 0;
  for (const auto &miss : misses) missed += miss.load();
  Require(name, "misses", by_threads + missed == noted.load(),
          fmt::format("{} dispatches noted, but {} prepared and {} with a reason why not", noted.load(), by_threads,
                      missed));
  Require(name, "refused textures", refused != 0, "no texture was refused, so nothing was tested");
  Require(name, "check mode", PerfDiag::GetStats().dispatches_wrong == 0,
          "a prepared dispatch differs from one prepared in order");
  CheckLookedAhead(name, !none);

  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// The command processor itself reads what a dispatch wrote before a flush: in turn a register list and a called
// command list, each with the value that the next dispatch stores. The first dispatch must not wait in a run
// until these were read.
void CheckListsFromRuns(VulkanHarness &vulkan) {
  constexpr const char *name = "ListsFromRuns";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t commands_at = base + 0x10000, called = base + 0x80000, output = base + 0x100000;
  constexpr u32 count = 8, rounds = 4;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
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
  // Stores s2 through s[4:7].
  std::vector<u32> code{EncodeVop1(0x01, 0, InlineU32(0)), EncodeVop1(0x01, 1, 2),
                        EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
  AppendEnd(&code);
  std::memcpy(mapped, code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  const auto registers = [](u32 i) { return i % 2 == 0; };
  // Each in a page of its own, as one that the card wrote to is not read early. The fixed ones only the processor
  // writes, so a run goes on past them.
  const auto list_of = [](u32 i) { return called + i * 0x1000u; };
  const auto fixed_of = [](u32 i) { return called + 0x10000u + i * step; };
  constexpr u32 value_register = Pm4::COMPUTE_USER_DATA_0 + 2;
  for (u32 i = 0; i < count; ++i) {
    auto *words = reinterpret_cast<u32 *>(list_of(i));
    if (!registers(i)) *words++ = KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0);
    *words = value_register;
    *reinterpret_cast<u32 *>(fixed_of(i)) = value_register;
  }
  const auto low = [](uint64_t address) { return static_cast<u32>(address); };
  const auto high = [](uint64_t address) { return static_cast<u32>(address >> 32u); };
  auto *ahead = context.GetPipelineCache().GetReadAhead();
  Require(name, "threads", ahead != nullptr && context.GetDrawRuns() != nullptr, "nothing prepares dispatches");
  auto &noted = PerfDiag::GetStats().dispatches_noted;
  auto &early = PerfDiag::GetStats().run_early_lists, &drops = PerfDiag::GetStats().run_drops;
  const bool reads_early = DrawRuns::s_reads_early;
  for (u32 round = 0; round < 2 * rounds; ++round) {
    DrawRuns::s_reads_early = round >= rounds;
    const auto value = [&](u32 i) { return round * 1000u + i + 1u; };
    std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                          low(base >> 8u), low(base >> 40u),
                          KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 8u << 1u};
    const auto stores_to = [&](uint64_t address) {
      list.insert(list.end(), {KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0 + 4, low(address),
                               high(address), 4u,
                               DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u)});
    };
    const auto dispatch = [&] {
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u,
                               KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x407u,
                               KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), 0, 0, 0, 0, 0, 0, 0});
    };
    for (u32 i = 0; i < count; ++i) {
      const auto address = list_of(i);
      list.insert(list.end(), {KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), value_register, value(i)});
      stores_to(address + (registers(i) ? 4u : 8u));
      dispatch();
      list.insert(list.end(), {KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), value_register, 0u});
      stores_to(output + i * step);
      if (registers(i)) {
        list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), low(address), high(address), 0, 1});
      } else {
        list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), low(address), high(address), 3});
      }
      dispatch();
      stores_to(output + (count + i) * step);
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), low(fixed_of(i)), high(fixed_of(i)), 0, 1});
      dispatch();
    }
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 8});
      std::memcpy(reinterpret_cast<void *>(commands_at), list.data(), list.size() * sizeof(u32));
      for (u32 i = 0; i < count; ++i) reinterpret_cast<u32 *>(fixed_of(i))[1] = value(count + i);
      auto &cache = context.GetBufferCache();
      cache.EndDrawWindow(); // As before every list.
      cache.ApplyHostStores();
      early = drops = 0;
      const auto before = noted.load();
      const std::span commands{reinterpret_cast<const u32 *>(commands_at), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      Require(name, "runs", round == 0 || g_dispatch_runs == 0 || noted.load() - before > count,
              "the dispatches that write the lists were not noted, so nothing was tested");
      Require(name, "run end", context.GetDrawRuns()->Empty(), "a list ended with dispatches that were not recorded");
      Require(name, "early lists",
              g_dispatch_runs == 0 || (DrawRuns::s_reads_early
                                           ? drops.load() != 0 && drops.load() <= count / 2 && early.load() >= count
                                           : early.load() == 0 && drops.load() == 0),
              std::to_string(early.load()) + " lists were read early in round " + std::to_string(round) + ", " +
                  std::to_string(drops.load()) + " of them changed");
      cache.ReadMemory(output, 2 * count * step);
      for (u32 i = 0; i < 2 * count; ++i) {
        u32 got = 0;
        LibKernel::Memory::TryReadBacking(output + i * step, &got, sizeof(got));
        Require(name, i >= count ? "fixed list" : registers(i) ? "register list" : "called list", got == value(i),
                "round " + std::to_string(round) + " list " + std::to_string(i) + " expected " + Hex(value(i)) +
                    ", got " + Hex(got));
      }
    });
  }
  DrawRuns::s_reads_early = reads_early;
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Labels and short stores of the command processor between dispatches of one run. Each word is written twice, by a
// dispatch and by a packet, in both orders: the later one has to win. Lists of registers and called lists that such
// a packet has just written are read with the new words. All of it with the stores noted, and each ending the run.
void CheckStoresInRuns(VulkanHarness &vulkan) {
  constexpr const char *name = "StoresInRuns";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t commands_at = base + 0x10000, called = base + 0x80000, output = base + 0x100000;
  constexpr u32 cases = 24, kinds = 6, behind = DrawRuns::DrawsPerPart + 8, rounds = 3;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  {
    // The vertex tables of a draw: 256 attributes and 32 buffers, at the addresses in its registers.
    const auto draw = std::make_unique<NotedDraw>();
    auto &info = draw->state.vertex_info[0];
    const auto reads = [&](uint64_t address, uint64_t bytes) {
      return DrawRuns::ReadsVertexTables(*draw, {address, bytes});
    };
    Require(name, "no vertex tables", !reads(0, 4), "a draw without vertex tables has some");
    info.has_dynamic_vertex_fetch = true;
    info.fetch_attrib_reg = 8;
    info.fetch_buffer_reg = 10;
    for (const auto &[reg, value] : {std::pair{8u, 0x1000u}, {9u, 2u}, {10u, 0x8000u}, {11u, 2u}}) {
      draw->shaders.SetGsUserSgpr(reg, value);
    }
    Require(name, "vertex tables",
            reads(0x200001000ull, 4) && reads(0x2000013fcull, 4) && !reads(0x200001400ull, 4) &&
                !reads(0x200000ffcull, 4) && reads(0x2000081f0ull, 16) && !reads(0x200008200ull, 4) &&
                !reads(0x200001000ull, 0),
            "a store to the vertex tables of a draw was missed, or one beside them was not");
  }
  RenderContext context(vulkan.RuntimeContext());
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
  // Stores s2 through s[4:7].
  std::vector<u32> code{EncodeVop1(0x01, 0, InlineU32(0)), EncodeVop1(0x01, 1, 2),
                        EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
  AppendEnd(&code);
  std::memcpy(mapped, code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  constexpr u32 value_register = Pm4::COMPUTE_USER_DATA_0 + 2;
  const auto low = [](uint64_t address) { return static_cast<u32>(address); };
  const auto high = [](uint64_t address) { return static_cast<u32>(address >> 32u); };
  auto *ahead = context.GetPipelineCache().GetReadAhead();
  Require(name, "threads", ahead != nullptr && context.GetDrawRuns() != nullptr, "nothing prepares dispatches");
  const bool notes = DrawRuns::s_notes_stores;
  for (u32 round = 0; round < 2 * rounds; ++round) {
    DrawRuns::s_notes_stores = round >= rounds;
    const auto value = [&](u32 i) { return round * 1000u + i + 1u; };
    std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                          low(base >> 8u), low(base >> 40u),
                          KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 8u << 1u};
    const auto stores_to = [&](uint64_t address) {
      list.insert(list.end(), {KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0 + 4, low(address),
                               high(address), 4u,
                               DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u)});
    };
    const auto dispatch = [&](uint64_t address, u32 word) {
      stores_to(address);
      list.insert(list.end(), {KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), value_register, word,
                               KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
    };
    const auto write = [&](uint64_t address, std::initializer_list<u32> words) {
      list.insert(list.end(), {KYTY_PM4(4u + static_cast<u32>(words.size()), Pm4::IT_WRITE_DATA, 0), 0x100u,
                               low(address), high(address)});
      list.insert(list.end(), words);
    };
    const auto label = [&](uint64_t address, u32 word) {
      list.insert(list.end(), {KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x28u | 5u << 8u, 1u << 29u, low(address),
                               high(address), word, 0, 0});
    };
    for (u32 i = 0; i < cases; ++i) {
      const auto at = output + i * step, words = called + i * step;
      dispatch(output + (cases + i) * step, value(i)); // So that a run is open.
      switch (i % kinds) {
        case 0: dispatch(at, 1u), write(at, {value(i)}); break;
        case 1: write(at, {1u}), dispatch(at, value(i)); break;
        case 2: dispatch(at, 1u), label(at, value(i)); break;
        case 3: label(at, 1u), dispatch(at, value(i)); break;
        default: {
          const bool registers = i % kinds == 4;
          dispatch(at, 1u); // Leaves other registers behind.
          if (registers) {
            write(words, {value_register, value(i)});
            list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), low(words), high(words), 0, 1});
          } else {
            write(words, {KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), value_register, value(i)});
            list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), low(words), high(words), 3});
          }
          list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
        }
      }
    }
    // More dispatches behind a label than it waits for.
    dispatch(output + 2 * cases * step, 1u);
    label(output + 2 * cases * step, value(2 * cases));
    for (u32 i = 1; i <= behind; ++i) dispatch(output + (2 * cases + i) * step, value(2 * cases + i));
    // A wait for a label that is noted, and a dispatch that a run could go on with.
    constexpr uint64_t awaited = output + (2 * cases + 1 + behind) * step;
    label(awaited, value(0));
    list.insert(list.end(), {KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13u, low(awaited), high(awaited), value(0),
                             0xffffffffu, 4u});
    dispatch(output + 2 * cases * step + step, value(2 * cases + 1));
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 8});
      std::memcpy(reinterpret_cast<void *>(commands_at), list.data(), list.size() * sizeof(u32));
      auto &cache = context.GetBufferCache();
      cache.EndDrawWindow(); // As before every list.
      cache.ApplyHostStores();
      auto &stores = PerfDiag::GetStats().run_stores;
      stores = 0;
      auto &waits = PerfDiag::GetWriteHistory().wait_ends;
      waits = {};
      const std::span commands{reinterpret_cast<const u32 *>(commands_at), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      Require(name, "run end", context.GetDrawRuns()->Empty(), "a list ended with dispatches that were not recorded");
      // The first round finds the shader. A store behind a dispatch that is not noted has no run to wait in.
      Require(name, "stores noted",
              g_dispatch_runs == 0 || round == 0 ||
                  (DrawRuns::s_notes_stores ? stores.load() == cases + 2u : stores.load() == 0u),
              "noted " + std::to_string(stores.load()) + " stores in round " + std::to_string(round));
      using Wait = PerfDiag::WriteHistory::WaitState;
      const u32 through = waits[1].states[static_cast<size_t>(Wait::ByStore)];
      Require(name, "waits that hold",
              g_dispatch_runs == 0 || round == 0 ||
                  (through == (DrawRuns::s_notes_stores && g_runs_past_waits == 0 ? 1u : 0u) &&
                   waits[1].same_kind == through &&
                   waits[1].items[1] == through && waits[1].wrong == 0),
              std::to_string(through) + " waits for a noted label in round " + std::to_string(round));
      constexpr u32 count = 2 * cases + 1 + behind;
      cache.ReadMemory(output, count * step);
      for (u32 i = 0; i < count; ++i) {
        u32 got = 0;
        LibKernel::Memory::TryReadBacking(output + i * step, &got, sizeof(got));
        const auto wanted = value(i >= cases && i < 2 * cases ? i - cases : i);
        Require(name, "order", got == wanted,
                "round " + std::to_string(round) + " word " + std::to_string(i) + " expected " + Hex(wanted) +
                    ", got " + Hex(got));
      }
    });
  }
  DrawRuns::s_notes_stores = notes;
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Runs of dispatches that go on past a WAIT_REG_MEM: for a label of their own, for memory that the processor wrote
// before, for a word that a dispatch of the run changes, and with register lists behind it that a dispatch or a
// packet writes. And waits that do not hold yet, until the processor or another list stores: what comes behind one
// must not run before.
void CheckRunsPastWaits(VulkanHarness &vulkan) {
  constexpr const char *name = "RunsPastWaits";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t commands_at = base + 0x10000, memory = base + 0x80000, output = base + 0x100000;
  constexpr u32 rounds = 4, outputs = 9;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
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
  // Stores s2 through s[4:7].
  std::vector<u32> code{EncodeVop1(0x01, 0, InlineU32(0)), EncodeVop1(0x01, 1, 2),
                        EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
  AppendEnd(&code);
  std::memcpy(mapped, code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  constexpr u32 value_register = Pm4::COMPUTE_USER_DATA_0 + 2;
  const auto low = [](uint64_t address) { return static_cast<u32>(address); };
  const auto high = [](uint64_t address) { return static_cast<u32>(address >> 32u); };
  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  const int past = g_runs_past_waits;
  for (u32 round = 0; round < 3 * rounds; ++round) {
    g_runs_past_waits = static_cast<int>(round / rounds);
    const auto value = [&](u32 i) { return round * 100u + i + 10u; };
    const auto out = [&](u32 i) { return output + i * step; };
    const auto word = [&](u32 i) { return memory + i * 0x1000; }; // Each on a page of its own.
    std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO, low(base >> 8u), low(base >> 40u),
                          KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 8u << 1u};
    const auto stores_to = [&](uint64_t address) {
      list.insert(list.end(), {KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0 + 4, low(address),
                               high(address), 4u,
                               DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u)});
    };
    const auto dispatch = [&](uint64_t address, u32 stored) {
      stores_to(address);
      list.insert(list.end(), {KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), value_register, stored,
                               KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
    };
    const auto write = [&](uint64_t address, std::initializer_list<u32> words) {
      list.insert(list.end(), {KYTY_PM4(4u + static_cast<u32>(words.size()), Pm4::IT_WRITE_DATA, 0), 0x100u,
                               low(address), high(address)});
      list.insert(list.end(), words);
    };
    const auto label = [&](uint64_t address, u32 stored) {
      list.insert(list.end(), {KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x28u | 5u << 8u, 1u << 29u, low(address),
                               high(address), stored, 0, 0});
    };
    // function: 3 for equal, 4 for not equal.
    const auto wait = [&](uint64_t address, u32 function, u32 reference) {
      list.insert(list.end(), {KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x10u | function, low(address), high(address),
                               reference, 0xffffffffu, 4u});
    };
    const auto from_list = [&](uint64_t registers, uint64_t address) {
      stores_to(address);
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), low(registers), high(registers), 0, 1,
                               KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
    };
    dispatch(out(0), value(0)), label(word(0), value(0)), wait(word(0), 3, value(0)), dispatch(out(1), value(1));
    wait(word(1), 3, 1), dispatch(out(2), value(2)); // Memory that is ready.
    dispatch(word(2), 2), wait(word(2), 4, 0), dispatch(out(3), value(3)); // It holds before and after the change.
    dispatch(word(3) + 4, value(4)), label(word(0), 1), wait(word(0), 3, 1), from_list(word(3), out(4));
    write(word(4), {1}), write(word(4), {value(5)}), wait(word(4), 3, value(5)), dispatch(out(5), value(5));
    write(word(5), {value_register, value(6)}), label(word(0), 2), wait(word(0), 3, 2), from_list(word(5), out(6));
    dispatch(out(7), value(7)), wait(word(6), 3, value(0)), dispatch(out(8), value(8)); // Not yet.
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 8});
      auto &cache = context.GetBufferCache();
      const auto read = [&](uint64_t address) {
        u32 got = 0;
        cache.ReadMemory(address, sizeof(got));
        LibKernel::Memory::TryReadBacking(address, &got, sizeof(got));
        return got;
      };
      const auto set = [&](uint64_t address, u32 stored) {
        (void)read(address);
        std::memcpy(reinterpret_cast<void *>(address), &stored, sizeof(stored));
      };
      set(word(1), 1), set(word(2), 1), set(word(3), value_register), set(word(3) + 4, 3), set(word(6), 0);
      for (u32 i = 0; i < outputs; ++i) set(out(i), 0);
      std::memcpy(reinterpret_cast<void *>(commands_at), list.data(), list.size() * sizeof(u32));
      cache.EndDrawWindow(); // As before every list.
      cache.ApplyHostStores();
      auto &stats = PerfDiag::GetStats();
      stats.run_waits_noted = stats.run_goes_back = 0;
      const std::span commands{reinterpret_cast<const u32 *>(commands_at), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      const auto first = processor.Process(execution, commands);
      ahead->End(false);
      const std::string at = " in round " + std::to_string(round);
      Require(name, "wait that does not hold", first == Pm4ProcessResult::Blocked && runs->Empty(),
              "the list went on, or left dispatches noted" + at);
      Require(name, "behind the wait", read(out(7)) == value(7) && read(out(8)) == 0,
              "a dispatch behind the wait ran, or the one before did not" + at);
      const auto noted = stats.run_waits_noted.load(), back = stats.run_goes_back.load();
      Require(name, "waits noted",
              g_dispatch_runs == 0 || round == 0 || (g_runs_past_waits == 0 ? noted == 0 && back == 0
                                                                            : noted >= 6 && back != 0),
              std::to_string(noted) + " noted, gone back " + std::to_string(back) + " times" + at);
      if (round % 2 == 0) {
        set(word(6), value(0));
      } else {
        const std::array<u32, 5> store{KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0x100u, low(word(6)), high(word(6)),
                                       value(0)};
        CommandProcessor other(context, 0);
        other.BufferInit();
        Pm4Execution others;
        Require(name, "other list", other.Process(others, store) == Pm4ProcessResult::Complete, "it did not finish");
      }
      ahead->Begin(submitted.get());
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets" + at);
      ahead->End(true);
      Require(name, "run end", runs->Empty(), "a list ended with dispatches that were not recorded" + at);
      for (u32 i = 0; i < outputs; ++i) {
        const auto got = read(out(i));
        Require(name, "order", got == value(i),
                "word " + std::to_string(i) + " expected " + Hex(value(i)) + ", got " + Hex(got) + at);
      }
    });
  }
  g_runs_past_waits = past;
  Require(name, "check mode", PerfDiag::GetStats().dispatches_wrong == 0,
          "what was prepared behind a wait is not what is found at its turn");
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Four dispatches in a row share a table of which the GPU wrote two parts: an address that the shader loads
// from, which the host needs too and reads back for the first of them, and a word far from it, which stays
// with the GPU. The other three can be prepared by threads. In check mode each difference counts that is
// planted in what they prepared: nothing the GPU thread read back itself may hide it.
void CheckRunsWithHostWords(VulkanHarness &vulkan) {
  constexpr const char *name = "DispatchRunsHostWords";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x400000, step = 0x40;
  constexpr uint64_t lists = base + 0x10000, tables = base + 0x100000, output = base + 0x200000;
  constexpr uint64_t leaves = base + 0x300000;
  constexpr u32 distant = 0x20000, count = 120, shared = 4, rounds = 14;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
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
  // s_load_dwordx2 s[8:9], s[0:1]; s_load_dword s10, s[0:1], distant; global_load_dword v1, v0, s[8:9];
  // v1 += s10; stores v1 through s[4:7].
  static const auto code = [] {
    std::vector<u32> words{EncodeSmem0(0x01, 8, 0), EncodeSmem1(0, 125), EncodeSmem0(0x00, 10, 0),
                           EncodeSmem1(distant, 125), EncodeVop1(0x01, 0, InlineU32(0)),
                           EncodeFlat0(0x0c, 2), EncodeFlat1(1, 8, 0, 0), EncodeVop2(0x25, 1, 10, 1),
                           EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
    AppendEnd(&words);
    return words;
  }();
  std::memcpy(mapped, code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                        static_cast<u32>(base >> 8u), static_cast<u32>(base >> 40u),
                        KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 8u << 1u};
  for (u32 i = 0; i < count; ++i) {
    const auto table = tables + i / shared * step, target = output + i * step;
    list.insert(list.end(), {KYTY_PM4(10, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                             static_cast<u32>(table), static_cast<u32>(table >> 32u), 0u, 0u,
                             static_cast<u32>(target), static_cast<u32>(target >> 32u), 4u,
                             DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u),
                             KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
  }
  std::memcpy(reinterpret_cast<void *>(lists), list.data(), list.size() * sizeof(u32));
  for (u32 i = 0; i < 0x1000; ++i) reinterpret_cast<u32 *>(leaves)[i] = 100000u + i;
  auto &prepared = PerfDiag::GetStats().dispatches_prepared;
  auto &wrong = PerfDiag::GetStats().dispatches_wrong;
  const auto wrong_before = wrong.load();
  u32 late = 0, planted = 0, counted = 0; // In the last rounds, when the words are known.
  const auto prepared_before = prepared.load();
  const bool counts_repeats = std::exchange(DispatchRepeats::g_enabled, true);
  DispatchRepeats::EndFrame();
  (void)DispatchRepeats::Take();
  for (u32 round = 0; round < rounds; ++round) {
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 8});
      DispatchRepeats::EndFrame();
      auto &cache = context.GetBufferCache();
      const std::span commands{reinterpret_cast<const u32 *>(lists), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      const auto start = std::chrono::steady_clock::now();
      while (ahead->TakeCounts().lists == 0 && std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      // The same address each time: what the threads read before it is read back is right, then.
      const auto leaf = [&](u32 table) { return 40u + table; };
      const auto word = [&](u32 table) { return (round + 1u) * 0x1000000u + table; };
      const auto write = [&](uint64_t address, u32 value) {
        (void)cache.ObtainBuffer(address, 4, true);
        cache.FillBuffer(address, 4, value, false);
      };
      for (u32 table = 0; table < count / shared; ++table) {
        const auto pointer = leaves + leaf(table) * sizeof(u32);
        write(tables + table * step, static_cast<u32>(pointer));
        write(tables + table * step + 4, static_cast<u32>(pointer >> 32u));
        write(tables + table * step + distant, word(table));
      }
      const bool plants = round + 1 == rounds;
      DrawRunsTestAccess::PlantDifference(*runs, plants);
      const auto before = prepared.load();
      const auto wrong_now = wrong.load();
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      DrawRunsTestAccess::PlantDifference(*runs, false);
      if (round + 3 >= rounds && !plants) late += static_cast<u32>(prepared - before);
      if (plants) {
        planted = static_cast<u32>(prepared - before);
        counted = static_cast<u32>(wrong - wrong_now);
        wrong = wrong_now;
      }
      runs->CollectCounts();
      for (u32 i = 0; i < count; ++i) {
        u32 got = 0;
        cache.ReadMemory(output + i * step, sizeof(got));
        LibKernel::Memory::TryReadBacking(output + i * step, &got, sizeof(got));
        const u32 expected = 100000u + leaf(i / shared) + word(i / shared);
        Require(name, "stored words", got == expected,
                "round " + std::to_string(round) + " dispatch " + std::to_string(i) + " expected " +
                    Hex(expected) + ", got " + Hex(got));
      }
    });
  }
  const auto repeats = DispatchRepeats::Take();
  DispatchRepeats::g_enabled = counts_repeats;
  Require(name, "repeated dispatches",
          repeats.dispatches == rounds * count && repeats.repeats[1].same > rounds * count / 2 &&
              repeats.prepared == prepared - prepared_before,
          "dispatches, repeated ones or those that other threads prepared were not counted right");
  std::printf("%s: repeats of the round before: %u, unchanged %u, held by stamps %u, with words %u, wrong %u, reads "
              "unknown %u\n",
              name, repeats.repeats[1].same, repeats.repeats[1].unchanged, repeats.repeats[1].stamped,
              repeats.repeats[1].held, repeats.repeats[1].wrong, repeats.repeats[1].unread);
  std::printf("%s: other threads prepared %u of %u late dispatches, %u of %u planted differences counted\n", name,
              late, 2 * count, counted, planted);
  const char *assumes = std::getenv("KYTY_ASSUME_GPU_WORDS");
  Require(name, "use", g_dispatch_runs == 0 || (assumes != nullptr && assumes[0] == '0') || late > count,
          "dispatches that share a table were not prepared by other threads");
  Require(name, "check mode", wrong == wrong_before, "a prepared dispatch differs from one prepared in order");
  Require(name, "planted difference", counted == (g_dispatch_runs == 2 ? planted : 0u),
          "the check mode did not count a planted difference");
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Dispatches whose descriptors the GPU wrote just before them, so that the host has to wait for these. The
// GPU thread does the first of each draw window itself and the others are noted, unless something else in the
// window may have written descriptors. One that a noted dispatch writes for a later one of the same run is
// waited for in place, and then none is noted for a while. Every word must be where its descriptor says.
void CheckReadbackRuns(VulkanHarness &vulkan) {
  constexpr const char *name = "ReadbackRuns";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t other = base + 0x1000, lists = base + 0x10000, list_step = 0x700;
  // Half of the tables lie behind a border of the windows in which memory is read back, and on other pages.
  constexpr uint64_t border = base + 0x100000, plain = base + 0x90000, output = base + 0x180000;
  constexpr u32 windows = 64; // As in PipelineCache::DispatchWaited.
  // The writer is right before the one it writes for, and both so early that nothing is submitted in between.
  constexpr u32 count = 40, writer = 10, moved = writer + 1;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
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
  // s_load_dword s3, s[0:1], 0x10; s_load_dwordx4 s[4:7], s[0:1]; stores s2 plus s3, which is zero and could be
  // left to the GPU. The other one is another program that does the same.
  for (const auto address : {base, other}) {
    std::vector<u32> code{EncodeSmem0(0x00, 3, 0), EncodeSmem1(0x10, 125), EncodeSmem0(0x02, 4, 0),
                          EncodeSmem1(0, 125), EncodeVop1(0x01, 0, InlineU32(0)), EncodeVop1(0x01, 1, 2),
                          EncodeVop2(0x25, 1, 3, 1), EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
    if (address == other) code.insert(code.begin(), EncodeVop1(0x01, 2, InlineU32(1)));
    AppendEnd(&code);
    std::memcpy(reinterpret_cast<void *>(address), code.data(), code.size() * sizeof(u32));
    ShaderMapUserData(address, {.type = Prospero::ShaderBinaryType::kCs,
                                .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  }
  const auto table_of = [](u32 i) { return border - count / 2 * step + i * step; };
  // Each has two places to store to, in turn, so that an old descriptor shows.
  const auto target = [](u32 i, u32 turn) { return output + i * step + (turn & 1u) * 0x20u; };
  const auto describe = [](uint64_t table, uint64_t at) {
    const std::array<u32, 4> words{static_cast<u32>(at), static_cast<u32>(at >> 32u), 4u,
                                   DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u)};
    std::memcpy(reinterpret_cast<void *>(table), words.data(), sizeof(words));
  };
  for (u32 i = 0; i < count; ++i) describe(table_of(i), target(i, 0));
  describe(plain, table_of(moved));

  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  auto &stats = PerfDiag::GetStats();
  const auto wrong_before = stats.dispatches_wrong.load();
  stats.dispatches_prepared = 0;
  // Between: another program writes a descriptor there. Own: a dispatch of the run itself does.
  enum class Writes { None, Before, Between, Own };
  const auto saved = std::exchange(g_note_readbacks, 2);
  u32 round = 0, turn = 0;
  auto &misses = stats.run_misses[1];
  auto &in_place = stats.wait_count[static_cast<size_t>(PerfDiag::WaitReason::SrtWalkerFault)];
  u32 noted = 0, no_tables = 0, changed = 0, waits_in_place = 0, left_words = 0; // Of the last list.
  uint64_t prepared = 0;
  // How many of the threads' own reads for the program failed lately, as last seen after the last list and before it: at 32
  // each tries only every 16th. It is seen only if the GPU thread did a stage itself, else -1 or as before.
  int own_misses = -1, own_misses_before = -1;
  // Runs a list in a window of its own, and returns how many of its dispatches were noted and how many of
  // those waited for unfinished work. Without the helper, the threads that prepare have to read all tables.
  const auto run = [&](const char *check, u32 dispatches, Writes writes, bool helped = true) {
    std::pair<uint64_t, uint64_t> counts;
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      round++;
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 3});
      auto &cache = context.GetBufferCache();
      const auto old_turn = turn;
      turn += writes != Writes::None ? 1u : 0u;
      const bool late = writes == Writes::Between || writes == Writes::Own;
      const auto value = [&](u32 i) {
        return writes == Writes::Own && i == writer ? static_cast<u32>(target(moved, turn)) : round * 1000u + i + 1u;
      };
      std::vector<u32> list;
      const auto program = [&](uint64_t address) {
        list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                                 static_cast<u32>(address >> 8u), static_cast<u32>(address >> 40u),
                                 KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 3u << 1u});
      };
      const auto dispatch = [&](uint64_t table, u32 word) {
        list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                                 static_cast<u32>(table), static_cast<u32>(table >> 32u), word,
                                 KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
      };
      program(base);
      for (u32 i = 0; i < dispatches; ++i) {
        if (writes == Writes::Between && i == writer) {
          program(other);
          dispatch(plain, static_cast<u32>(target(moved, turn)));
          program(base);
        }
        dispatch(table_of(i), value(i));
      }
      const auto address = lists + (round - 1u) * list_step;
      Require(name, check, list.size() * sizeof(u32) <= list_step && address + list_step <= plain,
              "the lists do not fit");
      std::memcpy(reinterpret_cast<void *>(address), list.data(), list.size() * sizeof(u32));

      cache.EndDrawWindow(); // As before every list.
      cache.ApplyHostStores();
      if (writes != Writes::None) {
        for (u32 i = 0; i < count; ++i) {
          const auto at = late && i == moved                    ? target(i, old_turn)
                          : writes == Writes::Own && i == writer ? table_of(moved)
                                                                 : target(i, turn);
          (void)cache.ObtainBuffer(table_of(i), 4, true);
          cache.FillBuffer(table_of(i), 4, static_cast<u32>(at), false);
        }
      }
      if (writes == Writes::Before) {
        // One write of all tables, as a dispatch makes it.
        for (u32 i = 0; i < count; ++i) (void)cache.ObtainBuffer(table_of(i), step, true);
      }
      stats.readbacks_noted = stats.readbacks_waited = stats.dispatches_noted = 0;
      for (auto &miss : misses) miss = 0;
      const auto faults = in_place.load();
      stats.gpu_srt_words = 0;
      const std::span commands{reinterpret_cast<const u32 *>(address), list.size()};
      const auto prepared_before = stats.dispatches_prepared.load();
      const auto submitted = helped ? ahead->Submit(0, commands) : nullptr;
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      auto result = processor.Process(execution, commands);
      const auto start = std::chrono::steady_clock::now();
      while (result == Pm4ProcessResult::Blocked &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        result = processor.Process(execution, commands);
      }
      ahead->End(true);
      Require(name, check, result == Pm4ProcessResult::Complete && runs->Empty(),
              "the list did not come to its end");
      runs->CollectCounts();
      counts = {stats.readbacks_noted.exchange(0), stats.readbacks_waited.exchange(0)};
      noted = static_cast<u32>(stats.dispatches_noted.load());
      no_tables = static_cast<u32>(misses[static_cast<size_t>(PerfDiag::RunMiss::NoTables)].load());
      changed = static_cast<u32>(misses[static_cast<size_t>(PerfDiag::RunMiss::Words)].load());
      waits_in_place = static_cast<u32>(in_place.load() - faults);
      left_words = static_cast<u32>(stats.gpu_srt_words.load());
      prepared = stats.dispatches_prepared.load() - prepared_before;
      own_misses_before = own_misses;
      if (const auto unserved = ahead->TakeUnserved(); !unserved.empty()) {
        own_misses = static_cast<int>(std::ranges::max(unserved, {}, &TableReadAhead::Unserved::own_misses).own_misses);
      }
      cache.ReadMemory(output, count * step);
      for (u32 i = 0; i < dispatches; ++i) {
        if (writes == Writes::Own && i == writer) continue; // It stored the descriptor.
        u32 got = 0;
        LibKernel::Memory::TryReadBacking(target(i, turn), &got, sizeof(got));
        Require(name, check, got == value(i),
                "dispatch " + std::to_string(i) + " expected " + Hex(value(i)) + ", got " + Hex(got));
      }
      // The next list finds the descriptor of the writer as the others.
      if (writes == Writes::Own) {
        (void)cache.ObtainBuffer(table_of(writer), 4, true);
        cache.FillBuffer(table_of(writer), 4, static_cast<u32>(target(writer, turn)), false);
      }
    });
    return counts;
  };
  using Counts = std::pair<uint64_t, uint64_t>;
  const auto expect = [&](const char *check, Counts got, uint64_t noted, uint64_t waited) {
    const Counts wanted = g_dispatch_runs == 0 ? Counts{} : Counts{noted, waited};
    Require(name, check, got == wanted,
            fmt::format("{} dispatches were noted and {} waited, instead of {} and {}", got.first, got.second,
                        wanted.first, wanted.second));
  };
  const auto seen_misses = [&] {
    return fmt::format("; own misses last seen: {}, before that list {}", own_misses, own_misses_before);
  };
  // Of the last list the threads could read all tables that they were to, nobody waited in place, and no word
  // was left to the GPU, which costs a copy.
  const auto expect_readable = [&](const char *check) {
    Require(name, check, no_tables == 0 && changed == 0 && waits_in_place == 0 && left_words == 0,
            fmt::format("other threads could not read the tables of {} dispatches and read {} too early, {} reads "
                        "waited in place, and {} words were left to the GPU",
                        no_tables, changed, waits_in_place, left_words) + seen_misses());
  };
  const auto sit_out = [&] {
    for (u32 i = 1; i < windows && g_dispatch_runs != 0; ++i) {
      expect("sits out", run("sits out", i == 1 ? count : 2, Writes::None), 0, 0);
    }
  };
  // Nothing tells before that the program waits. So in the first list with GPU-written descriptors all are noted,
  // as those of any program, and the first waits in place. Only from then on it is known.
  expect("first list", run("first list", count, Writes::None), 0, 0);
  expect("found to wait", run("found to wait", count, Writes::Before), 0, 1);
  Require(name, "found to wait", g_dispatch_runs == 0 || noted == count, "the program was known to wait before");
  sit_out();
  // The threads failed at the tables of that list and read few of the next one, until some were right again.
  expect("after sitting out", run("after sitting out", count, Writes::Before), count - 1, 0);
  // They try only now and then after so many failures, and what the helper reads does not end that. Without it one
  // of their tries is due after 45 dispatches at the latest, and each table read then takes back four failures.
  if (g_dispatch_runs != 0 && g_worker_reads != 0) {
    bool recovered = false;
    for (u32 i = 0; i < 8 && !recovered; ++i) {
      expect("recovers", run("recovers", count, Writes::Before, false), count - 1, 0);
      recovered = no_tables == 0 && prepared != 0;
    }
    Require(name, "recovers", recovered,
            fmt::format("without the helper, other threads could still not read the tables of {} dispatches, and "
                        "prepared {}", no_tables, prepared) + seen_misses());
  }
  for (u32 i = 0; i < 6; ++i) {
    expect("written before the window", run("written before the window", count, Writes::Before), count - 1, 0);
    expect_readable("written before the window");
    expect("next window", run("next window", count, Writes::None), count - 1, 0);
    expect_readable("next window");
  }
  Require(name, "use", g_dispatch_runs == 0 || stats.dispatches_prepared != 0,
          "other threads prepared none of the dispatches");
  // The nine after the first; the one that follows the writer and all later ones do not stay in the list.
  expect("written in between", run("written in between", count, Writes::Between), writer - 1, 0);
  expect("after that window", run("after that window", count, Writes::None), count - 1, 0);
  expect("written by the run", run("written by the run", count, Writes::Own), count - 1, 1);
  sit_out();
  expect("noted again", run("noted again", count, Writes::Before), count - 1, 0);
  g_note_readbacks = 0;
  expect("turned off", run("turned off", count, Writes::Before), 0, 0);
  // Without the switch 16 windows in a row without a wait end it, as in PipelineCache::DispatchDone, and the next
  // wait brings it back at once. After a second without one, a single window is enough.
  const auto expect_noted = [&](const char *check, u32 wanted) {
    Require(name, check, noted == (g_dispatch_runs == 0 ? 0u : wanted),
            fmt::format("{} dispatches were noted instead of {}", noted, wanted));
  };
  for (u32 i = 0; i < 17; ++i) {
    (void)run("clean windows", 2, Writes::None);
    if (i < 15) expect_noted("clean windows", 0);
  }
  (void)run("released", count, Writes::None);
  expect_noted("released", count);
  (void)run("late read", count, Writes::Before);
  expect_noted("late read", count);
  (void)run("after a late read", count, Writes::None);
  expect_noted("after a late read", 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  (void)run("rare late read", count, Writes::Before);
  expect_noted("rare late read", 0);
  for (u32 i = 0; i < 2; ++i) (void)run("one clean window", 2, Writes::None);
  (void)run("after a rare late read", count, Writes::None);
  expect_noted("after a rare late read", count);
  (void)run("late once more", count, Writes::Before); // The rest expects a program that waits.
  g_note_readbacks = 1;
  const auto all = run("all noted", count, Writes::Before);
  Require(name, "all noted", all.first == (g_dispatch_runs == 0 ? 0u : count), "a dispatch was not noted");
  std::printf("%s: with all noted, other threads could not read the tables of %u of %u dispatches and read %u too "
              "early, %u reads waited in place, %u words were left to the GPU\n",
              name, no_tables, count, changed, waits_in_place, left_words);
  g_note_readbacks = saved;
  Require(name, "check mode", stats.dispatches_wrong == wrong_before,
          "a prepared dispatch differs from one prepared in order");
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Patches whose draw arguments only the GPU has. It draws them as they are drawn when the CPU reads the
// arguments, with the offsets of each record, several records and instances and a count in memory, and
// nothing is read back. Where the CPU has to read them the queue is suspended meanwhile.
void CheckIndirectPatches(VulkanHarness &vulkan) {
  constexpr const char *name = "IndirectPatches";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000;
  constexpr uint64_t lists = base + 0x10000, indices = base + 0x20000, records = base + 0x80000;
  constexpr uint64_t draw_count = base + 0xa0000, target = base + 0x100000;
  constexpr u32 side = 32, stride = 32, max_records = 4;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  Config::Load({.printf_direction = Config::LogDirection::Silent, .tessellation_enabled = true});
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  constexpr std::array<u32, 8> index_data{2, 3, 4, 5, 0, 1, 2, 3};
  std::memcpy(reinterpret_cast<void *>(indices), index_data.data(), sizeof(index_data));
  LibKernel::Memory::InstallGpuResources(&context);

  // Gives each control point its vertex number + s8 and its instance number + s9.
  static const std::vector<u32> local{
      EncodeVop2(0x25, 2, 8, 2), EncodeVop2(0x25, 5, 9, 5), EncodeVop2(0x0b, 16, 255u, 3), 16u,
      EncodeDs0(0x0e, (1u << 8u) | 0u), EncodeDs1Ex(0, 5, 2, 16), EncodeSop1(0x20, 0, 6), 0xffffffffu};
  // Every factor is 1 + vertex + 4 * instance of the first control point. The second one adds its own s8.
  const auto make_control = [](bool reads_offset) {
    std::vector<u32> code;
    AppendVop3(&code, 0x148, 16, Vgpr(1), InlineU32(8), InlineU32(5)); // Control point.
    AppendVop3(&code, 0x148, 18, Vgpr(1), InlineU32(0), InlineU32(8)); // Patch.
    code.insert(code.end(), {EncodeVop2(0x1a, 17, InlineU32(4), 16), EncodeDs0(0x37, (1u << 8u) | 0u),
                             EncodeDs1Ex(10, 0, 0, 17)});
    AppendVop3(&code, 0x346, 12, Vgpr(11), InlineU32(2), Vgpr(10));
    code.push_back(EncodeVop2(0x25, 12, InlineU32(1), 12));
    if (reads_offset) code.push_back(EncodeVop2(0x25, 12, 8, 12));
    code.insert(code.end(), {EncodeVop1(0x06, 12, Vgpr(12)), EncodeMubuf0(0x1c, 0),
                             EncodeMubuf1(16, 2, 17, 2), EncodeVopc(0xd4, InlineU32(1), 16),
                             EncodeVop2(0x0b, 4, InlineU32(24), 18)});
    for (const u32 reg : {0u, 1u, 2u, 3u, 6u, 7u}) code.push_back(EncodeVop1(0x01, reg, Vgpr(12)));
    code.insert(code.end(), {EncodeMubuf0(0x1e), EncodeMubuf1(0, 2, 4, 4), EncodeMubuf0(0x1d, 16),
                             EncodeMubuf1(6, 2, 4, 4)});
    AppendEnd(&code);
    return code;
  };
  static const std::array controls{make_control(false), make_control(true)};
  // U^2 is interpolated between the vertices, so each pixel tells the number of segments.
  static const auto evaluation = [] {
    std::vector<u32> code{EncodeVop2(0x03, 0, Vgpr(5), 5), EncodeVop2(0x03, 0, 243u, 0),
                          EncodeVop2(0x03, 1, Vgpr(6), 6), EncodeVop2(0x03, 1, 243u, 1),
                          EncodeVop2(0x08, 2, Vgpr(5), 5)};
    AppendVMovU32(&code, 3, 0);
    AppendVMovLiteral(&code, 4, 0x3f800000u);
    code.insert(code.end(), {EncodeExp0(0x0c, 0xf), EncodeExp1(0, 1, 3, 4), EncodeExp0(0x20, 0xf),
                             EncodeExp1(2, 3, 3, 4)});
    AppendEnd(&code);
    return code;
  }();
  static const auto pixel = [] {
    std::vector<u32> code;
    for (u32 component = 0; component < 2; component++) {
      code.push_back(EncodeVintrp(0, 20 + component, 0, component, 0));
      code.push_back(EncodeVintrp(1, 20 + component, 0, component, 1));
    }
    AppendVMovU32(&code, 22, 0);
    AppendVMovLiteral(&code, 23, 0x3f800000u);
    code.insert(code.end(), {EncodeExp0(0, 0xf), EncodeExp1(20, 21, 22, 23)});
    AppendEnd(&code);
    return code;
  }();
  static ShaderUserData user_data{};
  const auto map = [](const std::vector<u32> &code, Prospero::ShaderBinaryType type) {
    ShaderMapUserData(reinterpret_cast<uint64_t>(code.data()),
                      {.type = type,
                       .user_data = type == Prospero::ShaderBinaryType::kPs ? nullptr : &user_data,
                       .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  };
  map(local, Prospero::ShaderBinaryType::kHsFront);
  for (const auto &control : controls) map(control, Prospero::ShaderBinaryType::kHsBack);
  map(evaluation, Prospero::ShaderBinaryType::kGs);
  map(pixel, Prospero::ShaderBinaryType::kPs);

  // Vertices or indices, instances, first index, vertex offset, first instance.
  struct Record {
    u32 count, instances, first_index;
    int32_t vertex;
    u32 instance;
  };
  constexpr std::array<Record, max_records> drawn{
      {{4, 1, 0, 3, 2}, {4, 2, 4, 5, 0}, {0, 1, 0, 0, 0}, {4, 1, 0, 1, 1}}};
  constexpr u32 hs = Pm4::SPI_SHADER_USER_DATA_HS_0, gs = Pm4::SPI_SHADER_USER_DATA_GS_0;
  constexpr u32 unpatched = 1; // What s8 and s9 hold where no packet writes them.

  context.GetGpu().SendCommandSync([&] {
    auto *ahead = context.GetPipelineCache().GetReadAhead();
    Require(name, "threads", ahead != nullptr && context.GetDrawRuns() != nullptr, "nothing prepares draws");
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.MapMemory(base, size);
    auto &cache = context.GetBufferCache();
    auto &executor = context.GetRenderExecutor();
    auto &scheduler = context.GetCommandScheduler();
    auto &registers = processor.GetCtx();
    auto &shaders = processor.GetShCtx();
    registers.SetShaderStages(0x0060210du); // LS+HS+TES, wave32
    registers.SetLsHsConfig(0x00010401u);   // Four control points in and out.
    registers.SetTfParam(0x42u);            // Quads, whole factors, clockwise.
    registers.SetHosMinTessLevel(1);
    registers.SetHosMaxTessLevel(64);
    registers.SetViewportTransformControl(0x300);
    registers.SetViewportScaleOffset(0, side / 2, side / 2, side / 2, side / 2, 1, 0);
    registers.SetViewportZMax(0, 1);
    registers.SetScreenScissor(0, 0, side, side);
    registers.SetWindowScissor(0, 0, side, side, false);
    registers.SetGenericScissor(0, 0, side, side, false);
    registers.SetRenderTargetMask(0xf);
    registers.SetShaderMask(0xf);
    registers.SetTargetOutputMode(0, 9);
    registers.SetPsInControl(0x8001);
    registers.SetPsInputEna(2);
    registers.SetPsInputAddr(2);
    registers.SetPsInputSettings(0, 0);
    registers.SetColorBase(0, {.addr = target});
    registers.SetColorInfo(0, {.format = Prospero::ChannelLayout::k32_32_32_32,
                               .channel_type = Prospero::ChannelType::kFloat,
                               .channel_order = Prospero::ChannelOrder::kStandard});
    registers.SetColorAttrib2(0, {.height = side - 1, .width = side - 1});
    registers.SetColorAttrib3(0, {.tile_mode = Prospero::TileMode::kLinear, .dimension = 1});
    // Every instance covers the target, and adds up.
    HW::BlendControl adds{};
    adds.enable = true;
    adds.color_srcblend = adds.color_destblend = adds.alpha_srcblend = adds.alpha_destblend =
        static_cast<uint8_t>(Prospero::BlendFactor::kOne);
    registers.SetBlendControl(0, adds);
    processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kPatch);
    processor.SetIndexType(1);
    processor.SetIndexBaseAddress(indices);
    processor.SetIndexBufferSize(static_cast<u32>(index_data.size()));
    processor.SetDrawIndirectArgsBaseAddress(records);
    shaders.SetLsShaderBase(reinterpret_cast<uint64_t>(local.data()));
    shaders.SetHsShaderResource2({.user_sgpr = 2});
    shaders.SetEsShaderBase(reinterpret_cast<uint64_t>(evaluation.data()));
    shaders.SetPsShaderBase(reinterpret_cast<uint64_t>(pixel.data()));

    const auto write = [&](uint64_t address, u32 value) {
      (void)cache.ObtainBuffer(address, sizeof(u32), true);
      cache.FillBuffer(address, sizeof(u32), value, false);
    };
    struct Case {
      bool indexed = false;
      u32 vertex_register = Pm4::SH_NOP, instance_register = Pm4::SH_NOP;
      std::optional<u32> count;    // In memory.
      bool reads_offset = false;   // In the HS.
      bool draw_index = false;     // Which only the CPU can write.
      bool then_direct = false;    // A draw that takes over the last record's instance count.
    };
    u32 run_count = 0;
    const auto run = [&](const Case &test) {
      const bool by_cpu = test.reads_offset || test.draw_index;
      const u32 listed = test.then_direct ? 2 : max_records;
      const u32 used = test.count.value_or(listed);
      const auto text = fmt::format("{} {:x}/{:x} count {} {}", test.indexed ? "indexed" : "auto",
                                     test.vertex_register, test.instance_register, used,
                                     test.reads_offset ? "offset read"
                                     : test.draw_index ? "draw index"
                                     : test.then_direct ? "then direct"
                                                        : "by the GPU");
      const char *label = text.c_str();
      // Guest memory holds records that draw nothing.
      static constexpr std::array<u32, max_records * stride / sizeof(u32)> zeros{};
      Require(name, label, LibKernel::Memory::TryWriteBacking(records, zeros.data(), sizeof(zeros)) &&
                               LibKernel::Memory::TryWriteBacking(draw_count, zeros.data(), sizeof(u32)),
              "guest memory could not be cleared");
      for (u32 i = 0; i < listed; ++i) {
        const auto &record = drawn[i];
        const auto at = records + i * stride;
        write(at, record.count);
        write(at + 4, record.instances);
        if (test.indexed) write(at + 8, record.first_index);
        write(at + (test.indexed ? 12 : 8), static_cast<u32>(record.vertex));
        write(at + (test.indexed ? 16 : 12), record.instance);
      }
      if (test.count) write(draw_count, *test.count);
      shaders.SetHsUserSgpr(0, unpatched);
      shaders.SetHsUserSgpr(1, unpatched);
      shaders.SetHsShaderBase(reinterpret_cast<uint64_t>(controls[test.reads_offset ? 1 : 0].data()));
      processor.BufferInit();
      RenderColorInfo resolved{};
      RenderExecutorTestAccess::ResolveRenderColorTarget(executor, scheduler.Current(), resolved, 0);
      RenderExecutorTestAccess::ResetBindings(executor);
      TextureCacheTestAccess::ClearImage(context.GetTextureCache(), scheduler.Current(), resolved.image_id,
                                         {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}, {});

      std::vector<u32> list{
          KYTY_PM4(10, test.indexed ? Pm4::IT_DRAW_INDEX_INDIRECT_MULTI : Pm4::IT_DRAW_INDIRECT_MULTI, 0),
          0, test.vertex_register, test.instance_register,
          (test.draw_index ? 1u << 31u | (hs + 20) : Pm4::SH_NOP) | (test.count ? 1u << 30u : 0u),
          listed, static_cast<u32>(draw_count), static_cast<u32>(draw_count >> 32u), stride,
          test.indexed ? 0u : 2u};
      if (test.then_direct) {
        list.insert(list.end(), {KYTY_PM4(6, Pm4::IT_DRAW_INDEX_2, 0), 4, static_cast<u32>(indices),
                                 static_cast<u32>(indices >> 32u), 4, 0});
      }
      list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0), 1});
      const auto list_address = lists + run_count++ * 0x80;
      std::memcpy(reinterpret_cast<void *>(list_address), list.data(), list.size() * sizeof(u32));
      const std::span commands{reinterpret_cast<const u32 *>(list_address), list.size()};

      const auto reason = test.draw_index ? CpuRecords::DrawIndex : CpuRecords::Shaders;
      const auto before = RenderExecutorTestAccess::IndirectPatchCounts(executor, reason);
      PerfDiag::GetStats().indirect_noted = 0;
      const auto submitted = ahead->Submit(0, commands);
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      const auto first = processor.Process(execution, commands);
      auto result = first;
      const auto start = std::chrono::steady_clock::now();
      while (result == Pm4ProcessResult::Blocked &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        result = processor.Process(execution, commands);
      }
      ahead->End(true);
      Require(name, label, result == Pm4ProcessResult::Complete, "the list did not come to its end");
      Require(name, label, (first == Pm4ProcessResult::Blocked) == (by_cpu || test.then_direct),
              "the queue was not suspended for words the CPU needs, or it was for others");
      const bool on_gpu = cache.HasGpuDirtyBytes(records, sizeof(u32));
      Require(name, label,
              on_gpu == (!(by_cpu || test.then_direct) || used == 0) &&
                  (!test.count || cache.HasGpuDirtyBytes(draw_count, sizeof(u32)) == !by_cpu),
              "arguments that the GPU can take were read back, or the others were not");
      const auto after = RenderExecutorTestAccess::IndirectPatchCounts(executor, reason);
      const u32 read = by_cpu && used != 0 ? 1 : 0;
      Require(name, label,
              after[0] - before[0] == (by_cpu ? 0u : 1u) && after[1] - before[1] == read &&
                  after[2] - before[2] == read,
              "the draw was counted as one of the other kind, or with another reason");
      const bool offsets = test.vertex_register != Pm4::SH_NOP || test.instance_register != Pm4::SH_NOP;
      Require(name, label,
              PerfDiag::GetStats().indirect_noted.load() == (by_cpu || test.count || offsets ? 0u : 1u),
              "a draw was noted that the CPU may have to do, or the other way round");

      std::vector<u32> segments;
      for (u32 i = 0; i < used; ++i) {
        const auto &record = drawn[i];
        if (record.count == 0) continue;
        const u32 vertex = test.indexed ? index_data[record.first_index] : 0;
        const u32 s8 = test.vertex_register == hs ? static_cast<u32>(record.vertex) : unpatched;
        const u32 s9 = test.instance_register == hs + 1 ? record.instance : unpatched;
        for (u32 instance = 0; instance < record.instances; ++instance) {
          segments.push_back(1 + vertex + s8 + 4 * (instance + s9) + (test.reads_offset ? s8 : 0));
        }
      }
      for (u32 instance = 0; test.then_direct && instance < drawn[1].instances; ++instance) {
        segments.push_back(1 + index_data[0] + unpatched + 4 * (instance + unpatched));
      }
      const auto pixels = vulkan.ReadCachedTexel(name, context, resolved.image_id, {}, {side, side, 1});
      for (u32 i = 0; i < side * side; ++i) {
        const float u = (static_cast<float>(i % side) + 0.5f) / static_cast<float>(side);
        float expected = 0;
        for (const u32 count : segments) {
          const auto parts = static_cast<float>(count);
          const float left = std::floor(u * parts) / parts, right = left + 1.f / parts;
          expected += left * left + (u - left) * (left + right);
        }
        const float value = std::bit_cast<float>(pixels[i * 4]);
        Require(name, label, std::abs(value - expected) < 0.002f,
                fmt::format("a record or its offsets were lost: {} instead of {} at {}", value, expected,
                            i % side));
      }
    };
    for (const bool indexed : {false, true}) {
      for (const auto [vertex, instance] :
           {std::pair{Pm4::SH_NOP, Pm4::SH_NOP}, std::pair{hs, hs + 1}, std::pair{hs, Pm4::SH_NOP},
            std::pair{Pm4::SH_NOP, hs + 1}, std::pair{gs + 9, gs + 10}}) {
        for (const auto count : {std::optional<u32>{}, std::optional<u32>{2}, std::optional<u32>{0}}) {
          for (const bool draw_index : {false, true}) {
            run({.indexed = indexed, .vertex_register = vertex, .instance_register = instance,
                 .count = count, .draw_index = draw_index});
          }
        }
      }
      // The HS reads the register too, and only the CPU can write it for that stage.
      run({.indexed = indexed, .vertex_register = hs, .instance_register = hs + 1, .reads_offset = true});
      run({.indexed = indexed, .then_direct = true});
    }
    context.UnmapMemory(base, size);
    scheduler.Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
  Config::Load({.printf_direction = Config::LogDirection::Silent});
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Pages stored to on both sides of the border of two buffers that touch, and in one behind a gap. Each buffer
// gets its own bytes, though the pages of the first two are closed as one.
void CheckBdaTouchingBuffers(VulkanHarness &vulkan) {
  constexpr const char *name = "BdaTouchingBuffers";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x100000, page = BufferCache::CACHING_PAGESIZE;
  constexpr uint64_t output = base + 0x80000;
  RenderContext context(vulkan.RuntimeContext());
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
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.MapMemory(base, size);
    auto &cache = context.GetBufferCache();
    // The words around the border, the ends of both, and one behind the gap.
    constexpr std::array places{base, base + page - 4, base + page, base + 2 * page - 4, base + 3 * page + 8};
    const auto left = cache.FindBuffer(base, page), right = cache.FindBuffer(base + page, page);
    (void)cache.FindBuffer(base + 3 * page, page);
    Require(name, "buffers", left != right && cache.FindBuffer(base, page) == left, "the two buffers became one");
    context.PrepareBda();
    auto &joined = PerfDiag::GetStats().bda_buffers_joined;
    auto &protects = PerfDiag::GetStats().bda_protects;
    // With KYTY_LATE_STORE_CLOSES whoever copies the bytes closes the pages, and the upload itself makes no call.
    const bool late = g_late_store_closes != 0 && g_upload_jobs != 0;
    auto &pages = context.GetPageManager();
    for (u32 round = 1; round <= 3; ++round) {
      SettleUploads(context);
      (void)pages.TakeLateCloseCounts();
      for (u32 i = 0; i < places.size(); ++i) {
        *reinterpret_cast<volatile u32 *>(places[i]) = round * 100u + i;
      }
      const auto before = joined.load(), protects_before = protects.load();
      context.PrepareBda();
      Require(name, "joined", joined.load() > before, "buffers that touch were not done as one");
      const bool closed_here = protects.load() > protects_before;
      SettleUploads(context);
      const auto store_calls = pages.TakeLateCloseCounts().store_calls;
      Require(name, "protection calls",
              closed_here != late && (store_calls != 0) == late && !pages.AwaitsStoreCloses() &&
                  std::ranges::all_of(places, [&](uint64_t place) { return (pages.Stamp(place) & 1u) != 0; }),
              "pages were closed without a call, by the wrong thread, or not at all");
      for (u32 i = 0; i < places.size(); ++i) {
        Require(name, "clean", !cache.IsRegionCpuModified(places[i], 4), "a stored page was not uploaded");
      }
      // From the buffers themselves: BufferCache::CopyBuffer would take the words from guest memory.
      const auto [target, offset] = cache.ObtainBuffer(output, sizeof(u32) * places.size(), true);
      for (u32 i = 0; i < places.size(); ++i) {
        auto &source = cache.GetBuffer(cache.FindBuffer(places[i], 4));
        const vk::BufferCopy copy{source.Offset(places[i]), offset + i * sizeof(u32), sizeof(u32)};
        context.GetCommandScheduler().Current().Handle().copyBuffer(source.Handle(), target->Handle(), 1, &copy);
      }
      (void)cache.StampGpuWrites();
      std::array<u32, places.size()> got{};
      cache.ReadMemory(output, sizeof(got));
      LibKernel::Memory::TryReadBacking(output, got.data(), sizeof(got));
      for (u32 i = 0; i < places.size(); ++i) {
        Require(name, "words", got[i] == round * 100u + i,
                fmt::format("round {} place {}: {}", round, i, got[i]));
      }
    }
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
  std::printf("[gpu]     %-32s ok\n", name);
}

// What counts as a repeat of an earlier dispatch, in the same frame and in the one before.
void CheckDispatchRepeats() {
  constexpr const char *name = "DispatchRepeats";
  ShaderModule module;
  ShaderRecompiler::IR::ResourceSnapshot resources;
  resources.flattened_srt = {1, 2};
  const ShaderStageRuntime stage{.module = &module, .resources = &resources};
  HW::ComputeShaderInfo regs;
  regs.cs_regs.user_sgpr = 2;
  const auto note = [&](u32 groups) { DispatchRepeats::Note(nullptr, regs, stage, {groups, 1, 1}, 0x41u, nullptr); };
  const auto next_frame = [] { DispatchRepeats::EndFrame(); };
  next_frame();
  next_frame();
  (void)DispatchRepeats::Take();
  note(1);
  note(1); // Repeats the first.
  note(2);
  resources.flattened_srt[1] = 3;
  note(1); // Repeats it with other table words.
  resources.gpu_srt_words = {{0, 0x1000}};
  note(3);
  resources.flattened_srt[0] = 9; // A word that is left to the GPU.
  note(3);
  next_frame();
  note(3); // Repeats the one of the frame before.
  regs.cs_user_sgpr.value[1] = 5;
  note(3);
  regs.cs_user_sgpr.value[2] = 9; // Not one of its user registers.
  note(3);
  next_frame();
  next_frame();
  note(3); // Two frames later.
  const auto counts = DispatchRepeats::Take();
  const auto &same = counts.repeats[0], &before = counts.repeats[1];
  Require(name, "counts",
          counts.dispatches == 10 && counts.prepared == 0 && same.same == 4 && same.unchanged == 3 &&
              same.special == 2 && same.unread == 4 && same.held == 0 && before.same == 1 &&
              before.unchanged == 1 && before.special == 1 && before.unread == 1,
          "repeated dispatches were counted wrong");
}

// Which dispatches and other parts get a line in the log of slow ones.
void CheckSlowLog() {
  constexpr const char *name = "SlowLog";
  const auto setting = GpuTimer::Setting();
  const auto spend = [](u32 us) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    while (std::chrono::steady_clock::now() < until) {}
  };
  const auto lines = [&](bool on, u32 us) {
    GpuTimer::Setting() = on ? GpuTimer::Mode::Groups : GpuTimer::Mode::Submissions;
    const auto before = DispatchRepeats::SlowLines();
    {
      const DispatchRepeats::TimedDispatch timed(true);
      DispatchRepeats::Enter(DispatchRepeats::Part::PageTable);
      spend(us);
      DispatchRepeats::Enter(DispatchRepeats::Part::Rest);
    }
    {
      const DispatchRepeats::SlowScope scope("test", 1);
      spend(us);
    }
    return DispatchRepeats::SlowLines() - before;
  };
  (void)lines(true, 1000); // From here on the length of a tick is known.
  const auto slow = lines(true, 1000), off = lines(false, 1000);
  // A thread may lose its core for longer than that, but not every time.
  bool fast = false;
  for (u32 round = 0; round < 10 && !fast; ++round) fast = lines(true, 10) == 0;
  // One that is slow all the time leaves room for a rare one. A new span may begin meanwhile, but not each time.
  bool room = false;
  constexpr std::array often_names{"often 0", "often 1", "often 2"}, rare_names{"rare 0", "rare 1", "rare 2"};
  GpuTimer::Setting() = GpuTimer::Mode::Groups;
  for (u32 round = 0; round < 3 && !room; ++round) {
    const auto before = DispatchRepeats::SlowLines();
    for (u32 time = 0; time < 24; ++time) {
      const DispatchRepeats::SlowScope scope(often_names[round], 1);
      spend(400);
    }
    const auto often = DispatchRepeats::SlowLines() - before;
    {
      const DispatchRepeats::SlowScope scope(rare_names[round], 1);
      spend(400);
    }
    room = often == 16 && DispatchRepeats::SlowLines() - before == 17;
  }
  // The sums by shader.
  const auto sums_before = DispatchRepeats::CostsOf(0x1234u);
  const auto misses_before = DispatchRepeats::MissesOf("a test", 0x1234u);
  for (const bool prepared : {true, false, true}) {
    const DispatchRepeats::TimedDispatch timed(true);
    DispatchRepeats::g_timer.shader = 0x1234u;
    DispatchRepeats::g_timer.prepared = prepared;
    DispatchRepeats::g_timer.why = "a test";
  }
  const auto sums = DispatchRepeats::CostsOf(0x1234u);
  // Pages kept for address reads: known until anything changes, or another page takes the place.
  KeptPages pages;
  const KeptPages::State state{.buffers = 1, .frame = 2, .mappings = 3};
  const bool unknown = pages.Holds(7, state);
  pages.Note(7, state);
  const bool known = pages.Holds(7, state) && !pages.Holds(7, {2, 2, 3}) && !pages.Holds(7, {1, 3, 3}) &&
                     !pages.Holds(7, {1, 2, 5}) && !pages.Holds(7 + 256, state);
  GpuTimer::Setting() = setting;
  PerfLog::Finish();
  Require(name, "sums",
          sums.first == sums_before.first + 3 && sums.second == sums_before.second + 2 &&
              DispatchRepeats::MissesOf("a test", 0x1234u) == misses_before + 1,
          "the times of a shader were counted wrong");
  Require(name, "kept pages", !unknown && known, "a page counts as kept though something changed, or never");
  Require(name, "lines", slow == 2 && off == 0 && fast, "the wrong parts were logged as slow");
  Require(name, "room", room, "a frequent part crowded out a rare one, or was never left out");
}

// Draw threads finish the buffers that dispatches only read. In each round, one of the words is stored by a packet
// between two dispatches, and a buffer is made that takes the place of the one with the words, which a dispatch then
// writes to: those behind must read all of that.
void CheckFinishedBuffers(VulkanHarness &vulkan) {
  constexpr const char *name = "FinishedBuffers";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x400000, step = 0x40;
  constexpr uint64_t commands_at = base + 0x10000, output = base + 0x100000, sources = base + 0x200000;
  constexpr uint64_t page = BufferCache::CACHING_PAGESIZE, apart = 4 * page;
  constexpr u32 count = 60, rounds = 6, stored = 12, grown = 30, written = 32;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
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
  std::vector<u32> code{EncodeVop1(0x01, 0, InlineU32(0)), EncodeMubuf0(0x0cu, 0, false, false),
                        EncodeMubuf1(1, 2, 0), EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
  AppendEnd(&code);
  std::memcpy(mapped, code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  const auto low = [](uint64_t address) { return static_cast<u32>(address); };
  const auto high = [](uint64_t address) { return static_cast<u32>(address >> 32u); };
  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  const int mode = g_finish_buffers;
  auto &stats = PerfDiag::GetStats();
  uint64_t used[3]{}, wrong[3]{}, planted = 0;
  // Off, on, checked, on, checked, and checked with wrong results.
  for (u32 round = 0; round < rounds; ++round) {
    const bool plants = round + 1 == rounds;
    const int now = plants ? 2 : round == 0 ? 0 : 2 - static_cast<int>(round % 2);
    g_finish_buffers = now;
    const uint64_t source = sources + round * apart;
    // In pages of the guest apart: the word that a packet stores, the one that a dispatch writes, and all others.
    const auto from = [&](u32 i) {
      return source + (i == stored + 1 ? 0x1000u : i == written + 1 ? 0x2000u : 0u) + i * step;
    };
    const auto value = [&](u32 i) { return round * 1000u + i + 1u; };
    std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO, low(base >> 8u), low(base >> 40u),
                          KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 12u << 1u};
    const auto dispatch = [&](uint64_t to, u32 bytes, uint64_t read) {
      // With bounds mode 0 instead of 3, every load without a stride is out of bounds and gives 0.
      const u32 format = DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u) | 3u << 28u;
      list.insert(list.end(), {KYTY_PM4(10, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0 + 4, low(to), high(to),
                               bytes, format, low(read), high(read), 4u, format,
                               KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
    };
    for (u32 i = 0; i < count; ++i) {
      if (i == stored + 1) {
        list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0x100u, low(from(i)), high(from(i)), value(i)});
      }
      if (i == grown) {
        dispatch(source + 2 * page - step, static_cast<u32>(2 * step), from(i)); // Beyond the end of the buffer.
      } else {
        dispatch(i == written ? from(written + 1) : output + i * step, 4u, from(i));
      }
      // The next dispatch reads what this one writes, which needs an order: a flush of the dispatches.
      if (i == written) list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x407u});
    }
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 12});
      for (u32 i = 0; i < count; ++i) {
        *reinterpret_cast<u32 *>(from(i)) = i == stored + 1 || i == written + 1 ? 1u : value(i);
      }
      std::memcpy(reinterpret_cast<void *>(commands_at), list.data(), list.size() * sizeof(u32));
      auto &cache = context.GetBufferCache();
      cache.EndDrawWindow(); // As before every list.
      cache.ApplyHostStores();
      vk::Buffer buffer;
      uint64_t offset = 0;
      const bool early = cache.PeekReadable(source, 4, buffer, offset);
      // More than a page, which gets no copy but a buffer.
      const auto whole = cache.ObtainBuffer(source, 2 * page, false);
      const bool found_small = cache.PeekReadable(source + 8, 4, buffer, offset) &&
                               buffer == whole.first->Handle() && offset == whole.second + 8;
      Require(name, "lookup", !early && found_small && !cache.PeekReadable(0, 4, buffer, offset),
              "a buffer was found before its upload, or not after it");
      if (round == 0) {
        // Two buffers in one range, one without bytes, and one that lies behind them.
        ShaderVertexInputInfo info;
        info.buffers_num = 4;
        info.buffers[0].addr = source;
        info.buffers[1].addr = source + 0x80;
        info.buffers[3].addr = source + 0x400;
        VertexRanges ranges;
        ranges.sizes[0] = ranges.sizes[1] = 0x100, ranges.sizes[2] = 0, ranges.sizes[3] = 0x40;
        ranges.ranges[0] = {source, source + 0x180}, ranges.ranges[1] = {source + 0x400, source + 0x440};
        ranges.count = 2;
        PreparedVertexBuffers found;
        const bool all = FinishVertexBuffers(cache, info, ranges, found);
        const auto handle = whole.first->Handle();
        Require(name, "vertex buffers",
                all && found.count == 4 && found.table == cache.PageTableChanges() && found.buffers[0] == handle &&
                    found.buffers[1] == handle && found.buffers[2] == cache.NullHandle() &&
                    found.buffers[3] == handle && found.offsets[0] == whole.second &&
                    found.offsets[1] == whole.second + 0x80 && found.offsets[3] == whole.second + 0x400 &&
                    found.sizes[1] == 0x100 && found.sizes[2] == 0 && found.sizes[3] == 0x40,
                "the vertex buffers of a draw were found wrong");
        // Stored to by the CPU, and not uploaded since.
        ranges.ranges[1] = {commands_at, commands_at + 0x40};
        Require(name, "vertex buffers not ready", !FinishVertexBuffers(cache, info, ranges, found),
                "vertex buffers were finished though one of them waits for its upload");
      }
      stats.finished_buffers = stats.finished_wrong = 0;
      DrawRunsTestAccess::PlantDifference(*runs, plants);
      const std::span commands{reinterpret_cast<const u32 *>(commands_at), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      DrawRunsTestAccess::PlantDifference(*runs, false);
      used[now] += stats.finished_buffers.exchange(0);
      (plants ? planted : wrong[now]) += stats.finished_wrong.exchange(0);
      cache.ReadMemory(output, count * step);
      for (u32 i = 0; i < count; ++i) {
        if (i == grown || i == written) continue;
        u32 got = 0;
        LibKernel::Memory::TryReadBacking(output + i * step, &got, sizeof(got));
        const auto wanted = value(i == written + 1 ? written : i);
        Require(name, "words", got == wanted,
                "round " + std::to_string(round) + " word " + std::to_string(i) + " expected " + Hex(wanted) +
                    ", got " + Hex(got));
      }
    });
  }
  g_finish_buffers = mode;
  std::printf("%s: used %llu, checked %llu, planted %llu\n", name, static_cast<unsigned long long>(used[1]),
              static_cast<unsigned long long>(used[2]), static_cast<unsigned long long>(planted));
  Require(name, "used", used[0] == 0 && used[1] != 0 && used[2] != 0,
          "no buffer that a draw thread finished was used, or one was with it off");
  Require(name, "check", wrong[1] == 0 && wrong[2] == 0 && planted != 0,
          "a finished buffer was wrong, or the check mode missed the wrong ones");
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// gpuBackend.parallelDraws: 0, 1 and 2 have to draw the same. The draws go into two targets in turns of eight, one of
// which the other's draws sample, with and without indices, directly and by records, with two pipelines, another
// scissor and front face each time, and a constant that is stored anew now and then. Returns the pixels of both.
// Then draws that the draw threads prepare, one pixel each and over many frames: with constants that the game stores
// anew behind a label and behind a flush, a large range to upload, an image that the card clears and a buffer that is
// made in between, and far more copies than the stream has room for. Then draws whose tables hold words that the card
// wrote, draws between a store beside what they read and a later upload of that page, with a new section of the
// submission in between, and draws behind a tessellation draw that is refused. The checks of the short test for the
// first two are also left out once, which has to let the draws through (1) or show as wrong answers (2).
// Then draws whose shader picks an image from a table, with each change of a table or an image that the heap notes.
// 1: a recipe is also recorded into a buffer of its own. 2: the short test has to doubt draws after each kind of
// change since the draw threads looked, and a change that nobody noted or another recipe has to show as a wrong answer.
std::vector<u32> DrawParallel(VulkanHarness &vulkan, int mode) {
  constexpr const char *name = "ParallelDraws";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x600000;
  constexpr uint64_t indices = base + 0x8000, records = base + 0xc000, constants = base + 0x40000;
  constexpr uint64_t texture = base + 0x100000, target = base + 0x200000, other = base + 0x300000;
  constexpr uint64_t cleared = base + 0x180000; // Another texture, which the card clears in the end.
  constexpr uint64_t host_table = base + 0x20000, card_table = base + 0x30000; // Of four words each.
  constexpr u32 side = 16, count = 64;
  const bool few_blocks = DrawStream::s_blocks == 2u; // Too few for the draws, so that they run out.
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  Config::Load({.printf_direction = Config::LogDirection::Silent, .tessellation_enabled = true});
  RenderContext context(vulkan.RuntimeContext());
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

  // A triangle over the whole target.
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
  // The first texel of the image in s[0:7], with the word of the buffer in s[8:11] added to its first channel.
  const std::vector<u32> sampling{
      EncodeVop1(0x01, 0, InlineU32(0)),      EncodeVop1(0x01, 1, InlineU32(0)), EncodeMimg0(0x00, 0xf),
      EncodeMimg1(2, 0, 0),                   EncodeMubuf0(0x0cu, 0, false, false), EncodeMubuf1(6, 2, 0),
      EncodeVop2(0x03, 2, Vgpr(2), 6),        EncodeExp0(0x00, 0xf),             EncodeExp1(2, 3, 4, 5),
      EncodeSopp(0x01)};
  // The word alone.
  const std::vector<u32> plain{EncodeVop1(0x01, 0, InlineU32(0)), EncodeMubuf0(0x0cu, 0, false, false),
                               EncodeMubuf1(6, 2, 0), EncodeExp0(0x00, 0xf), EncodeExp1(6, 6, 6, 6),
                               EncodeSopp(0x01)};
  // The same, read with its format, as texels of an image could be.
  auto formatted = plain;
  formatted[1] = EncodeMubuf0(0x00u, 0, false, false);
  // The four words of the table at s[0:1].
  const std::vector<u32> loading{EncodeSmem0(0x02, 4, 0), EncodeSmem1(0, 125),    EncodeVop1(0x01, 0, 4),
                                 EncodeVop1(0x01, 1, 5),  EncodeVop1(0x01, 2, 6), EncodeVop1(0x01, 3, 7),
                                 EncodeExp0(0x00, 0xf),   EncodeExp1(0, 1, 2, 3), EncodeSopp(0x01)};
  // The first texel of an image in the table at s[0:1], whose row is half the pixel's x, at most 3. The host cannot
  // know that, so the table goes to the image heap. Only for samples: a table that is loaded from is read by the host.
  std::vector<u32> picking;
  AppendVMovLiteral(&picking, 10, std::bit_cast<u32>(0.5f / side));
  AppendVMovLiteral(&picking, 11, std::bit_cast<u32>(0.5f / side));
  for (u32 sgpr = 12; sgpr < 16u; ++sgpr) picking.push_back(EncodeSMovB32(sgpr, InlineU32(0))); // The sampler.
  picking.insert(picking.end(),
                 {EncodeVop1(0x07, 6, Vgpr(2)), EncodeVop2(0x16, 6, InlineU32(1), 6), EncodeVop1(0x02, 20, Vgpr(6)),
                  EncodeSop2(0x07, 21, 20, InlineU32(3)), EncodeSop2(0x1e, 22, 21, InlineU32(5)), EncodeSmem0(0x03, 24, 0),
                  EncodeSmem1(0, 22), EncodeMimg0(0x27, 0xf), EncodeMimg1(12, 10, 6, 3), EncodeExp0(0x00, 0xf),
                  EncodeExp1(12, 13, 14, 15), EncodeSopp(0x01)});
  static ShaderUserData vertex_user_data{};
  const auto store = [&](const std::vector<u32> &code, uint64_t offset, Prospero::ShaderBinaryType type) {
    std::memcpy(reinterpret_cast<void *>(base + offset), code.data(), code.size() * sizeof(u32));
    ShaderMapUserData(base + offset,
                      {.type = type,
                       .user_data = type == Prospero::ShaderBinaryType::kGs ? &vertex_user_data : nullptr,
                       .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
    return base + offset;
  };
  const auto vertex_address = store(vertex, 0, Prospero::ShaderBinaryType::kGs);
  const auto sampling_address = store(sampling, 0x1000, Prospero::ShaderBinaryType::kPs);
  const auto picking_address = store(picking, 0x1800, Prospero::ShaderBinaryType::kPs);
  const auto plain_address = store(plain, 0x2000, Prospero::ShaderBinaryType::kPs);
  const auto formatted_address = store(formatted, 0x3800, Prospero::ShaderBinaryType::kPs);
  // At two addresses, as what a shader has learned of its tables goes by that.
  const std::array<uint64_t, 2> loading_addresses{store(loading, 0x2800, Prospero::ShaderBinaryType::kPs),
                                                  store(loading, 0x3000, Prospero::ShaderBinaryType::kPs)};
  const std::array<uint16_t, 3> triangle{0, 1, 2};
  std::memcpy(reinterpret_cast<void *>(indices), triangle.data(), sizeof(triangle));
  *reinterpret_cast<vk::DrawIndirectCommand *>(records) = vk::DrawIndirectCommand{3, 1, 0, 0};
  *reinterpret_cast<vk::DrawIndexedIndirectCommand *>(records + 0x40) = vk::DrawIndexedIndirectCommand{3, 1, 0, 0, 0};
  for (u32 i = 0; i < side * side * 4; ++i) {
    reinterpret_cast<float *>(texture)[i] = static_cast<float>(i + 1u);
    reinterpret_cast<float *>(cleared)[i] = static_cast<float>(i + 50001u);
  }
  const auto constant_at = [](u32 i) { return constants + i * 0x40ull; };
  const auto set_constant = [&](u32 i, float value) {
    SettleUploads(context);
    *reinterpret_cast<float *>(constant_at(i)) = value;
  };
  for (u32 i = 0; i < count; ++i) set_constant(i, static_cast<float>(i * 16u + 1u));

  std::vector<u32> result;
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.MapMemory(base, size);
    auto &scheduler = context.GetCommandScheduler();
    auto &executor = context.GetRenderExecutor();
    auto &buffers = context.GetBufferCache();
    auto &registers = processor.GetCtx();
    auto &shaders = processor.GetShCtx();
    registers.SetViewportTransformControl(0x300);
    registers.SetViewportScaleOffset(0, side / 2, side / 2, side / 2, side / 2, 1, 0);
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
    registers.SetColorInfo(0, {.format = Prospero::ChannelLayout::k32_32_32_32,
                               .channel_type = Prospero::ChannelType::kFloat,
                               .channel_order = Prospero::ChannelOrder::kStandard});
    registers.SetColorAttrib2(0, {.height = side - 1, .width = side - 1});
    registers.SetColorAttrib3(0, {.tile_mode = Prospero::TileMode::kLinear, .dimension = 1});
    processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriList);
    shaders.SetEsShaderBase(vertex_address);
    shaders.SetPsShaderResource2({.user_sgpr = 12});
    const auto use = [&](uint64_t image, u32 constant) {
      const std::array<u32, 12> data{
          static_cast<u32>(image >> 8u),
          static_cast<u32>(Prospero::BufferFormat::k32_32_32_32Float) << 20u | (side - 1u) << 30u,
          (side - 1u) >> 2u | (side - 1u) << 14u,
          static_cast<u32>(Prospero::ImageType::kColor2D) << 28u |
              static_cast<u32>(Prospero::TileMode::kLinear) << 20u | DstSel(4, 5, 6, 7),
          0, 0, 0, 0,
          static_cast<u32>(constant_at(constant)), static_cast<u32>(constant_at(constant) >> 32u), 4u,
          DstSel(4, 5, 6, 7) | static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u | 3u << 28u};
      for (u32 i = 0; i < data.size(); ++i) shaders.SetPsUserSgpr(i, data[i]);
    };
    const auto draw = [&](u32 kind) {
      auto &command = scheduler.Current();
      const auto *const index = reinterpret_cast<const void *>(indices);
      const DrawIndirectArgs packed{.address = kind == 2 ? records : records + 0x40, .count = 1, .stride = 0x20};
      switch (kind) {
      case 0: return executor.DrawAuto(command, {.vertex_count = 3, .instance_count = 1});
      case 1: return executor.DrawIndex(command, {.index_count = 3, .index_addr = index, .instance_count = 1});
      case 2: return executor.DrawAuto(command, {.indirect = packed});
      default: return executor.DrawIndex(command, {.index_count = 3, .index_addr = index, .indirect = packed});
      }
    };
    const auto read = [&](uint64_t address) {
      registers.SetColorBase(0, {.addr = address});
      RenderColorInfo resolved{};
      RenderExecutorTestAccess::ResolveRenderColorTarget(executor, scheduler.Current(), resolved, 0);
      RenderExecutorTestAccess::ResetBindings(executor);
      return vulkan.ReadCachedTexel(name, context, resolved.image_id, {}, {side, side, 1});
    };
    // Twice, as draws whose pipeline is still built do not go through a recipe.
    for (u32 number = 0; number < 2 * count; ++number) {
      const u32 i = number % count;
      if (number == count) (void)read(target);
      const bool first = i / 8u % 2u == 0;
      registers.SetColorBase(0, {.addr = first ? target : other});
      registers.SetGenericScissor(static_cast<int>(i * 5u % side), static_cast<int>(i * 3u % side), side, side, false);
      registers.SetModeControl({.face = i % 3u == 0});
      shaders.SetPsShaderBase(i % 5u == 2u ? plain_address : sampling_address);
      // Every sixth draw takes the constant of the one before, with another value.
      const u32 constant = i % 6u == 5u ? i - 1u : i;
      if (constant != i) {
        buffers.EndDrawWindow();
        set_constant(constant, static_cast<float>(i * 100u));
      }
      use(!first && i % 2u != 0 ? target : texture, constant);
      Require(name, "draw", draw(i % 4u), "a draw was left to the CPU");
    }
    Require(name, "recipe", (RenderExecutorTestAccess::Recipe(executor).pipeline != nullptr) == (mode != 0),
            "no draw went through a recipe, or one did with it off");
    result = read(target);
    const auto second = read(other);
    result.insert(result.end(), second.begin(), second.end());

    auto *runs = context.GetDrawRuns();
    Require(name, "threads", runs != nullptr, "nothing prepares draws");
    auto &drawn = executor.GetDrawCount();
    constexpr u32 group = 8; // Enough to wake the threads.
    const auto wait = [&] {
      Require(name, "prepared", DrawRunsTestAccess::WaitPrepared(*runs), "the draw threads did not come to a draw");
    };
    {
      constexpr u32 rounds = 24, small_range = 0x4000, large = 0x8000;
      u32 pixel = 0;
      registers.SetColorBase(0, {.addr = target});
      shaders.SetPsShaderBase(sampling_address);
      for (const u32 bytes : {small_range, large}) { // The size may ask for another variant, whose pipeline has to be built.
        use(texture, 0);
        shaders.SetPsUserSgpr(10, bytes);
        (void)draw(0);
      }
      (void)read(target);
      drawn.sums = {};
      // One pixel each, with a constant of its own. bytes: of the buffer that begins with it.
      const auto add = [&](u32 first_constant, u32 bytes, uint64_t image) {
        for (u32 i = 0; i < group; ++i, ++pixel) {
          const auto x = static_cast<int>(pixel % side), y = static_cast<int>(pixel / side % side);
          registers.SetGenericScissor(x, y, x + 1, y + 1, false);
          use(image, first_constant + i);
          shaders.SetPsUserSgpr(10, bytes);
          const DrawRegisters noted{registers, processor.GetUcfg(), shaders};
          if (i % 2u == 0) {
            runs->Add(DrawAutoArgs{.vertex_count = 3, .instance_count = 1}, {}, Pm4::IT_DRAW_INDEX_AUTO, noted, true);
          } else {
            runs->Add(DrawIndexArgs{.index_count = 3, .index_addr = reinterpret_cast<const void *>(indices),
                                    .instance_count = 1},
                      {}, Pm4::IT_DRAW_INDEX_2, noted, true);
          }
        }
      };
      const auto record = [&](u32 draws) {
        for (u32 i = 0; i < draws; ++i) {
          auto &noted = runs->Next();
          for (u32 flush = 0; flush < noted.flushes.count; ++flush) buffers.EndDrawWindow();
          runs->FlushesDone(noted.flushes.count);
          scheduler.BindRegisters(*noted.context, noted.user_config, noted.shaders);
          if (const auto *indexed = std::get_if<DrawIndexArgs>(&noted.args)) {
            (void)executor.DrawIndex(scheduler.Current(), *indexed, &noted);
          } else {
            (void)executor.DrawAuto(scheduler.Current(), std::get<DrawAutoArgs>(noted.args), &noted);
          }
          runs->Done();
        }
        scheduler.BindRegisters(registers, processor.GetUcfg(), shaders);
      };
      const auto store = [&](u32 first_constant, u32 round, u32 part) {
        for (u32 i = 0; i < group; ++i) {
          set_constant(first_constant + i, static_cast<float>(round * 1000u + part * 100u + i));
        }
      };
      const u32 packet = 0;
      for (u32 round = 0; round < rounds; ++round) {
        // A label that the game waits for before it stores the constants of the second half.
        store(0, round, 1);
        add(0, small_range, texture);
        wait();
        Require(name, "label", runs->NoteStore(&packet, {base + 0xf000, sizeof(u32)}), "there was no room for the label");
        add(0, small_range, texture);
        wait();
        record(group);
        Require(name, "turn of the label", runs->NextStore() != nullptr, "the label did not come behind its draws");
        buffers.EndDrawWindow();
        runs->StoreDone();
        store(0, round, 2);
        runs->StoreMade();
        record(group);
        // The same with a flush, behind which the draw threads copy the same bytes again.
        store(16, round, 3);
        add(16, small_range, texture);
        wait();
        runs->NoteFlush(false);
        record(group);
        store(16, round, 4);
        add(16, small_range, texture);
        wait();
        record(group);
        // A range that is uploaded, and after it none.
        store(32, round, 5);
        add(32, large, texture);
        wait();
        record(group);
        add(32, large, texture);
        wait();
        record(group);
        // A buffer that is made while the draws wait, and in the last round a clear of their image.
        store(48, round, 6);
        add(48, small_range, cleared);
        wait();
        record(group / 2);
        (void)buffers.FindBuffer(base + 0x400000 + round * 0x10000, 0x10000);
        if (round + 1u == rounds) {
          auto &cache = context.GetTextureCache();
          const auto image = cache.FindImageFromRange(cleared, side * side * 16u, false);
          Require(name, "image", static_cast<bool>(image), "the texture has no image");
          TextureCacheTestAccess::ClearImage(cache, scheduler.Current(), image,
                                             {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}, {});
        }
        record(group / 2);
        // Few submissions end in between, so that the blocks of the stream run out now and then.
        scheduler.Current().EndRendering();
        if (round % 6u == 5u) {
          scheduler.Finish();
        } else {
          scheduler.Flush();
        }
        context.RunGarbageCollector();
      }
      buffers.EndDrawWindow();
      const auto last = read(target);
      result.insert(result.end(), last.begin(), last.end());
      const auto of = [&](DrawCount::Doubt doubt) { return drawn.sums.doubts[static_cast<size_t>(doubt)]; };
      const auto ranges = [&](DrawLook::Range range) { return drawn.sums.ranges[static_cast<size_t>(range)]; };
      const auto times = runs->TakeTimes();
      const auto faults = std::accumulate(drawn.wrong.begin(), drawn.wrong.end(), uint64_t{0});
      std::printf("%s %d: %llu of %llu draws from recipes made ahead, %llu without room, %llu behind a label | %llu KB in "
                  "blocks, %u of %u in use\n",
                  name, mode, static_cast<unsigned long long>(drawn.sums.shorts),
                  static_cast<unsigned long long>(drawn.sums.movable),
                  static_cast<unsigned long long>(of(DrawCount::Doubt::NoRoom)),
                  static_cast<unsigned long long>(of(DrawCount::Doubt::StoreToCome)),
                  static_cast<unsigned long long>(times.bytes / 1024u), times.blocks, times.all_blocks);
      const bool looks = g_worker_reads == 1 && g_look_ahead == 1 && g_finish_buffers != 2 && g_front_copies != 2;
      Require(name, "short way", (drawn.sums.shorts != 0) == (mode == 1 && looks),
              "no draw was recorded from a recipe made ahead, or one was with it off");
      Require(name, "short way", mode != 2 || faults == 0, "a recipe or an answer of the short test was wrong");
      if (mode != 0 && looks) {
        Require(name, "ranges", ranges(DrawLook::Range::Copied) != 0 && ranges(DrawLook::Range::Upload) != 0,
                "no small range was copied by a draw thread, or no large one was left to be uploaded");
        Require(name, "label", of(DrawCount::Doubt::StoreToCome) == rounds * group,
                "a draw thread made recipes of draws behind a label that was not made");
        Require(name, "buffer in between", of(DrawCount::Doubt::BufferChanged) != 0,
                "the draws behind a new buffer were not told from others");
        Require(name, "blocks",
                !few_blocks || (of(DrawCount::Doubt::NoRoom) != 0 &&
                              times.bytes > times.all_blocks * DrawStream::BlockSize),
                "the blocks of the stream did not run out, or none was used again");
      }

      // From here on a group of draws without indices, each on a pixel of its own.
      const auto plot = [&](u32 first_pixel) {
        for (u32 at = first_pixel; at < first_pixel + group; ++at) {
          const auto x = static_cast<int>(at % side), y = static_cast<int>(at / side);
          registers.SetGenericScissor(x, y, x + 1, y + 1, false);
          runs->Add(DrawAutoArgs{.vertex_count = 3, .instance_count = 1}, {}, Pm4::IT_DRAW_INDEX_AUTO,
                    {registers, processor.GetUcfg(), shaders}, true);
        }
        wait();
      };
      const auto require_pixels = [&](const char *what, const std::vector<u32> &pixels, u32 first_pixel, u32 draws,
                                      std::array<float, 4> wanted) {
        for (u32 i = 0; i < draws * 4u; ++i) {
          const auto got = std::bit_cast<float>(pixels.at(first_pixel * 4u + i));
          Require(name, what, got == wanted[i % 4u],
                  "mode " + std::to_string(mode) + ", pixel " + std::to_string(first_pixel + i / 4u) + " has " +
                      std::to_string(got) + " and not " + std::to_string(wanted[i % 4u]));
        }
      };
      const auto wrong_of = [&](DrawCount::Wrong wrong) { return drawn.wrong[static_cast<size_t>(wrong)]; };
      const auto all_wrong = [&] { return std::accumulate(drawn.wrong.begin(), drawn.wrong.end(), uint64_t{0}); };
      const auto before = all_wrong();
      const bool checks = mode == 2 && looks;
      const bool recipes = mode != 0 && looks && !few_blocks; // Each draw that can have a recipe gets one.
      // What was counted since the sums were cleared, in the order of the enums.
      const auto counted = [&] {
        std::string all = ", doubts:";
        for (const auto number : drawn.sums.doubts) all += " " + std::to_string(number);
        all += ", stay by cause:";
        for (const auto number : drawn.sums.stays) all += " " + std::to_string(number);
        all += ", heap loud by cause:";
        for (const auto number : drawn.sums.loud) all += " " + std::to_string(number);
        return all + ", short: " + std::to_string(drawn.sums.shorts) + ", wrong since the start: " + std::to_string(all_wrong());
      };
      const auto require_made = [&](const char *what, u32 wanted, bool open_tables = false) {
        const auto made = DrawRunsTestAccess::Made(*runs, open_tables);
        Require(name, what, !recipes || made == wanted,
                "mode " + std::to_string(mode) + ", draws with a recipe: " + std::to_string(made) + " and not " +
                    std::to_string(wanted) + ", the first without: " + DrawRunsTestAccess::WhyNotMade(*runs) +
                    "; before them" + counted());
      };
      const auto require_count = [&](const char *what, uint64_t got, uint64_t wanted) {
        Require(name, what, !recipes || got == wanted,
                "mode " + std::to_string(mode) + ", " + std::to_string(got) + " draws and not " +
                    std::to_string(wanted) + counted() + ", words of the card: " + std::to_string(drawn.sums.card_words));
      };
      // Records a group without one check of the short test. Nothing else may hold the draws back but for the first,
      // which opens the pass: so it is that check that does.
      const auto record_blind = [&](const char *what, DrawCount::Wrong wrong) {
        const auto known = wrong_of(wrong);
        drawn.sums = {};
        DrawCount::s_plants_blind = true;
        record(group);
        DrawCount::s_plants_blind = false;
        require_count(what, mode == 1 ? drawn.sums.shorts : wrong_of(wrong) - known, group - 1);
      };
      const auto nothing_between = [] {};
      // Twice, as the draw threads can read the tables of a shader from its second use on.
      const auto warm_up = [&] {
        registers.SetGenericScissor(side - 1, side - 1, side, side, false);
        for (u32 i = 0; i < 2; ++i) (void)draw(0);
      };

      // Words of tables that the card wrote before the draws were noted. The draw threads read the old ones from guest
      // memory, and only this thread can tell. The draws that go the usual way have to teach the draw threads to leave
      // them to the card.
      const auto load = [&](uint64_t shader, uint64_t table) {
        shaders.SetPsShaderBase(shader);
        shaders.SetPsUserSgpr(0, static_cast<u32>(table));
        shaders.SetPsUserSgpr(1, static_cast<u32>(table >> 32u));
      };
      const auto write_by_card = [&](float first) {
        (void)buffers.ObtainBuffer(card_table, 4 * sizeof(float), true);
        for (u32 i = 0; i < 4; ++i) {
          buffers.FillBuffer(card_table + i * 4u, 4, std::bit_cast<u32>(first + static_cast<float>(i)), false);
        }
      };
      const auto teach = [&](uint64_t shader) { // Its program and pipeline, with a table that no one writes.
        load(shader, host_table);
        warm_up();
        (void)read(target);
      };
      drawn.sums = {};
      teach(loading_addresses[0]);
      const char *assumes = std::getenv("KYTY_ASSUME_GPU_WORDS");
      for (u32 part = 0; part < 3; ++part) {
        write_by_card(static_cast<float>(part * 10u + 20u));
        load(loading_addresses[0], card_table);
        plot(part * 16u);
        if (part == 0) require_made("recipes with old table words", group, true);
        if (part == 2 && g_worker_reads == 1 && (assumes == nullptr || assumes[0] != '0')) {
          const auto &noted = runs->Next();
          Require(name, "learned words", noted.ready && !noted.tables.pixel.resources.gpu_srt_words.empty(),
                  "the draw threads did not learn which words the card writes");
        }
        record(group);
        if (part == 0) require_count("words of the card", drawn.sums.card_words, group);
      }
      if (recipes) {
        teach(loading_addresses[1]);
        write_by_card(60);
        load(loading_addresses[1], card_table);
        plot(224);
        require_made("recipes with old table words", group, true);
        record_blind("draws without the check of table words", DrawCount::Wrong::CardWords);
      }
      const auto loaded = read(target);
      for (u32 part = 0; part < 3; ++part) {
        const auto first = static_cast<float>(part * 10u + 20u);
        require_pixels("words of the card", loaded, part * 16u, group, {first, first + 1, first + 2, first + 3});
      }
      Require(name, "old table words", !recipes || (std::bit_cast<float>(loaded.at(225 * 4)) == 60.0f) == (mode == 2),
              "the short way drew with the card's words without the check, or the usual way did not");

      // The draws read a clean range. The game stores beside it, and another section of the submission begins. Once a
      // label lets it, the game stores to the range too, and something uploads the page: behind the draws.
      shaders.SetPsShaderBase(sampling_address);
      const auto store_around = [&](u32 first_pixel, bool submits, bool blind) {
        set_constant(8, 100.0f);
        (void)buffers.ObtainBuffer(constants, 0x10000, false);
        use(texture, 8);
        warm_up();
        plot(first_pixel);
        require_made("recipes of an open page", group);
        set_constant(9, 1.0f);
        if (submits) {
          scheduler.Flush();
        } else {
          scheduler.BeginSection();
        }
        if (blind) {
          record_blind("draws without the check of open pages", DrawCount::Wrong::Unclosed);
        } else {
          drawn.sums = {};
          record(group);
          require_count("open page", of(DrawCount::Doubt::Reopened), group - 1); // The first opens the pass.
        }
        scheduler.NoteGuestSignal();
        buffers.EndDrawWindow();
        set_constant(8, 900.0f);
        (void)buffers.ObtainBuffer(constants, 0x8000, false);
        const auto pixels = read(target);
        if (mode == 1 && blind) { // What the check is for. Without a transfer queue no upload goes ahead.
          u32 late = 0;
          for (u32 i = 0; i < group; ++i) {
            late += std::bit_cast<float>(pixels.at((first_pixel + i) * 4u)) == 901.0f ? 1u : 0u;
          }
          std::printf("%s: without the check of open pages %u of %u draws saw a later upload\n", name, late, group);
          return;
        }
        require_pixels("upload behind the draws", pixels, first_pixel, group, {101, 2, 3, 4});
      };
      for (const bool submits : {true, false}) {
        store_around(submits ? 64 : 80, submits, false);
        if (recipes) store_around(240, submits, true);
      }

      // Draws that pick their image from a table. Each time the pass is open already, so that only the heap can hold
      // them back.
      {
        using Loud = DrawCount::Loud;
        constexpr uint64_t table_a = base + 0x10000, table_b = base + 0x14000, table_c = base + 0x18000;
        const auto picture = [](u32 i) { return base + 0x5a0000 + i * 0x2000ull; };
        std::array<std::array<float, 4>, 8> first_texels{};
        const auto fill_picture = [&](u32 i, float value) {
          for (u32 word = 0; word < side * side * 4u; ++word) {
            reinterpret_cast<float *>(picture(i))[word] = value + static_cast<float>(word);
          }
          first_texels[i] = {value, value + 1, value + 2, value + 3};
        };
        for (u32 i = 0; i < first_texels.size(); ++i) fill_picture(i, 2000.0f + static_cast<float>(i) * 100.0f);
        const auto row = [&](u32 i) {
          return std::array<u32, 8>{
              static_cast<u32>(picture(i) >> 8u),
              static_cast<u32>(Prospero::BufferFormat::k32_32_32_32Float) << 20u | (side - 1u) << 30u,
              (side - 1u) >> 2u | (side - 1u) << 14u,
              static_cast<u32>(Prospero::ImageType::kColor2D) << 28u |
                  static_cast<u32>(Prospero::TileMode::kLinear) << 20u | DstSel(4, 5, 6, 7)};
        };
        const auto put = [&](uint64_t table, u32 at, u32 image) {
          std::memcpy(reinterpret_cast<void *>(table + at * 32u), row(image).data(), 32u);
        };
        // All begin with the same texture, as the game's tables do from frame to frame: the draw threads expect of a new
        // table what the last one of its size began with, and another texture would hold back a whole group.
        constexpr std::array<u32, 4> images_b{0, 5, 6, 7}, images_c{0, 2, 1, 3};
        for (u32 i = 0; i < 4; ++i) put(table_a, i, i), put(table_b, i, images_b[i]), put(table_c, i, images_c[i]);
        uint64_t last_table = table_a; // For messages.
        const auto pick = [&](uint64_t table) {
          last_table = table;
          load(picking_address, table);
          registers.SetPsInputEna(0x102);
          registers.SetPsInputAddr(0x102);
        };
        const auto sample = [&](u32 constant) {
          registers.SetPsInputEna(2);
          registers.SetPsInputAddr(2);
          shaders.SetPsShaderBase(sampling_address);
          use(texture, constant);
        };
        const auto open_pass = [&] {
          sample(8);
          registers.SetGenericScissor(side - 1, side - 1, side, side, false);
          (void)draw(0);
        };
        const auto passed = [&] { return mode == 1 ? drawn.sums.shorts : of(DrawCount::Doubt::None); };
        u32 heaps = 0;
        const auto loud_for = [&](Loud why) { return drawn.sums.loud[static_cast<size_t>(why)]; };
        for (const auto table : {table_a, table_b}) {
          pick(table);
          warm_up();
          warm_up();
        }
        (void)read(target); // Their pipeline is built.
        pick(table_a);
        plot(side * 7u);
        record(group);
        (void)read(target);
        for (const auto *module : PipelineCacheTestAccess::Modules(context.GetPipelineCache())) {
          heaps += module->info.info.uses_image_heap ? 1u : 0u;
        }
        Require(name, "picking shader", heaps != 0, "its table is not resident, so nothing here tests the image heap");
        // So many draws of a group have to pass at least: one more than the first may still have to do for the heap, as
        // the upload of a texture is a change of it.
        constexpr u32 most = group - 3;
        // change: between the look of the draw threads and the draws. images: of the rows, behind it.
        u32 group_row = 7;
        const auto pick_group = [&](const char *what, uint64_t table, std::array<u32, 4> images, auto &&change) {
          const u32 first_pixel = side * group_row;
          group_row = group_row == 13 ? 7 : group_row + 1;
          pick(table);
          plot(first_pixel);
          require_made(what, group);
          change();
          open_pass();
          drawn.sums = {};
          record(group);
          const auto pixels = read(target);
          for (u32 i = 0; i < 4; ++i) require_pixels(what, pixels, first_pixel + i * 2u, 2, first_texels[images[i]]);
        };
        // So many draws the heap has to hold back, and so many of the others at least have to pass.
        const auto require_loud = [&](const char *what, uint64_t least, uint64_t passing) {
          Require(name, what, !recipes || (of(DrawCount::Doubt::HeapLoud) >= least && passed() >= passing),
                  "mode " + std::to_string(mode) + ", held back for the heap: " +
                      std::to_string(of(DrawCount::Doubt::HeapLoud)) + ", passed: " + std::to_string(passed()) + counted() +
                      "; now " + ImageHeapTestAccess::Describe(context.GetImageHeap(), last_table));
        };
        pick_group("quiet heap", table_a, {0, 1, 2, 3}, nothing_between);
        require_count("quiet heap", passed(), group);
        pick_group("table stored to after the look", table_a, {5, 1, 2, 3}, [&] { put(table_a, 0, 5); });
        require_loud("table stored to after the look", 1, most);
        put(table_a, 0, 0);
        pick_group("table stored to before the look", table_a, {0, 1, 2, 3}, nothing_between);
        require_loud("table stored to before the look", 1, most);
        pick_group("table at another address", table_c, images_c, nothing_between);
        require_loud("table at another address", 1, most);
        // Written by the card before the draws were noted. Guest memory has the old row.
        (void)buffers.ObtainBuffer(table_a, 32, true);
        for (u32 word = 0; word < 8; ++word) buffers.FillBuffer(table_a + word * 4u, 4, row(6)[word], false);
        pick_group("table written by the card", table_a, {6, 1, 2, 3}, nothing_between);
        require_loud("table written by the card", 1, 1);
        Require(name, "table written by the card", !recipes || loud_for(Loud::CardTable) != 0,
                "no draw was held back for the card's write to its table");
        // The card clears an image, which takes it out of the layout to be read.
        auto &images = context.GetTextureCache();
        pick_group("image written by the card", table_a, {6, 1, 2, 3}, [&] {
          const auto image = images.FindImageFromRange(picture(2), side * side * 16u, false);
          Require(name, "image of a table", static_cast<bool>(image), "a picture has no image");
          TextureCacheTestAccess::ClearImage(images, scheduler.Current(), image,
                                             {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}, {});
          first_texels[2] = {};
        });
        require_loud("image written by the card", 1, most);
        // A picture of table_a and, in another view, of table_c as the target. Meanwhile draws of these tables are held
        // back, whatever they pick, and those of table_b are not. They pick row 3, so none reads the target.
        set_constant(11, 3.0f);
        auto other_view = row(1);
        other_view[3] = (other_view[3] & ~0xfffu) | DstSel(5, 4, 6, 7);
        std::memcpy(reinterpret_cast<void *>(table_c + 64u), other_view.data(), 32u);
        const auto open_picture_pass = [&] {
          registers.SetColorBase(0, {.addr = picture(1)});
          sample(11);
          registers.SetGenericScissor(0, 0, 1, 1, false);
          (void)draw(0);
          first_texels[1] = {4, 2, 3, 4};
        };
        u32 line = 1;
        const auto record_row_3 = [&](const char *what, uint64_t table) {
          pick(table);
          plot(side * line + 8u);
          line = line == 13 ? 1 : line + 1;
          require_made(what, group);
          drawn.sums = {};
          record(group);
        };
        for (const bool other_first : {true, false}) {
          open_picture_pass();
          if (other_first) {
            record_row_3("other table in the pass", table_b);
            require_loud("other table in the pass", 0, most);
          }
          for (const auto table : {table_a, table_c}) {
            record_row_3("table of the target", table);
            require_loud("table of the target", 1, 0);
            require_count("table of the target", passed(), 0);
          }
          record_row_3("other table behind them", table_b);
          require_loud("other table behind them", 0, most);
          // Behind the pass the picture waits for a draw that could read it.
          registers.SetColorBase(0, {.addr = target});
          if (other_first) {
            pick_group("other table behind the pass", table_b, images_b, nothing_between);
            require_loud("other table behind the pass", 0, most);
          }
          pick_group("picture that was the target", table_a, {6, 1, 2, 3}, nothing_between);
          require_loud("picture that was the target", 1, most);
        }
        if (recipes) { // Without the check the draws pass (1), which the usual way finds (2).
          open_picture_pass();
          record_row_3("table of the target", table_a);
          const auto known = wrong_of(DrawCount::Wrong::Heap);
          DrawCount::s_plants_blind = true;
          record_row_3("table of the target without the check", table_a);
          DrawCount::s_plants_blind = false;
          require_count("table of the target without the check",
                        mode == 1 ? drawn.sums.shorts : wrong_of(DrawCount::Wrong::Heap) - known, group);
          registers.SetColorBase(0, {.addr = target});
        }
        pick_group("freed image", table_a, {6, 1, 2, 3}, [&] { images.UnmapMemory(picture(3), 0x1000u); });
        require_loud("freed image", 1, 1);
        // A texture of the table loses its memory, which costs one look, and gets it back with other bytes.
        const auto revives = std::exchange(g_heap_revive, true);
        context.UnmapMemory(picture(3), 0x1000u);
        pick(table_a);
        plot(side * 13u);
        open_pass();
        drawn.sums = {};
        record(group);
        require_loud("unmapped texture", 1, most);
        context.MapMemory(picture(3), 0x1000u);
        fill_picture(3, 5000.0f);
        pick_group("texture mapped again", table_a, {6, 1, 2, 3}, nothing_between);
        require_loud("texture mapped again", 1, most);
        // Only the short way uses the table for more frames than the collector waits.
        pick_group("before the frames", table_a, {6, 1, 2, 3}, nothing_between);
        pick(table_a);
        open_pass();
        pick(table_a);
        drawn.sums = {};
        constexpr u32 frames = 6;
        for (u32 frame = 0; frame < frames; ++frame) {
          plot(side * 13u);
          record(group);
          context.GetImageHeap().RunGarbageCollector();
        }
        require_count("table of the short way", passed(), frames * group);
        // Without the check the old row is drawn (1), or the usual way has something to do after all (2).
        if (recipes) {
          const auto known = wrong_of(DrawCount::Wrong::Heap);
          pick(table_a);
          plot(224);
          put(table_a, 0, 7);
          open_pass();
          drawn.sums = {};
          DrawCount::s_plants_blind = true;
          record(group);
          DrawCount::s_plants_blind = false;
          const bool old = std::bit_cast<float>(read(target).at(224 * 4)) != first_texels[7][0];
          Require(name, "draws without the check of the heap",
                  mode == 1 ? drawn.sums.shorts == group && old : wrong_of(DrawCount::Wrong::Heap) != known && !old,
                  "short: " + std::to_string(drawn.sums.shorts) + ", wrong answers: " +
                      std::to_string(wrong_of(DrawCount::Wrong::Heap) - known) + (old ? ", old row" : ", new row"));
        } else {
          put(table_a, 0, 7);
        }
        pick_group("table behind it", table_a, {7, 1, 2, 3}, nothing_between);
        g_heap_revive = revives;
        sample(8);
      }

      // A tessellation draw without its shaders is dropped before its targets are looked at. The draws behind it share
      // its context and need the other target.
      set_constant(10, 3.0f);
      use(texture, 10);
      plot(96);
      record(group);
      registers.SetColorBase(0, {.addr = other});
      registers.SetGenericScissor(8, 6, 9, 7, false);
      for (u32 i = 0; i < group; ++i) {
        processor.GetUcfg().SetPrimitiveType(i == 0 ? Prospero::PrimitiveType::kPatch
                                                    : Prospero::PrimitiveType::kTriList);
        runs->Add(DrawAutoArgs{.vertex_count = 3, .instance_count = 1}, {}, Pm4::IT_DRAW_INDEX_AUTO,
                  {registers, processor.GetUcfg(), shaders}, i == 0);
      }
      wait();
      require_made("recipes behind a refused draw", group - 1);
      const auto dropped = RenderExecutorTestAccess::ShadowCounts(executor)[1];
      const auto pass = scheduler.Current().OpenPass();
      record(1);
      // With the pass of the old target still open only the registers tell the next draw that it needs another.
      Require(name, "refused draw",
              RenderExecutorTestAccess::ShadowCounts(executor)[1] == dropped + 1 && pass != 0 &&
                  scheduler.Current().OpenPass() == pass,
              "the tessellation draw was not dropped, or the pass before it ended, so nothing was tested");
      drawn.sums = {};
      record(group - 1);
      require_count("other targets", of(DrawCount::Doubt::Targets), 1);
      require_count("short way behind a refused draw", mode == 1 ? drawn.sums.shorts : of(DrawCount::Doubt::None), group - 2);
      require_pixels("targets behind a refused draw", read(other), 6 * side + 8, 1, {4, 2, 3, 4});
      Require(name, "wrong answers", !checks || all_wrong() - before ==
                                                    wrong_of(DrawCount::Wrong::CardWords) +
                                                        wrong_of(DrawCount::Wrong::Unclosed) +
                                                        wrong_of(DrawCount::Wrong::Heap),
              "another answer of the short test was wrong than those that had to be");
      auto behind = read(target);
      behind.resize(size_t{side} * 14u * 4u); // The last two rows are of draws without a check.
      result.insert(result.end(), behind.begin(), behind.end());
    }

    registers.SetGenericScissor(0, 0, side, side, false);
    registers.SetColorBase(0, {.addr = target});
    shaders.SetPsShaderBase(sampling_address);
    if (mode == 1 && context.GetGraphics().maintenance7_enabled) {
      // The recipe of the first draw runs again behind the second, from a buffer that has no state yet.
      use(texture, 3);
      (void)draw(1);
      const auto recipe = RenderExecutorTestAccess::Recipe(executor);
      auto state = scheduler.GetDynamicState();
      state.Invalidate();
      use(texture, 7);
      (void)draw(0);
      ChunkBuffers chunks(context.GetGraphics(), scheduler.GetMasterSemaphore(), 1, vk::CommandBufferLevel::eSecondary);
      PassFormats formats;
      formats.colors[0] = vk::Format::eR32G32B32A32Sfloat;
      formats.color_count = 1;
      RecordRecipe(context.GetGraphics(), chunks.BeginInPass(0, formats), recipe, state);
      const auto piece = chunks.End(0);
      scheduler.Current().BeginRendering(RenderExecutorTestAccess::Rendering(executor), true);
      scheduler.RunInPass({&piece, 1});
      const auto pixels = read(target);
      float word = 0;
      std::memcpy(&word, reinterpret_cast<const void *>(constant_at(3)), sizeof(word));
      const std::array<u32, 4> wanted{std::bit_cast<u32>(1.0f + word), std::bit_cast<u32>(2.0f),
                                      std::bit_cast<u32>(3.0f), std::bit_cast<u32>(4.0f)};
      bool same = true;
      for (size_t i = 0; i < pixels.size(); ++i) same &= pixels[i] == wanted[i % 4];
      Require(name, "recipe in a buffer of its own", same, "the draw gave other pixels than through the scheduler");
      scheduler.Finish();
    }

    if (mode != 2 || g_worker_reads != 1 || g_look_ahead != 1) return;
    using Doubt = DrawCount::Doubt;
    auto &cache = context.GetTextureCache();
    Require(name, "movable draws", drawn.sums.movable != 0, "no draw counted as one that can move");
    drawn.row = 16;
    drawn.sums = {};
    drawn.EndRow();
    Require(name, "rows", drawn.sums.in_rows == std::array<uint64_t, 3>{16, 16, 0} && drawn.row == 0,
            "a row of draws was counted wrong");
    DrawAutoArgs args{.vertex_count = 3, .instance_count = 1};
    ImageId sampled;
    use(texture, 1);
    const auto add = [&](u32 draws) {
      for (u32 i = 0; i < draws; ++i) {
        runs->Add(args, {}, Pm4::IT_DRAW_INDEX_AUTO, {registers, processor.GetUcfg(), shaders}, false);
      }
    };
    const auto record = [&] {
      auto &noted = runs->Next();
      scheduler.BindRegisters(*noted.context, noted.user_config, noted.shaders);
      (void)executor.DrawAuto(scheduler.Current(), args, &noted);
      if (!noted.pixel_bindings.images.empty()) sampled = noted.pixel_bindings.images[0].image_id;
      runs->Done();
      scheduler.BindRegisters(registers, processor.GetUcfg(), shaders);
    };
    const auto wrong = [&] { return std::accumulate(drawn.wrong.begin(), drawn.wrong.end(), uint64_t{0}); };
    // Uploads the constants for good: a buffer holds them, and their pages are closed.
    const auto clean = [&] { (void)buffers.ObtainBuffer(constants, 0x10000, false); };
    const auto settle = [&] {
      for (u32 round = 0; round < 2; ++round) {
        add(group);
        wait();
        while (!runs->Empty()) record();
      }
    };
    DrawCount::Sums seen; // Of the last check.
    // So many draws have this doubt, and so many answers are wrong.
    const auto check = [&](const char *what, Doubt doubt, uint64_t draws, uint64_t faults, auto &&before,
                           auto &&between) {
      before();
      const auto faults_before = wrong();
      drawn.sums = {};
      add(group);
      wait();
      between();
      while (!runs->Empty()) record();
      std::string all;
      for (const auto number : drawn.sums.doubts) all += " " + std::to_string(number);
      all += ", stay by cause:";
      for (const auto number : drawn.sums.stays) all += " " + std::to_string(number);
      Require(name, what,
              drawn.sums.movable == group && drawn.sums.doubts[static_cast<size_t>(doubt)] == draws &&
                  wrong() - faults_before == faults,
              "doubts:" + all + ", wrong: " + std::to_string(wrong() - faults_before) + ", could move: " +
                  std::to_string(drawn.sums.movable));
      seen = drawn.sums;
      settle();
    };
    const auto nothing = [] {};
    // Takes the image out of the access it is sampled in, without a command, so that the pass stays open.
    const auto change_state = [&] {
      auto &image = cache.GetImage(sampled);
      (void)image.GetBarriers(image.ReadLayout(), vk::AccessFlagBits2::eMemoryRead,
                              vk::PipelineStageFlagBits2::eAllCommands, {});
    };
    clean();
    settle();
    check("nothing changed", Doubt::None, group, 0, nothing, nothing);
    // The first draw settles the image again, and what the draw threads found holds for the others.
    check("image state", Doubt::ImageUnsettled, 1, 0, nothing, change_state);
    check("image written", Doubt::ImageUnsettled, 1, 0, nothing, [&] {
      TextureCacheTestAccess::ClearImage(cache, scheduler.Current(), sampled,
                                         {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}, {});
    });
    check("pass ended", Doubt::PassEnded, 1, 0, nothing, [&] { scheduler.Current().EndRendering(); });
    check("new buffer", Doubt::BufferChanged, group, 0, nothing,
          [&] { (void)buffers.FindBuffer(base + 0x80000, 0x10000); });
    check("joined buffer", Doubt::BufferChanged, group, 0, nothing,
          [&] { (void)buffers.ObtainBuffer(constants - 0x4000, 0x18000, false); });
    check("write of the card", Doubt::CardWrite, group, 0, nothing,
          [&] { (void)buffers.ObtainBuffer(constants + 0x8000, sizeof(u32), true); });
    const auto ranges = [&](DrawLook::Range range) { return seen.ranges[static_cast<size_t>(range)]; };
    check("small range to upload", Doubt::None, group, 0, [&] { set_constant(1, 5.0f); }, nothing);
    Require(name, "small copies", ranges(DrawLook::Range::Copied) == group && seen.stored == 0,
            "a small range was not copied by the draw threads, or with other bytes");
    check("stored anew after the copy", Doubt::None, group, 0, [&] { set_constant(1, 7.0f); }, [&] { set_constant(1, 8.0f); });
    Require(name, "other bytes", seen.stored == group, "a store after the copy did not show");
    clean();
    settle();
    // Copied by the draw threads, and then uploaded with the page: the usual way takes it from a buffer, where its
    // descriptor begins four bytes before it. The words that say so differ, and what the shader reads does not.
    shaders.SetPsUserSgpr(8, static_cast<u32>(constant_at(1) + 4u));
    check("uploaded after the copy", Doubt::PassEnded, 1, 0, [&] { set_constant(1, 5.0f); }, [&] {
      clean();
      scheduler.Current().EndRendering();
    });
    Require(name, "uploaded after the copy",
            ranges(DrawLook::Range::Copied) == group && seen.doubts[static_cast<size_t>(Doubt::None)] == group - 1 &&
                seen.stored == 0,
            "the draws did not go through copies, or the recipes were not compared");
    use(texture, 1);
    settle();
    shaders.SetPsUserSgpr(10, 0x8000u);
    check("large range to upload", Doubt::DirtyRange, group, 0, [&] { set_constant(1, 9.0f); }, nothing);
    Require(name, "uploads", ranges(DrawLook::Range::Upload) == group, "a large range was not left to the GPU thread");
    shaders.SetPsUserSgpr(10, 4u);
    check("stored after the look", Doubt::None, group, 0, [&] { clean(); settle(); }, [&] { set_constant(1, 6.0f); });
    clean();
    settle();
    for (const u32 plant : {1u, 2u}) {
      check(plant == 1 ? "another draw call" : "another word", Doubt::None, group, group,
            [&] { DrawRunsTestAccess::PlantInRecipes(*runs, plant); }, [&] { DrawRunsTestAccess::PlantInRecipes(*runs, 0); });
    }
    check("missing stamp", Doubt::None, group, 1, nothing, [&] {
      ImageStamps::s_plants_missing = true;
      change_state();
      ImageStamps::s_plants_missing = false;
    });
    clean();
    settle();
    // In the same buffer, on a page that no read has begun on.
    check("page without a lookup", Doubt::None, group, 0, [&] { use(texture, 256); }, nothing);
    use(texture, 1);
    // Only an image at the address of a formatted read can hold newer texels.
    shaders.SetPsShaderBase(formatted_address);
    settle();
    scheduler.Finish(); // Its pipeline is new, and draws stay while it is built.
    check("formatted read", Doubt::None, group, 0, settle, nothing);
    shaders.SetPsUserSgpr(8, static_cast<u32>(other));
    shaders.SetPsUserSgpr(9, static_cast<u32>(other >> 32u));
    shaders.SetPsUserSgpr(10, 0x8000u); // Too large for a copy.
    check("newer texels in an image", Doubt::Texels, group, 0, settle, nothing);
    shaders.SetPsShaderBase(sampling_address);
    use(texture, 1);
    // A target with fewer layers than the image at its address, as the first maps of a shadow map array are.
    const uint64_t layered = base + 0x580000;
    registers.SetColorBase(0, {.addr = layered});
    registers.SetColorView(0, {.last_array_slice_index = 1});
    (void)draw(0);
    registers.SetColorView(0, {});
    check("target in an array", Doubt::None, group, 0, settle, nothing);
    Require(name, "target in an array", seen.targets_again == 0,
            "a target was looked up again by " + std::to_string(seen.targets_again) + " draws, though nothing changed");
    // The same image found again is no wrong answer.
    check("target looked up again", Doubt::None, group, 0, nothing,
          [&] { context.GetResolveCache().Invalidate({layered, side * side * 16u}); });
    Require(name, "target looked up again", seen.targets_again == 1,
            std::to_string(seen.targets_again) + " draws looked their target up again and not 1");
    registers.SetColorBase(0, {.addr = target});
    // Records that only the card has. Guest memory has none there.
    const uint64_t card_records = base + 0x38000;
    const vk::DrawIndirectCommand written{3, 1, 0, 0};
    (void)buffers.ObtainBuffer(card_records, sizeof(written), true);
    for (u32 i = 0; i < 4; ++i) {
      buffers.FillBuffer(card_records + i * 4u, 4, std::bit_cast<std::array<u32, 4>>(written)[i], false);
    }
    args.indirect = {.address = card_records, .count = 1, .stride = sizeof(written)};
    check("records of the card", Doubt::None, group, 0, settle, nothing);
    args.indirect = {};
    settle();
    // A store that waits behind half of the draws. Those behind it cannot know what it changes.
    drawn.sums = {};
    add(group / 2);
    wait();
    const u32 packet = 0;
    Require(name, "noted store", runs->NoteStore(&packet, {constants + 0x9000, sizeof(u32)}), "there was no room for it");
    add(group / 2);
    wait();
    for (u32 i = 0; i < group / 2; ++i) record();
    Require(name, "turn of the store", runs->NextStore() != nullptr, "the store did not come behind its draws");
    runs->StoreDone();
    runs->StoreMade();
    while (!runs->Empty()) record();
    Require(name, "store in between",
            drawn.sums.doubts[static_cast<size_t>(Doubt::None)] == group / 2 &&
                drawn.sums.doubts[static_cast<size_t>(Doubt::StoreToCome)] == group / 2,
            "the draws behind a noted store were not told from those before it");
    const auto times = runs->TakeTimes();
    Require(name, "thread times", times.working != 0 && times.awake != 0 && times.threads != 0,
            "the work of the draw threads was not timed");
  });
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  return result;
}

void CheckParallelDraws(VulkanHarness &vulkan) {
  const int parallel = g_parallel_draws;
  std::vector<u32> usual;
  for (const auto [mode, few] : {std::pair{0, false}, {1, true}, {1, false}, {2, false}}) {
    g_parallel_draws = mode;
    const auto blocks = std::exchange(DrawStream::s_blocks, few ? 2u : DrawStream::s_blocks); // So that they run out.
    const auto pixels = DrawParallel(vulkan, mode);
    DrawStream::s_blocks = blocks;
    if (mode == 0) {
      usual = pixels;
      Require("ParallelDraws", "draws show", std::ranges::any_of(usual, [&](u32 word) { return word != usual[0]; }),
              "all pixels are the same, so nothing was tested");
      continue;
    }
    Require("ParallelDraws", "pixels", pixels == usual, "mode " + std::to_string(mode) + " drew something else than 0");
    CheckDrawRuns(vulkan);
    CheckDrawRuns(vulkan, true);
  }
  g_parallel_draws = parallel;
  std::printf("[gpu]     %-32s ok\n", "ParallelDraws");
}

// gpuBackend.repeatDispatches: rows of dispatches of one shader that all write one range again and another one that moves
// must store the same with 0, 1 and 2. In between: a table that the command list rewrites, so that only a read moves, a
// dispatch that changes no range, a read of what the one before it has just written, a buffer that is made and one that
// is joined, a label, and a table that a dispatch writes and the CPU has to read back. With plants every range counts as
// the same, which the check has to find.
void RepeatDispatches(VulkanHarness &vulkan, int mode, bool plants) {
  constexpr const char *name = "RepeatedDispatches";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x400000, step = 0x40;
  constexpr uint64_t page = BufferCache::CACHING_PAGESIZE;
  constexpr uint64_t commands_at = base + 0x10000, table = base + 0x40000, label_at = base + 0x50000;
  constexpr uint64_t again = base + 0x60000, output = base + 0x100000, sources = base + 0x200000, made = base + 0x300000;
  constexpr u32 count = 100, rounds = 4;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  g_repeat_dispatches = mode;
  g_plants_same_ranges = plants;
  auto &counts = DispatchRepeats::g_short;
  counts = {};
  RenderContext context(vulkan.RuntimeContext());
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
  // s_load_dwordx4 s[8:11], s[0:1]; stores s2 plus the word of s[8:11] to s[4:7] and s[12:15].
  std::vector<u32> code{EncodeSmem0(0x02, 8, 0), EncodeSmem1(0, 125), EncodeVop1(0x01, 0, InlineU32(0)),
                        EncodeMubuf0(0x0cu, 0, false, false), EncodeMubuf1(1, 2, 0), EncodeVop2(0x25, 1, 2, 1),
                        EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0),
                        EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 3, 0)};
  AppendEnd(&code);
  std::memcpy(mapped, code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  const auto low = [](uint64_t address) { return static_cast<u32>(address); };
  const auto high = [](uint64_t address) { return static_cast<u32>(address >> 32u); };
  const auto source = [](u32 i) { return sources + i * step; };
  // Bounds mode 3, as in CheckFinishedBuffers.
  constexpr u32 format = DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u) | 3u << 28u;
  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  std::map<uint64_t, u32> words; // What memory has to hold.
  for (u32 i = 0; i < 4; ++i) {
    words[source(i)] = 100u * (i + 1u);
    *reinterpret_cast<u32 *>(source(i)) = words[source(i)];
  }
  for (u32 round = 0; round < rounds; ++round) {
    const bool last_round = round + 1 == rounds;
    // As the guest does, whose stores wait for what the GPU wrote.
    const std::array<u32, 4> descriptor{low(source(0)), high(source(0)), 4u, format};
    std::memcpy(reinterpret_cast<void *>(table), descriptor.data(), sizeof(descriptor));
    words[table] = descriptor[0];
    uint64_t from = source(0);
    std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO, low(base >> 8u), low(base >> 40u),
                          KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 16u << 1u};
    const auto dispatch = [&](uint64_t to, u32 number, u32 bytes = 4u) {
      list.insert(list.end(), {KYTY_PM4(18, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0, low(table), high(table),
                               number, 0u, low(to), high(to), bytes, format, 0u, 0u, 0u, 0u, low(again), high(again), 4u,
                               format, KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
      const u32 value = number + words[from];
      words[to] = words[again] = value;
    };
    const auto flush = [&] { list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x407u}); };
    const auto read_from = [&](uint64_t address) {
      from = address;
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0x100u, low(table), high(table), low(address)});
      words[table] = low(address);
    };
    for (u32 i = 0; i < count; ++i) {
      const auto to = output + i * step;
      const u32 number = (round + 1u) * 1000u + i;
      switch (i) {
      case 20: // Only the range it reads moves, for which the table is rewritten.
        flush();
        read_from(source(1));
        dispatch(to - step, number);
        break;
      case 30: // No range moves.
        flush();
        dispatch(to - step, number);
        break;
      case 40: // Written by this one alone, read by the next, which moves nothing else.
        flush();
        dispatch(to, number);
        flush();
        read_from(again);
        dispatch(to, number + 7u);
        flush();
        read_from(source(2));
        break;
      case 50: dispatch(made + round * 4 * page, number); break;              // Without a buffer so far.
      case 60: dispatch(output + page - step, number, 2 * step); break;       // Beyond the end of the buffer.
      case 70: {
        dispatch(to, number);
        words[label_at] = number;
        list.insert(list.end(), {KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x28u | 5u << 8u, 1u << 29u, low(label_at),
                                 high(label_at), number, 0, 0});
        break;
      }
      case 80:
        // Writes the table of the next one. Only once, as its program is not noted after that.
        if (last_round) {
          flush();
          dispatch(table, low(source(3)) - words[from]);
          flush();
          from = source(3);
        }
        dispatch(to, number);
        break;
      case count - 1: flush(); [[fallthrough]];
      default: dispatch(to, number);
      }
    }
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 16});
      std::memcpy(reinterpret_cast<void *>(commands_at), list.data(), list.size() * sizeof(u32));
      auto &cache = context.GetBufferCache();
      cache.EndDrawWindow(); // As before every list.
      cache.ApplyHostStores();
      const std::span commands{reinterpret_cast<const u32 *>(commands_at), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      Require(name, "run end", runs->Empty(), "a list ended with dispatches that were not recorded");
      for (const auto &[address, wanted] : words) {
        cache.ReadMemory(address, sizeof(u32));
        u32 got = 0;
        LibKernel::Memory::TryReadBacking(address, &got, sizeof(got));
        Require(name, "words", got == wanted,
                "mode " + std::to_string(mode) + " round " + std::to_string(round) + " address +" + Hex(low(address - base)) +
                    " expected " + Hex(wanted) + ", got " + Hex(got));
      }
    });
  }
  std::printf("%s: mode %d%s: %llu of %llu the short way, %llu writes repeated, %llu grouped, %llu joined notes, %llu late, "
              "%llu wrong\n", name, mode, plants ? " planted" : "", static_cast<unsigned long long>(counts.why[0]),
              static_cast<unsigned long long>(counts.dispatches), static_cast<unsigned long long>(counts.writes),
              static_cast<unsigned long long>(counts.grouped), static_cast<unsigned long long>(counts.kept),
              static_cast<unsigned long long>(counts.late), static_cast<unsigned long long>(counts.wrong));
  const bool used = counts.why[0] != 0 && counts.grouped != 0 && counts.kept != 0;
  Require(name, "use", mode == 0 ? counts.dispatches == 0 && counts.kept == 0 && counts.writes == 0
                                 : used && (counts.writes != 0) == (mode == 1),
          "no dispatch took the short way, or one did with it off or only checked");
  Require(name, "check", (counts.wrong != 0) == plants, "the short way was wrong, or the check missed a wrong range");
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    auto &cache = context.GetBufferCache();
    (void)cache.ObtainBuffer(output, sizeof(u32), true);
    cache.KeepUnstamped();
    Require(name, "waiting notes",
            cache.IsNotedWrite(output, sizeof(u32)) && !cache.IsNotedWrite(output, 2 * sizeof(u32)) &&
                (context.GetGraphics().transfer_queue == nullptr || cache.HasUnfinishedWrites(output, sizeof(u32))),
            "a write without a tick was not seen, or more than it");
    cache.ReadMemory(output, sizeof(u32));
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
  g_plants_same_ranges = false;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
}

void CheckRepeatedDispatches(VulkanHarness &vulkan) {
  const int repeats = g_repeat_dispatches;
  for (const int mode : {0, 1, 2}) RepeatDispatches(vulkan, mode, false);
  RepeatDispatches(vulkan, 2, true);
  DispatchRepeats::g_short = {};
  for (const int mode : {1, 2}) {
    g_repeat_dispatches = mode;
    CheckDispatchRuns(vulkan);
    CheckDispatchRuns(vulkan, true);
    CheckListsFromRuns(vulkan);
    CheckStoresInRuns(vulkan);
    CheckRunsWithHostWords(vulkan);
    CheckReadbackRuns(vulkan);
  }
  g_repeat_dispatches = repeats;
  Require("RepeatedDispatches", "other runs", DispatchRepeats::g_short.wrong == 0, "the short way was wrong");
  std::printf("[gpu]     %-32s ok\n", "RepeatedDispatches");
}

// Both, also with the GPU thread checking what the others found.
void CheckRuns(VulkanHarness &vulkan) {
  CheckDispatchRepeats();
  CheckSlowLog();
  CheckBdaTouchingBuffers(vulkan);
  const auto reads = g_worker_reads, dispatches = g_dispatch_runs, looks = g_look_ahead;
  CheckDrawRuns(vulkan);
  CheckDrawRuns(vulkan, true);
  CheckDispatchRuns(vulkan);
  CheckDispatchRuns(vulkan, true);
  CheckListsFromRuns(vulkan);
  CheckStoresInRuns(vulkan);
  CheckRunsPastWaits(vulkan);
  {
    // All again with waits in the runs, and with places in them that have to be gone back to.
    const int past = g_runs_past_waits;
    for (const auto &[mode, breaks] : {std::pair{1, 0u}, {2, 0u}, {1, 3u}}) {
      g_runs_past_waits = mode;
      DrawRuns::s_breaks_points = breaks;
      CheckDrawRuns(vulkan);
      CheckDrawRuns(vulkan, true);
      if (breaks == 0) {
        CheckDispatchRuns(vulkan);
        CheckListsFromRuns(vulkan);
        CheckStoresInRuns(vulkan);
      }
    }
    DrawRuns::s_breaks_points = 0;
    g_runs_past_waits = past;
  }
  CheckParallelDraws(vulkan);
  CheckRunsWithHostWords(vulkan);
  CheckReadbackRuns(vulkan);
  const char *const ranges = std::getenv("KYTY_DRAW_RANGES");
  if (dispatches != 0 && looks != 0 && g_front_copies != 2 && (ranges == nullptr || std::strcmp(ranges, "0") != 0)) {
    CheckRepeatedDispatches(vulkan);
    CheckFinishedBuffers(vulkan);
    const int finishes = g_finish_buffers;
    for (const int mode : {1, 2}) {
      g_finish_buffers = mode;
      CheckDrawRuns(vulkan);
      CheckDrawRuns(vulkan, true);
      CheckDispatchRuns(vulkan);
      CheckListsFromRuns(vulkan);
      CheckStoresInRuns(vulkan);
    }
    g_finish_buffers = finishes;
    Require("FinishedBuffers", "other runs", PerfDiag::GetStats().finished_wrong == 0,
            "a buffer that a draw thread finished was wrong");
  }
  if (reads == 1 && dispatches == 1) {
    g_worker_reads = g_dispatch_runs = 2;
    if (looks == 1) g_look_ahead = 2;
    CheckDrawRuns(vulkan);
    CheckDrawRuns(vulkan, true);
    CheckDispatchRuns(vulkan);
    CheckDispatchRuns(vulkan, true);
    CheckRunsWithHostWords(vulkan);
    CheckReadbackRuns(vulkan);
    g_worker_reads = g_dispatch_runs = 1;
    g_look_ahead = looks;
  }
}
