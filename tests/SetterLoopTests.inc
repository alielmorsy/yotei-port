// KYTY_SETTER_LOOP: rows of packets that only set registers, mixed with all that can stand between them. The list is
// cut behind each of its packets in turn, and the registers have to be the same there as on the long way. So rows end
// at the end of a list, before a jump, at the end of a called list and at a wait that does not hold yet.
void CheckSetterRows(VulkanHarness &vulkan) {
  constexpr const char *name = "SetterRows";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t commands_at = base + 0x10000, lists = base + 0x80000, pairs = base + 0x90000;
  constexpr uint64_t gate = base + 0xa0000, output = base + 0x100000;
  constexpr u32 count = 24, kinds = 8, waits_at = 12, junk = 1;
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
  const auto value = [](u32 i) { return 1000u + i; };
  const auto out = [](u32 i) { return output + i * step; };
  const auto list_of = [](u32 i) { return lists + i * step; };
  const auto pair_of = [](u32 i) { return pairs + i * step; };

  std::vector<u32> list;
  std::vector<u32> ends; // Of the packets.
  const auto add = [&](std::initializer_list<u32> packet) {
    list.insert(list.end(), packet);
    ends.push_back(static_cast<u32>(list.size()));
  };
  const auto set = [&](u32 reg, u32 word) { add({KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), reg, word}); };
  add({KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO, low(base >> 8u), low(base >> 40u)});
  set(Pm4::COMPUTE_PGM_RSRC2, 8u << 1u);
  for (u32 i = 0; i < count; ++i) {
    set(value_register, junk);
    add({KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0 + 4, low(out(i)), high(out(i))});
    add({KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_PUSH_MARKER), 'M'});
    add({KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0 + 6, 4u,
         DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u)});
    add({KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, 1), Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc6000006u});
    if (i == waits_at) {
      add({KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13u, low(gate), high(gate), 1u, 0xffffffffu, 4u});
    }
    add({KYTY_PM4(3, Pm4::IT_NOP, Pm4::R_ZERO), 0, 0});
    set(Pm4::SPI_SHADER_USER_DATA_PS_0 + i % 8u, i + 1u);
    set(Pm4::SPI_SHADER_USER_DATA_GS_0 + i % 8u, i + 2u);
    add({KYTY_PM4(5, Pm4::IT_SET_UCONFIG_REG_INDIRECT, 0), low(pair_of(i)), high(pair_of(i)), 0, 2});
    add({KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_POP_MARKER), 0});
    const auto from_list = [&] {
      add({KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), low(list_of(i)), high(list_of(i)), 0, 1});
    };
    switch (i % kinds) {
      case 0: set(value_register, value(i)); break;
      case 1: from_list(); break;
      case 2:
        add({KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x407u});
        add({KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), 0, 0, 0, 0, 0, 0, 0});
        set(value_register, value(i));
        from_list(); // Behind a flush.
        break;
      case 3: // The list is not there before the store.
        add({KYTY_PM4(6, Pm4::IT_WRITE_DATA, 0), 0x100u, low(list_of(i)), high(list_of(i)), value_register, value(i)});
        from_list();
        break;
      case 4: add({KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), low(list_of(i)), high(list_of(i)), 6}); break;
      case 5: // With a predicate, which is not set.
        add({KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0) | 1u, value_register, value(i)});
        set(Pm4::SPI_SHADER_USER_DATA_PS_0, i);
        break;
      case 6:
        set(Pm4::SH_NOP, junk);
        add({KYTY_PM4(4, Pm4::IT_SET_CONTEXT_REG, 0), Pm4::PA_SC_GENERIC_SCISSOR_TL, 0x80000000u, 16u | 16u << 16u});
        set(value_register, value(i));
        break;
      default: // The dispatch has to come behind the label.
        add({KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x28u | 5u << 8u, 1u << 29u, low(out(i)), high(out(i)), junk, 0, 0});
        set(value_register, value(i));
    }
    add({KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
  }
  set(value_register, junk); // A row at the end of the whole list.
  set(Pm4::COMPUTE_USER_DATA_0 + 3, 77u);

  struct Registers {
    HW::Shader shaders;
    HW::UserConfig user_config;
    bool operator==(const Registers &) const = default;
  };
  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  bool mapped_yet = false;
  // Returns the registers where the list stopped at the wait, if it did, and at its end.
  const auto run = [&](u32 dwords, int mode) {
    std::vector<Registers> got;
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (!std::exchange(mapped_yet, true)) context.MapMemory(base, size);
      auto &cache = context.GetBufferCache();
      for (u32 i = 0; i < count; ++i) {
        const std::array<u32, 6> called{KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), value_register, junk,
                                        KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), value_register, value(i)};
        const std::array<u32, 2> reg{value_register, i % kinds == 3 ? junk + 1u : value(i)};
        const std::array<u32, 4> user{Pm4::VGT_OBJECT_ID, i + 5u, Pm4::VGT_INDEX_TYPE, i & 1u};
        if (i % kinds == 4) std::memcpy(reinterpret_cast<void *>(list_of(i)), called.data(), sizeof(called));
        else std::memcpy(reinterpret_cast<void *>(list_of(i)), reg.data(), sizeof(reg));
        std::memcpy(reinterpret_cast<void *>(pair_of(i)), user.data(), sizeof(user));
      }
      *reinterpret_cast<volatile u32 *>(gate) = 0;
      std::memcpy(reinterpret_cast<void *>(commands_at), list.data(), list.size() * sizeof(u32));
      cache.EndDrawWindow(); // As before every list.
      cache.ApplyHostStores();
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 8});
      g_setter_loop = mode;
      const auto note = [&] { got.push_back({processor.GetShCtx(), processor.GetUcfg()}); };
      const std::span commands{reinterpret_cast<const u32 *>(commands_at), dwords};
      const auto submitted = ahead->Submit(0, commands);
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      auto result = processor.Process(execution, commands);
      if (result == Pm4ProcessResult::Blocked) {
        ahead->End(false);
        note();
        *reinterpret_cast<volatile u32 *>(gate) = 1;
        ahead->Begin(submitted.get());
        result = processor.Process(execution, commands);
      }
      ahead->End(true);
      note();
      g_setter_loop = 0;
      Require(name, "packets", result == Pm4ProcessResult::Complete && runs->Empty(),
              "the list did not finish, or left dispatches noted");
      context.GetCommandScheduler().Finish(); // The next one reuses the memory.
    });
    return got;
  };
  const auto check_memory = [&](const std::string &when) {
    context.GetGpu().SendCommandSync([&] {
      context.GetBufferCache().ReadMemory(output, count * step);
      for (u32 i = 0; i < count; ++i) {
        u32 got = 0;
        LibKernel::Memory::TryReadBacking(out(i), &got, sizeof(got));
        Require(name, "order", got == value(i),
                "dispatch " + std::to_string(i) + " stored " + Hex(got) + " instead of " + Hex(value(i)) + when);
      }
    });
  };
  const int loop = g_setter_loop;
  const auto all = static_cast<u32>(list.size());
  (void)run(all, 0); // Finds the shader, so that the others note their dispatches.
  for (const int mode : {1, 2}) {
    g_setter_counts = {};
    for (const u32 end : ends) {
      const auto wanted = run(end, 0);
      const auto before = g_setter_counts.packets;
      const auto got = run(end, mode);
      Require(name, "registers", got == wanted,
              "with " + std::to_string(end) + " of " + std::to_string(all) + " dwords in mode " + std::to_string(mode));
      Require(name, "rows", g_dispatch_runs == 0 || end != all || g_setter_counts.packets - before > 4u * count,
              "only " + std::to_string(g_setter_counts.packets - before) + " packets went the short way");
    }
    check_memory(" in mode " + std::to_string(mode));
    Require(name, "check mode", g_setter_counts.wrong == 0 && (g_dispatch_runs == 0 || (mode == 2) == (g_setter_counts.checked != 0)),
            "the long way would have done something else, or was not asked");
  }
  g_setter_loop = loop;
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

// The tests of runs once more with the loop: pixels, stores, early lists, waits, and places to go back to.
void CheckSetterLoop(VulkanHarness &vulkan) {
  CheckSetterRows(vulkan);
  const int loop = g_setter_loop, past = g_runs_past_waits;
  for (const int mode : {1, 2}) {
    g_setter_loop = mode;
    g_setter_counts = {};
    CheckDrawRuns(vulkan);
    CheckDrawRuns(vulkan, true);
    CheckDispatchRuns(vulkan);
    CheckListsFromRuns(vulkan);
    CheckStoresInRuns(vulkan);
    CheckRunsPastWaits(vulkan);
    g_runs_past_waits = 1;
    DrawRuns::s_breaks_points = 3;
    CheckDrawRuns(vulkan, true);
    DrawRuns::s_breaks_points = 0;
    g_runs_past_waits = past;
    Require("SetterLoop", "other runs", g_setter_counts.packets != 0 && g_setter_counts.wrong == 0,
            "no packet went the short way, or one was wrong");
  }
  g_setter_loop = loop;
}
