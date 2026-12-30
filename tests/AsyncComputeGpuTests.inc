  // Dispatches of the guest's async compute lists that touch only buffers run on the card's compute queue. Each
  // case gives the same result there as on the graphics queue. A closed gate holds the compute queue still,
  // which shows what waits for it and what does not. The timer's modes must change nothing of that.
  void CheckAsyncCompute(bool async, GpuTimer::Mode timing = GpuTimer::Mode::Submissions) {
    const bool timed = timing != GpuTimer::Mode::Submissions;
    const char *name = timed ? (async ? "AsyncComputeTimed" : "AsyncComputeOffTimed")
                             : (async ? "AsyncCompute" : "AsyncComputeOff");
    constexpr uint64_t base = 0x0000000207b00000ull;
    constexpr uint64_t size = 0x200000, block = 0x8000, code_base = base + size - 0x10000;
    constexpr u32 queue = 0x25;
    EnsureRuntimeContext();
    if (async && m_compute_queue == nullptr) {
      std::printf("[gpu]     %-32s skipped, no compute-only queue family\n", name);
      return;
    }
    m_runtime_context.async_compute = async;
    const auto old_timing = std::exchange(GpuTimer::Setting(), timing);
    // The first list goes there at once, however short.
    const auto old_lists = std::exchange(ComputeRuns::s_lists_before, 0u);
    const auto old_least = std::exchange(ComputeRuns::s_least_dispatches, 1u);
    auto &stats = PerfDiag::GetStats();
    stats.async_dispatches = 0;
    for (auto &waits : stats.async_waits) waits = 0;

    // buffer_load_dword v1, s[8:11]; v1 += add; buffer_store_dword v1, s[12:15]
    const auto adds = [](u32 add) {
      std::vector<u32> code{EncodeVop2(0x1a, 20, InlineU32(2), 0),
                            EncodeMubuf0(0x0c), EncodeMubuf1(1, 2, 20),
                            EncodeVop2(0x25, 1, InlineU32(add), 1),
                            EncodeMubuf0(0x1c), EncodeMubuf1(1, 3, 20)};
      AppendEnd(&code);
      return code;
    };
    // The same with global_load_dword v1, v20, s[0:1].
    std::vector<u32> by_address{EncodeVop2(0x1a, 20, InlineU32(2), 0),
                                EncodeFlat0(0x0c, 2), EncodeFlat1(1, 0, 0, 20),
                                EncodeVop2(0x25, 1, InlineU32(10), 1),
                                EncodeMubuf0(0x1c), EncodeMubuf1(1, 3, 20)};
    AppendEnd(&by_address);
    // A walk whose every load waits for the one before it: one group is long and leaves the card empty.
    const auto walk = [](u32 id, u32 steps) {
      std::vector<u32> code{EncodeVop2(0x1a, 20, InlineU32(2), 0), EncodeSMovB32(20, InlineU32(0))};
      AppendVMovU32(&code, 1, id);
      const auto loop = code.size();
      AppendVop3(&code, 0x169, 1, Vgpr(1), InlineU32(61)); // v_mul_lo_u32 v1, v1, 61
      code.insert(code.end(), {EncodeVop2(0x25, 1, InlineU32(17), 1),
                               EncodeVop2(0x1b, 2, 255u, 1), 0x7ffcu, // v_and_b32 v2, 0x7ffc, v1
                               EncodeMubuf0(0x0c), EncodeMubuf1(3, 2, 2),
                               EncodeVop2(0x25, 1, Vgpr(3), 1),
                               EncodeSop2(0x00, 20, 20, InlineU32(1)),
                               EncodeSopc(0x0a, 20, 255u), steps});
      code.push_back(EncodeSopp(0x05, static_cast<u32>(loop - code.size() - 1u)));
      code.insert(code.end(), {EncodeMubuf0(0x1c), EncodeMubuf1(1, 3, 20)});
      AppendEnd(&code);
      return code;
    };

    // As in the game: other threads prepare runs of dispatches.
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
    _putenv_s("KYTY_READ_AHEAD", "1");
#else
    setenv("KYTY_READ_AHEAD", "1", 1);
#endif
    RenderContext context(m_runtime_context);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
    _putenv_s("KYTY_READ_AHEAD", "");
#else
    unsetenv("KYTY_READ_AHEAD");
#endif
    context.InitializeGpu(nullptr);
    auto &gpu = context.GetGpu();
    auto &scheduler = context.GetCommandScheduler();
    auto &cache = context.GetBufferCache();
    void *mapped = reinterpret_cast<void *>(base);
    int64_t direct = -1;
    Require(name, "allocation",
            LibKernel::Memory::KernelAllocateDirectMemory(
                0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
                LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
            "guest allocation failed");
    std::memset(mapped, 0, size);

    uint64_t next_code = code_base;
    const auto place = [&](const std::vector<u32> &code) {
      const auto at = next_code;
      const auto bytes = code.size() * sizeof(u32);
      std::memcpy(reinterpret_cast<void *>(at), code.data(), bytes);
      ShaderMapUserData(at, {.type = Prospero::ShaderBinaryType::kCs,
                             .code_size_bytes = static_cast<u32>(bytes)});
      next_code += Common::AlignUp(bytes, uint64_t{256});
      return at;
    };
    // The first is for lists of the graphics queue, the next two for those of the compute queue.
    const auto plain = place(adds(1));
    const auto cloth = place(adds(10));
    const auto cloth_by_address = place(by_address);
    const auto long_cloth = place(walk(1, 14000));
    const auto wide = place(walk(2, 900));
    LibKernel::Memory::InstallGpuResources(&context);
    gpu.SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
    });

    using List = std::vector<u32>;
    const auto slot = [](u32 index) { return base + index * block; };
    constexpr u32 mode = 0x41u | 1u << Pm4::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT;
    const auto dispatch = [&](List &list, uint64_t shader, u32 from, u32 to, u32 groups = 1) {
      list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                               static_cast<u32>(shader >> 8u), static_cast<u32>(shader >> 40u),
                               KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_NUM_THREAD_X, 32, 1, 1,
                               KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 16u << 1u,
                               KYTY_PM4(18, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                               static_cast<u32>(slot(from)), static_cast<u32>(slot(from) >> 32u),
                               0, 0, 0, 0, 0, 0});
      for (const u32 index : {from, to}) {
        ShaderBufferResource buffer{};
        buffer.UpdateAddress48(slot(index));
        buffer.fields[2] = static_cast<u32>(block);
        buffer.fields[3] = DstSel(4, 5, 6, 7) |
                           (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u) | 3u << 28u;
        list.insert(list.end(), std::begin(buffer.fields), std::end(buffer.fields));
      }
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), groups, 1, 1, mode});
    };
    const auto flush = [](List &list) {
      list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x407u});
    };
    const auto low = [](const volatile u32 *at) { return static_cast<u32>(reinterpret_cast<uint64_t>(at)); };
    const auto high = [](const volatile u32 *at) {
      return static_cast<u32>(reinterpret_cast<uint64_t>(at) >> 32u);
    };
    const auto release = [&](List &list, volatile u32 *label, u32 value) {
      list.insert(list.end(), {KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x28u | 5u << 8u, 1u << 29u,
                               low(label), high(label), value, 0, 0});
    };
    const auto wait = [&](List &list, volatile u32 *label, u32 value) {
      list.insert(list.end(), {KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x10u | 3u, low(label), high(label),
                               value, UINT32_MAX, 0u});
    };
    const auto reaches = [](const volatile u32 &label, u32 value, u32 ms) {
      const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
      while (label != value) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::yield();
      }
      return true;
    };
    constexpr u32 Long = 20000, Short = 60;
    const auto store = [&](u32 index, u32 value) {
      *reinterpret_cast<volatile u32 *>(slot(index)) = value;
    };
    const auto read = [&](u32 index) {
      u32 value = 0;
      cache.ReadMemory(slot(index), sizeof(value));
      LibKernel::Memory::TryReadBacking(slot(index), &value, sizeof(value));
      return value;
    };
    const auto check = [&](u32 index, u32 expected, const char *what) {
      const auto value = read(index);
      Require(name, what, value == expected,
              "found " + std::to_string(value) + " instead of " + std::to_string(expected));
    };

    vk::SemaphoreTypeCreateInfo timeline{};
    timeline.semaphoreType = vk::SemaphoreType::eTimeline;
    vk::SemaphoreCreateInfo semaphore_info{};
    semaphore_info.pNext = &timeline;
    vk::Semaphore gate = nullptr;
    RequireVk(name, "gate", m_device.createSemaphore(&semaphore_info, nullptr, &gate), "vkCreateSemaphore");
    uint64_t gates = 0;
    const auto close = [&] {
      ++gates;
      if (!async) return;
      const vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands;
      vk::TimelineSemaphoreSubmitInfo values{};
      values.waitSemaphoreValueCount = 1;
      values.pWaitSemaphoreValues = &gates;
      vk::SubmitInfo submit{};
      submit.pNext = &values;
      submit.waitSemaphoreCount = 1;
      submit.pWaitSemaphores = &gate;
      submit.pWaitDstStageMask = &stage;
      Common::LockGuard lock(m_runtime_context.ComputeQueueMutex());
      RequireVk(name, "gate", m_compute_queue.submit(1, &submit, nullptr), "vkQueueSubmit");
    };
    const auto open = [&] {
      vk::SemaphoreSignalInfo info{};
      info.semaphore = gate;
      info.value = gates;
      RequireVk(name, "gate", m_device.signalSemaphore(&info), "vkSignalSemaphore");
    };
    const auto finish = [&] {
      gpu.WaitForIdle();
      gpu.SendCommandSync([&] { scheduler.Finish(); });
    };
    const auto table_waits = [&] {
      return stats.async_waits[static_cast<size_t>(PerfDiag::AsyncWait::Table)].load();
    };

    {
      // The buffers exist before the gate closes, so nothing changes the page table while it is.
      List list;
      for (u32 index = 1; index < 24; ++index) dispatch(list, plain, 0, index);
      gpu.Submit(list);
      finish();
    }
    // Held labels first without the early ones, which would let the third list of a round go on.
    const auto old_early_labels = std::exchange(g_async_early_labels, 0);
    const auto old_order_labels = std::exchange(g_async_order_labels, 0);
    for (u32 round = 0; round < 3; ++round) {
      // Graphics work beside dispatches that cannot go on.
      volatile u32 done = 0, beside = 0, after = 0;
      const u32 start = 100 * (round + 1);
      store(1, start);
      store(4, start + 7);
      List first, second, third;
      dispatch(first, cloth, 1, 2);
      flush(first);
      dispatch(first, round == 1 ? cloth_by_address : cloth, 2, 3);
      release(first, &done, 1);
      dispatch(second, plain, 4, 5);
      release(second, &beside, 1);
      wait(third, &done, 1);
      dispatch(third, plain, 3, 6);
      release(third, &after, 1);
      close();
      gpu.SubmitCompute(queue, first);
      gpu.Submit(second);
      gpu.Submit(third);
      Require(name, "graphics label", reaches(beside, 1, Long),
              "a list of graphics work did not run beside the compute queue");
      check(5, start + 8, "readback beside the compute queue");
      if (async) {
        bool finished = false, free = true;
        gpu.SendCommandSync([&] {
          const auto tick = scheduler.CurrentTick() - 1;
          finished = scheduler.IsFinished(tick);
          free = scheduler.IsFree(tick);
        });
        Require(name, "ticks", finished && !free,
                "a tick counted as unfinished for work of an earlier one, or freed its resources");
        Require(name, "held label", !reaches(done, 1, Short) && after == 0,
                "the guest heard of the end of dispatches that had not run");
      }
      open();
      Require(name, "label", reaches(done, 1, Long) && reaches(after, 1, Long),
              "a label was lost behind the compute queue");
      check(3, start + 20, "dispatches in order");
      check(6, start + 21, "graphics work behind a label");
    }
    g_async_early_labels = 1;
    for (u32 round = 0; round < 3; ++round) {
      // A graphics list waits for a held label and nothing else can run: the label comes at once and the
      // graphics queue waits instead. The guest may then reuse what the dispatches still have to read.
      volatile u32 done = 0, after = 0, reused = 0;
      const u32 start = 100 * (round + 5);
      store(1, start);
      store(2, 0);
      List first, second, third;
      dispatch(first, round == 1 ? cloth_by_address : cloth, 1, 2);
      release(first, &done, 1);
      wait(second, &done, 1);
      dispatch(second, plain, 2, 3);
      release(second, &after, 1);
      dispatch(third, plain, 1, 6);
      release(third, &reused, 1);
      close();
      gpu.SubmitCompute(queue, first);
      gpu.Submit(second);
      const bool early = reaches(done, 1, Long) && reaches(after, 1, Long);
      store(1, start + 50);
      gpu.Submit(third);
      const bool went_on = reaches(reused, 1, Long);
      bool finished = false;
      gpu.SendCommandSync([&] {
        scheduler.Flush();
        finished = scheduler.IsFinished(scheduler.CurrentTick() - 1);
      });
      open();
      Require(name, "early label", early && went_on, "a graphics list stood still for a held label");
      Require(name, "early label order", !async || !finished,
              "graphics work behind an early label did not wait for the compute queue");
      check(2, start + 10, "input reused after an early label");
      check(3, start + 11, "graphics work behind an early label");
      check(6, start + 51, "upload behind an early label");
      finish();
    }
    {
      // The same guest queue goes on with work that stays on the graphics queue, as its waves are to run in
      // order. So does the rest of the list, and the next one moves again.
      volatile u32 done = 0;
      store(1, 40);
      List list;
      dispatch(list, cloth, 1, 7);
      flush(list);
      dispatch(list, plain, 7, 8);
      list.back() |= 1u << 3u; // ORDERED_APPEND_ENABLE
      flush(list);
      dispatch(list, cloth, 8, 9);
      release(list, &done, 1);
      close();
      gpu.SubmitCompute(queue, list);
      if (async) {
        Require(name, "same queue", !reaches(done, 1, Short), "a guest queue overtook itself");
      }
      open();
      Require(name, "same queue label", reaches(done, 1, Long), "a label was lost");
      check(9, 61, "one guest queue on two queues");
      const auto before = stats.async_dispatches.load();
      volatile u32 done_again = 0;
      List again;
      dispatch(again, cloth, 9, 10);
      release(again, &done_again, 1);
      gpu.SubmitCompute(queue, again);
      Require(name, "label behind a mixed list", reaches(done_again, 1, Long), "a label was lost");
      check(10, 71, "list behind a mixed one");
      Require(name, "mixed list", stats.async_dispatches.load() == before + (async ? 1 : 0),
              "the queue did not move again");
    }
    {
      // A thread reads what the compute queue still has to write, without any label.
      volatile u32 returned = 0;
      store(1, 50);
      List list;
      dispatch(list, cloth, 1, 10);
      close();
      gpu.SubmitCompute(queue, list);
      gpu.SendCommandSync([] {});
      while (async && stats.async_dispatches.load() == 0) std::this_thread::yield();
      u32 value = 0;
      std::jthread reader([&] {
        gpu.WaitForIdle();
        value = read(10);
        returned = 1;
      });
      if (async) {
        Require(name, "early readback", !reaches(returned, 1, Short),
                "a readback did not wait for the compute queue");
      }
      open();
      reader.join();
      Require(name, "readback", value == 60, "a readback missed the write: " + std::to_string(value));
    }
    {
      // A larger buffer takes over those of dispatches that still run: one reads by address, both write.
      volatile u32 done = 0, after = 0;
      store(11, 70);
      List list, next;
      dispatch(list, cloth_by_address, 11, 12);
      flush(list);
      dispatch(list, cloth, 12, 13);
      release(list, &done, 1);
      wait(next, &done, 1);
      dispatch(next, plain, 13, 14);
      release(next, &after, 1);
      close();
      gpu.SubmitCompute(queue, list);
      gpu.SendCommandSync([] {});
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      const auto waits = table_waits();
      gpu.SendCommandSync([&] {
        (void)cache.FindBuffer(slot(11), 3 * block);
        scheduler.Flush();
      });
      Require(name, "page table", !async || table_waits() == waits + 1,
              "a buffer was replaced beside dispatches that use it");
      gpu.Submit(next);
      open();
      Require(name, "replaced buffer label", reaches(done, 1, Long) && reaches(after, 1, Long),
              "a label was lost");
      check(12, 80, "replaced buffer");
      check(13, 90, "replaced buffer, second dispatch");
      check(14, 91, "graphics work on the replaced buffer");
      finish();
    }
    for (const int early : {0, 1}) {
      // A store of the command processor after a flush is a label as well. No queue waits for it, so it
      // waits for the dispatches also with the early ones: only the guest's threads could see it, and might
      // reuse what is still in use. The graphics queue does not wait. A queue that waits for something else
      // changes nothing.
      g_async_early_labels = early;
      volatile u32 done = 0, beside = 0, unrelated = 0, other = 0;
      store(1, 90);
      store(4, 50);
      List list, second, waiting;
      wait(waiting, &unrelated, 1);
      release(waiting, &other, 1);
      dispatch(list, cloth, 1, 15);
      flush(list);
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(&done), high(&done), 5});
      dispatch(second, plain, 4, 5);
      release(second, &beside, 1);
      close();
      const auto signals = stats.async_signals.load();
      const auto &queue_waits = stats.async_waits[static_cast<size_t>(PerfDiag::AsyncWait::Queue)];
      const auto waits = queue_waits.load();
      gpu.SubmitCompute(queue, list);
      gpu.SubmitCompute(queue + 1, waiting);
      gpu.Submit(second);
      Require(name, "other queue", reaches(beside, 1, Long), "a stopped list held up another queue");
      if (async) {
        // Each of these ends, and the stopped list is tried again.
        for (u32 i = 0; i < 20; ++i) gpu.Submit(second);
        Require(name, "store after a flush", !reaches(done, 5, Short), "a store overtook the dispatches");
        bool finished = false;
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(Long);
        while (!finished && std::chrono::steady_clock::now() < end) {
          gpu.SendCommandSync([&] { finished = scheduler.IsFinished(scheduler.CurrentTick() - 1); });
        }
        Require(name, "graphics beside a stopped list", finished && queue_waits.load() == waits,
                "the graphics queue waited for dispatches that no queue waits for");
      }
      unrelated = 1;
      open();
      Require(name, "store", reaches(done, 5, Long), "a stopped list did not go on");
      Require(name, "unrelated label", reaches(other, 1, Long), "a label was lost");
      finish();
      Require(name, "stopped list", stats.async_signals.load() == signals,
              "going on with a stopped list was counted as a held signal");
      check(15, 100, "dispatch before a store");
      g_async_early_labels = 1;
    }
    for (u32 round = 0; round < 4; ++round) {
      // With them, a queue that waits for the store gets it at once. The graphics queue waits instead, also
      // with a fill of what the dispatch writes. What comes after it, for which no queue waits, is held.
      const bool dma = round % 2 != 0;
      const u32 start = 100 * (round + 9);
      auto *const label = reinterpret_cast<volatile u32 *>(slot(30));
      volatile u32 after = 0, last = 0;
      store(1, start);
      *label = 0;
      const auto fill = [](List &list, uint64_t to, u32 value) {
        list.insert(list.end(), {KYTY_PM4(7, Pm4::IT_DMA_DATA, 0), 2u << 29u, value, 0,
                                 static_cast<u32>(to), static_cast<u32>(to >> 32u), 4});
      };
      List list, next;
      dispatch(list, cloth, 1, 15);
      flush(list);
      if (dma) {
        fill(list, slot(30), 5);
        fill(list, slot(15), start + 30);
      } else {
        list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(label), high(label), 5});
      }
      release(list, &after, 1);
      wait(next, label, 5);
      dispatch(next, plain, 15, 3);
      release(next, &last, 1);
      close();
      gpu.SubmitCompute(queue, list);
      gpu.Submit(next);
      const bool early = reaches(*label, 5, Long);
      store(1, start + 50); // The guest may reuse it now.
      const bool went_on = reaches(last, 1, Long);
      const bool held = !async || !reaches(after, 1, Short);
      bool finished = false;
      gpu.SendCommandSync([&] {
        scheduler.Flush();
        finished = scheduler.IsFinished(scheduler.CurrentTick() - 1);
      });
      open();
      Require(name, dma ? "early fill" : "early store", early && went_on,
              "a list stood still between a flush and a store");
      Require(name, "label behind an early store", held && reaches(after, 1, Long),
              "a label came before the dispatches were done, or was lost");
      Require(name, "early store order", !async || !finished,
              "graphics work behind an early store did not wait for the compute queue");
      check(15, dma ? start + 30 : start + 10, "dispatch before an early store");
      // The fill comes behind the label: held as well, or without the compute queue made before next runs.
      check(3, dma && !async ? start + 31 : start + 11, "graphics work behind an early store");
      finish();
    }
    {
      // A list that records nothing makes no submission of its own.
      volatile u32 done = 0;
      List list{KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(&done), high(&done), 1};
      uint64_t before = 0, after = 0;
      finish();
      gpu.SendCommandSync([&] { before = scheduler.CurrentTick(); });
      gpu.Submit(list);
      Require(name, "store alone", reaches(done, 1, Long), "a store was lost");
      gpu.WaitForIdle();
      gpu.SendCommandSync([&] { after = scheduler.CurrentTick(); });
      Require(name, "empty submission", !g_skip_empty_submits || after == before,
              "a list without work was submitted");
    }
    {
      // Pages that shaders missed are reported in every frame, also while the compute queue is busy.
      const auto missed = slot(40);
      volatile u32 done = 0;
      store(1, 30);
      List list;
      dispatch(list, cloth, 1, 2);
      release(list, &done, 1);
      gpu.SendCommandSync([&] {
        scheduler.EndRendering();
        scheduler.Current().Handle().fillBuffer(cache.GetFaultBuffer()->Handle(),
                                                BufferCache::PageIndex(missed) / 32 * 4, 4,
                                                1u << (BufferCache::PageIndex(missed) % 32));
        scheduler.Flush();
      });
      const auto recorded = stats.async_dispatches.load();
      close();
      gpu.SubmitCompute(queue, list);
      while (async && stats.async_dispatches.load() == recorded) std::this_thread::yield();
      bool before = true;
      gpu.SendCommandSync([&] {
        before = cache.IsRegionRegistered(missed, 4);
        context.PrepareBda();
        context.RunGarbageCollector();
        scheduler.Flush();
      });
      open();
      Require(name, "missed page label", reaches(done, 1, Long), "a label was lost");
      finish();
      bool after = false;
      gpu.SendCommandSync([&] { after = cache.IsRegionRegistered(missed, 4); });
      Require(name, "missed page", !before && after,
              "a page that a shader missed was not reported beside the compute queue");
    }
    {
      // Two guest queues with such dispatches: the labels of each keep their order.
      volatile u32 label = 0, other = 0;
      store(1, 60);
      store(4, 80);
      List first, second, third;
      dispatch(first, cloth, 1, 2);
      release(first, &label, 1);
      dispatch(second, cloth, 4, 5);
      release(second, &other, 1);
      release(third, &label, 2);
      close();
      gpu.SubmitCompute(queue, first);
      gpu.SendCommandSync([] {});
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      gpu.SubmitCompute(queue + 1, second);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      gpu.SubmitCompute(queue, third);
      if (async) {
        Require(name, "label order", !reaches(label, 2, Short) && label == 0,
                "a label overtook the dispatches before it");
      }
      open();
      Require(name, "second queue label", reaches(other, 1, Long), "a label was lost");
      finish();
      Require(name, "last label", label == 2, "an older label was stored last");
      check(2, 70, "first queue");
      check(5, 90, "second queue");
    }
    {
      // A compute list gets ready while a graphics list has its dispatches noted. It takes its turn right behind
      // that run, before the packet that ended it.
      volatile u32 label = 0, begun = 0, last = 0;
      finish();
      List waiting, list;
      wait(waiting, &label, 1);
      release(waiting, &begun, 1);
      gpu.SubmitCompute(queue, waiting);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(&label), high(&label), 1});
      for (u32 i = 0; i < 100; ++i) dispatch(list, plain, 0, 1 + i % 20);
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(&last), high(&last), 1});
      const auto yields = stats.run_yields.load();
      gpu.Submit(list);
      Require(name, "list behind a run", reaches(begun, 1, Long) && reaches(last, 1, Long), "a list was lost");
      finish();
      // One that will stay on the graphics queue has time.
      const bool moves = scheduler.GetComputeRuns().Expects(queue - 0x20u + 1u);
      Require(name, "turn behind a run", g_dispatch_runs == 0 || stats.run_yields.load() == yields + (moves ? 1 : 0),
              "a ready compute list did not begin right behind a noted run, or one without a hurry did");
    }
    {
      // A compute list gets ready while a graphics list has labels noted within its runs. One that makes what the
      // processor reads ends the run at the first label. Any other lets the runs go on for its 2 ms, and ends one
      // then: not at every label.
      constexpr u32 Labels = 400;
      constexpr u32 Reader = 1;
      const u32 id = queue - 0x20u + 1u;
      const auto old_before = std::exchange(ComputeRuns::s_lists_before, 1000u); // So this queue does not move.
      gpu.SendCommandSync([&] { for (u32 i = 0; i < 16; ++i) scheduler.GetComputeRuns().EndList(id); });
      for (const bool reads : {false, true}) {
        volatile u32 label = 0, begun = 0, last = 0;
        finish();
        List waiting, list;
        wait(waiting, &label, 1);
        release(waiting, &begun, 1);
        gpu.SubmitCompute(queue, waiting);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        gpu.SendCommandSync([&] { if (reads) scheduler.GetComputeRuns().NoteForProcessor(id); });
        const auto writes = [&](volatile u32 *to, u32 value) {
          list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0x100u, low(to), high(to), value});
        };
        writes(&label, 1);
        for (u32 i = 1; i <= Labels; ++i) {
          for (u32 k = 0; k < 20; ++k) dispatch(list, plain, 0, 1 + k);
          writes(&last, i);
        }
        dispatch(list, plain, 0, 1);
        const auto awaited = stats.run_stores_awaited.load(), first = stats.processor_yields.load();
        const auto old_labels = std::exchange(g_async_order_labels, 1); // Else no store of a packet is noted.
        gpu.Submit(list);
        Require(name, "labels beside a ready list", reaches(begun, 1, Long) && reaches(last, Labels, Long),
                "a list was lost");
        finish();
        g_async_order_labels = old_labels;
        const auto ended = stats.run_stores_awaited.load() - awaited;
        // Two if the first came before the list may be left again.
        Require(name, "run beside a ready list",
                g_dispatch_runs == 0 || !DrawRuns::s_notes_stores || (ended >= 1 && ended <= 2),
                "a ready list ended " + std::to_string(ended) + " runs");
        Require(name, "turn for the processor",
                stats.processor_yields.load() - first == (reads ? 1u : 0u),
                "a list that makes what the processor reads had no turn at once, or another one had");
      }
      ComputeRuns::s_lists_before = old_before;
      ComputeRuns runs;
      runs.NoteForProcessor(Reader);
      const bool serves = runs.ServesProcessor(Reader) && !runs.ServesProcessor(Reader + 1);
      for (u32 i = 0; i < 100; ++i) runs.EndList(Reader);
      Require(name, "queue for the processor", serves && !runs.ServesProcessor(Reader),
              "a queue does not count as one for the processor, or does so for ever");
      runs.NoteForProcessor(Reader);
      const int old_lists = g_processor_lists;
      g_processor_lists = 0;
      const bool off = !runs.ServesProcessor(Reader);
      g_processor_lists = old_lists;
      Require(name, "no queue for the processor", off, "a list for the processor goes first though that is off");
    }
    for (const int first : {1, 2, 3}) {
      // The processor waits for a buffer that the compute queue still has to write. From then on lists of the guest
      // queue that write it go first, if those of buffers do, and with 3 their work is submitted at the label.
      const int old_lists = g_processor_lists;
      g_processor_lists = first;
      volatile u32 done = 0;
      const u32 id = queue - 0x20u + 1u, from = 30, to = 31;
      store(from, 40);
      finish();
      bool serves = false;
      const auto age = [&] { for (u32 i = 0; i < 16; ++i) scheduler.GetComputeRuns().EndList(id); };
      gpu.SendCommandSync([&] {
        age();
        serves = scheduler.GetComputeRuns().ServesProcessor(id);
      });
      Require(name, "queue before a wait", !serves, "a queue counts as one for the processor for ever");
      const auto recorded = stats.async_dispatches.load();
      List list, again;
      dispatch(list, cloth, from, to);
      close();
      gpu.SubmitCompute(queue, list);
      while (async && stats.async_dispatches.load() == recorded) std::this_thread::yield();
      u32 value = 0;
      std::jthread reader([&] { value = read(to); });
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      open();
      reader.join();
      dispatch(again, cloth, from, to);
      release(again, &done, 1);
      release(again, &done, 2); // Nothing new is recorded for this one.
      const auto submits = stats.processor_submits.load();
      gpu.SubmitCompute(queue, again);
      Require(name, "list after a wait", reaches(done, 2, Long), "a label was lost");
      Require(name, "submission at a label", !async || stats.processor_submits.load() - submits == (first == 3 ? 1u : 0u),
              "what the processor waits for was not submitted once at its label, or was though that is off");
      gpu.SendCommandSync([&] { serves = scheduler.GetComputeRuns().ServesProcessor(id); });
      g_processor_lists = old_lists;
      // Without the compute queue nothing holds up the first list, so there may be no wait.
      Require(name, "queue after a wait", !async || serves == (first >= 2),
              "a buffer that the processor waited for does not bring its queue forward, or does so though that is off");
      Require(name, "read of a wait", !async || value == 50, "a readback missed the write: " + std::to_string(value));
      finish();
    }
    bool cut = false;
    for (u32 round = 0; round < 20 && !cut; ++round) {
      // The submission that CountWork makes right after a run of noted dispatches does not take over
      // what they write: a reader still waits for the compute queue.
      volatile u32 returned = 0;
      store(1, 110 + round);
      finish();
      const auto recorded = stats.async_dispatches.load();
      const auto noted = stats.dispatches_noted.load();
      const auto submits = stats.idle_submits.load();
      List list;
      // Opening the compute buffer submits behind the first. The card has done that once the pipeline of the
      // second, a new shader, is built, so CountWork submits behind the 16 from there on. Only the last one
      // writes what is read. A busy card may not be that far, then another round tries it.
      constexpr u32 Dispatches = 17;
      dispatch(list, cloth, 1, 2);
      dispatch(list, place(adds(11 + round)), 1, 3);
      for (u32 i = 2; i < Dispatches; ++i) dispatch(list, cloth, 1, i + 1 == Dispatches ? 6 : 2);
      dispatch(list, cloth, 1, 2, 0); // Without groups it is not noted, and ends the run.
      close();
      gpu.SubmitCompute(queue, list);
      while (async && stats.async_dispatches.load() < recorded + Dispatches) std::this_thread::yield();
      u32 value = 0;
      std::jthread reader([&] {
        gpu.WaitForIdle();
        value = read(6);
        returned = 1;
      });
      if (async) {
        Require(name, "readback after a run", !reaches(returned, 1, Short),
                "a readback did not wait for noted dispatches of the compute queue");
      }
      open();
      reader.join();
      cut = stats.dispatches_noted.load() != noted && stats.idle_submits.load() != submits;
      Require(name, "readback of a run", value == 120 + round, "a readback missed the write: " + std::to_string(value));
    }
    Require(name, "noted run", !async || cut, "nothing was submitted right behind a run in 20 rounds");
    {
      // Both queues in turn, handed over at once, with the CPU's bytes changing in between.
      constexpr u32 Rounds = 200;
      std::vector<u32> to_compute(Rounds + 1), to_graphics(Rounds + 1);
      std::vector<List> compute(Rounds), graphics(Rounds);
      store(16, 0);
      for (u32 i = 0; i < Rounds; ++i) {
        if (i != 0) wait(compute[i], &to_compute[i], 1);
        dispatch(compute[i], i % 3u == 0 ? cloth_by_address : cloth, 16, 17);
        release(compute[i], &to_graphics[i], 1);
        wait(graphics[i], &to_graphics[i], 1);
        dispatch(graphics[i], plain, 17, 16);
        release(graphics[i], &to_compute[i + 1], 1);
      }
      for (u32 i = 0; i < Rounds; ++i) {
        gpu.SubmitCompute(queue, compute[i]);
        gpu.Submit(graphics[i]);
      }
      Require(name, "chain", reaches(to_compute[Rounds], 1, Long), "two guest queues lost a label");
      check(16, Rounds * 11u, "chain across both queues");
      for (u32 i = 0; i < 64; ++i) {
        volatile u32 done = 0;
        store(18, i);
        store(20, 1000 + i);
        List list;
        dispatch(list, cloth, 18, 19);
        dispatch(list, cloth_by_address, 20, 21);
        release(list, &done, 1);
        gpu.SubmitCompute(queue, list);
        Require(name, "uploads label", reaches(done, 1, Long), "a label was lost");
        store(18, 5000); // The guest may reuse them now.
        store(20, 5000);
        check(19, i + 10, "uploaded input");
        check(21, 1010 + i, "uploaded input by address");
      }
      finish();
    }

    {
      // The same mixed work on one queue and on two: a chain of long one-group dispatches of the async
      // list, and passes that fill the card, each behind the one before it.
      // The chain goes first: it would wait for passes that were recorded before it.
      volatile u32 begun = 0;
      List chain{KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(&begun), high(&begun), 1};
      List passes;
      wait(passes, &begun, 1);
      for (u32 i = 0; i < 8; ++i) {
        dispatch(chain, long_cloth, 0, 22);
        flush(chain);
        dispatch(passes, wide, 0, 23, 4096);
        flush(passes);
      }
      const auto measure = [&](bool with_chain, bool with_passes) {
        std::array<double, 9> runs{};
        for (auto &time : runs) {
          finish();
          begun = with_chain ? 0 : 1;
          const auto start = std::chrono::steady_clock::now();
          if (with_chain) gpu.SubmitCompute(queue, chain);
          if (with_passes) gpu.Submit(passes);
          finish();
          time = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        std::ranges::sort(runs);
        return runs[runs.size() / 2];
      };
      (void)measure(true, true); // Builds the pipelines and raises the clocks.
      std::printf("[gpu]     %-32s chain %.2f ms, passes %.2f ms, both %.2f ms\n", name,
                  measure(true, false), measure(false, true), measure(true, true));
    }
    {
      // KYTY_ASYNC_ORDER_LABELS=1: a list that waits for its own held labels goes on behind barriers. The
      // labels still come only once the dispatches are done.
      g_async_order_labels = 1;
      volatile u32 first = 0, second = 0, done = 0;
      store(1, 200);
      List list;
      dispatch(list, cloth, 1, 2);
      release(list, &first, 1);
      wait(list, &first, 1);
      dispatch(list, cloth_by_address, 2, 3);
      release(list, &second, 1);
      wait(list, &second, 1);
      dispatch(list, cloth, 3, 4);
      release(list, &done, 1);
      const auto recorded = stats.async_dispatches.load();
      const auto passed = stats.async_barrier_waits.load();
      close();
      gpu.SubmitCompute(queue, list);
      if (async) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(Long);
        while (stats.async_dispatches.load() < recorded + 3 && std::chrono::steady_clock::now() < end) {
          std::this_thread::yield();
        }
        Require(name, "own labels",
                stats.async_dispatches.load() == recorded + 3 && stats.async_barrier_waits.load() == passed + 2,
                "a list stopped at its own label");
        Require(name, "own labels held", !reaches(first, 1, Short) && second == 0 && done == 0,
                "a label came before the dispatches were done");
      }
      open();
      Require(name, "own labels done", reaches(done, 1, Long) && first == 1 && second == 1, "a label was lost");
      finish();
      check(4, 230, "order between groups of dispatches");
    }
    {
      // The word is used again, with a store of the command processor between: that one is held as well, and
      // the list goes on. The wait behind both asks for the last of them.
      volatile u32 word = 0, done = 0;
      store(1, 300);
      List list;
      dispatch(list, cloth, 1, 2);
      release(list, &word, 1);
      wait(list, &word, 1);
      dispatch(list, cloth, 2, 3);
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(&word), high(&word), 0});
      dispatch(list, cloth, 3, 4);
      release(list, &word, 1);
      wait(list, &word, 1);
      dispatch(list, cloth, 4, 5);
      release(list, &done, 1);
      const auto recorded = stats.async_dispatches.load();
      close();
      gpu.SubmitCompute(queue, list);
      if (async) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(Long);
        while (stats.async_dispatches.load() < recorded + 4 && std::chrono::steady_clock::now() < end) {
          std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(Short));
        Require(name, "reused word", stats.async_dispatches.load() == recorded + 4 && word == 0 && done == 0,
                "a store or label came early, or the list stopped at one");
      }
      open();
      Require(name, "reused word done", reaches(done, 1, Long) && word == 1, "a label was lost or stored late");
      finish();
      check(5, 340, "order with a reused word");
    }
    {
      // 2: with nothing else to run, the guest gets the label while the dispatches have not run. What reads
      // their results waits for them, and what the guest rewrites then does not reach them.
      g_async_order_labels = 2;
      volatile u32 done = 0, after = 0, reused = 0;
      store(1, 400);
      store(2, 0);
      List first, second, third;
      dispatch(first, cloth, 1, 2);
      release(first, &done, 1);
      dispatch(second, plain, 2, 3);
      release(second, &after, 1);
      dispatch(third, plain, 1, 6);
      release(third, &reused, 1);
      const auto releases = stats.async_idle_releases.load();
      close();
      gpu.SubmitCompute(queue, first);
      const bool early = reaches(done, 1, Long);
      store(1, 450); // The guest may reuse it now.
      gpu.Submit(second);
      gpu.Submit(third);
      const bool went_on = reaches(after, 1, Long) && reaches(reused, 1, Long);
      bool finished = false;
      gpu.SendCommandSync([&] {
        scheduler.Flush();
        finished = scheduler.IsFinished(scheduler.CurrentTick() - 1);
      });
      volatile u32 returned = 0;
      u32 value = 0;
      std::jthread reader([&] {
        value = read(2);
        returned = 1;
      });
      const bool waited = !async || !reaches(returned, 1, Short);
      open();
      reader.join();
      Require(name, "idle label", early && went_on, "a label waited for the card while nothing could run");
      Require(name, "idle label count", !async || stats.async_idle_releases.load() == releases + 1,
              "the label was not released for idling");
      Require(name, "idle label order", !async || !finished,
              "graphics work behind an idle label did not wait for the compute queue");
      Require(name, "idle label readback", waited && value == 410,
              "a readback behind an idle label did not get the finished data: " + std::to_string(value));
      check(3, 411, "graphics work behind an idle label");
      check(6, 451, "upload behind an idle label");
      finish();
      g_async_order_labels = 0;
    }
    {
      // 1: a store after a flush is held like a label, and what comes behind it on that queue is recorded.
      g_async_order_labels = 1;
      volatile u32 done = 0, last = 0;
      store(1, 470);
      List first, second;
      dispatch(first, cloth, 1, 2);
      flush(first);
      first.insert(first.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(&done), high(&done), 5});
      dispatch(second, cloth, 2, 3);
      release(second, &last, 1);
      const auto recorded = stats.async_dispatches.load();
      close();
      gpu.SubmitCompute(queue, first);
      gpu.SubmitCompute(queue, second);
      if (async) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(Long);
        while (stats.async_dispatches.load() < recorded + 2 && std::chrono::steady_clock::now() < end) {
          std::this_thread::yield();
        }
        Require(name, "held store", stats.async_dispatches.load() == recorded + 2 && !reaches(done, 5, Short) &&
                                        last == 0,
                "a store after a flush stopped its list, or came before the dispatches were done");
      }
      open();
      Require(name, "held store done", reaches(last, 1, Long) && done == 5, "a store was lost or came late");
      check(3, 490, "list behind a held store");
      finish();
      g_async_order_labels = 0;
    }
    for (const bool dma : {false, true}) {
      // 2: only the guest's threads wait for the store, and nothing else can run. They get it at once, held or
      // with a list stopped before it. Graphics work right behind reads the result, and so does the CPU.
      g_async_order_labels = 2;
      auto *const label = reinterpret_cast<volatile u32 *>(slot(33));
      volatile u32 after = 0, returned = 0;
      const u32 start = dma ? 520 : 500;
      store(1, start);
      *label = 0;
      List list, next;
      dispatch(list, cloth, 1, 2);
      flush(list);
      if (dma) {
        list.insert(list.end(), {KYTY_PM4(7, Pm4::IT_DMA_DATA, 0), 2u << 29u, 5, 0,
                                 static_cast<u32>(slot(33)), static_cast<u32>(slot(33) >> 32u), 4});
      } else {
        list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0, low(label), high(label), 5});
      }
      dispatch(next, plain, 2, 3);
      release(next, &after, 1);
      close();
      gpu.SubmitCompute(queue, list);
      const bool early = reaches(*label, 5, Long);
      store(1, start + 50); // The guest may reuse it now.
      gpu.Submit(next);
      const bool went_on = reaches(after, 1, Long);
      bool finished = false;
      gpu.SendCommandSync([&] {
        scheduler.Flush();
        finished = scheduler.IsFinished(scheduler.CurrentTick() - 1);
      });
      u32 value = 0;
      std::jthread reader([&] {
        value = read(2);
        returned = 1;
      });
      const bool waited = !async || !reaches(returned, 1, Short);
      open();
      reader.join();
      Require(name, dma ? "idle fill" : "idle store", early && went_on,
              "a store waited for the card while nothing could run");
      Require(name, "idle store order", !async || !finished,
              "graphics work behind an idle store did not wait for the compute queue");
      Require(name, "idle store readback", waited && value == start + 10,
              "a readback behind an idle store did not get the finished data: " + std::to_string(value));
      check(3, start + 11, "graphics work behind an idle store");
      finish();
      g_async_order_labels = 0;
    }
    {
      // Memory goes away, and the renderer with it, while dispatches still use it.
      store(1, 7);
      List list;
      dispatch(list, cloth, 1, 2);
      close();
      gpu.SubmitCompute(queue, list);
      gpu.SendCommandSync([] {});
      std::jthread later([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        open();
      });
      gpu.WaitForIdle();
      gpu.SendCommandSync([&] {
        CommandProcessor processor(context, 0);
        processor.BufferInit();
        context.UnmapMemory(base, size);
        scheduler.Finish();
      });
    }
    Require(name, "use", async ? stats.async_dispatches.load() > 100 : stats.async_dispatches.load() == 0,
            "dispatches ran on the wrong queue");
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
    {
      auto &timer = scheduler.GetGpuTimer();
      (void)timer.CardBusyMs(); // Reads what is done.
      const auto text = timer.Profile().Text(1.0, 1000);
      const auto lists = [&](uint64_t shader, const char *on) {
        std::istringstream lines(text);
        const auto hash = std::format("0x{:016x}:", shader);
        for (std::string line; std::getline(lines, line);) {
          if (line.find(hash) != std::string::npos && line.find(on) != std::string::npos) return true;
        }
        return false;
      };
      const auto hash_of = [](const std::vector<u32> &code) {
        return XXH3_64bits(code.data(), code.size() * sizeof(u32));
      };
      const auto plain_hash = hash_of(adds(1)), cloth_hash = hash_of(adds(10));
      Require(name, "profile", timer.Profile().Empty() == !timed, "shaders were timed without the mode, or not with it");
      if (timed) {
        Require(name, "profile of the graphics queue", lists(plain_hash, "graphics queue"), text);
        Require(name, "profile of dispatches moved aside", lists(cloth_hash, async ? "compute queue" : "graphics queue"),
                text);
        Require(name, "profile of one queue", async || text.find("compute queue") == std::string::npos, text);
      }
      timer.Print(stdout, 1.0, 1);
      GpuTimer::Setting() = old_timing;
    }
    ComputeRuns::s_lists_before = old_lists;
    ComputeRuns::s_least_dispatches = old_least;
    g_async_early_labels = old_early_labels;
    g_async_order_labels = old_order_labels;
    m_runtime_context.async_compute = false;
    m_device.destroySemaphore(gate, nullptr);
    Require(name, "release",
            LibKernel::Memory::KernelMunmap(base, size) == 0 &&
                LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
            "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
