  static inline std::atomic<bool> s_hold_upload_jobs{false};
  static inline std::atomic<uint32_t> s_upload_jobs_taken{0};

  // Keeps the threads that copy for uploads in the middle of a job.
  static void HoldUploadJob() {
    s_upload_jobs_taken.fetch_add(1);
    while (s_hold_upload_jobs.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  // Uploads whose bytes other threads copy (KYTY_UPLOAD_JOBS): they arrive as with the switch off, and
  // neither a submission, a signal to the guest, a wrap of the staging ring nor the end passes one that
  // is pending.
  void CheckUploadJobs() {
    constexpr const char *name = "UploadJobs";
    constexpr uint64_t range = 256 * 1024, count = 8, size = count * range;
    const auto saved_front_copies = std::exchange(g_front_copies, 0);
    const auto saved_jobs = std::exchange(g_upload_jobs, 1);
    EnsureRuntimeContext();
    int64_t direct = -1;
    void *mapped = nullptr;
    Require(name, "allocation",
            LibKernel::Memory::KernelAllocateDirectMemory(
                0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
                LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x3, 0, direct, 0x10000) == 0,
            "guest allocation failed");
    const auto base = reinterpret_cast<uint64_t>(mapped);
    auto *words = static_cast<u32 *>(mapped);
    const auto fill = [&](u32 seed) {
      for (uint64_t i = 0; i < size / sizeof(u32); ++i) words[i] = static_cast<u32>(i) * 2654435761u + seed;
    };
    const auto taken = [&] {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (s_upload_jobs_taken.load() == 0) {
        Require(name, "a job", std::chrono::steady_clock::now() < deadline, "no thread took a job");
        std::this_thread::yield();
      }
    };
    const auto hold = [&] {
      s_upload_jobs_taken = 0;
      s_hold_upload_jobs = true;
    };
    const auto release_later = [] {
      return std::jthread([] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        s_hold_upload_jobs = false;
      });
    };
    UploadJobs::s_job_hook = &HoldUploadJob;

    // Runs `body` in a renderer of its own with the range mapped. `staging` bytes if not 0.
    const auto with_context = [&](uint64_t staging, auto &&body) {
      RenderContext context(m_runtime_context);
      auto &scheduler = context.GetCommandScheduler();
      auto &cache = context.GetBufferCache();
      if (staging != 0) BufferCacheTestAccess::SetUnusedStagingBufferSize(cache, staging);
      HW::Context registers{};
      HW::UserConfig user_config{};
      HW::Shader shaders{};
      scheduler.Begin(registers, user_config, shaders);
      context.InitializeGpu(nullptr);
      context.MapMemory(base, size);
      auto readback = CreateHostBuffer(name, size, vk::BufferUsageFlagBits::eTransferDst, {});
      // Uploads the range and copies what the buffer then holds to the same place of `readback`.
      const auto upload = [&](uint64_t index) {
        const auto [buffer, offset] = cache.ObtainBuffer(base + index * range, range, false);
        const vk::BufferCopy copy{offset, index * range, range};
        scheduler.Current().Handle().copyBuffer(buffer->Handle(), readback.buffer, 1, &copy);
      };
      const auto read = [&] {
        vk::BufferMemoryBarrier barrier{};
        barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
        barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = readback.buffer;
        barrier.size = readback.size;
        scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1, &barrier, 0, nullptr);
        scheduler.Finish();
        return ReadBuffer(name, readback, size / sizeof(u32));
      };
      body(scheduler, cache, upload, read);
      context.UnmapMemory(base, size);
      scheduler.Finish();
      DestroyBuffer(&readback);
    };
    const auto equals_guest = [&](const std::vector<u32> &got) {
      return std::memcmp(got.data(), mapped, size) == 0;
    };

    // Held or not, switch off or on: the same bytes arrive. With a small ring, its wraps wait for jobs.
    for (const auto &[mode, staging] : {std::pair{0, uint64_t{0}}, {1, uint64_t{0}}, {1, 4 * range}}) {
      g_upload_jobs = mode;
      fill(static_cast<u32>(mode) + static_cast<u32>(staging));
      with_context(staging, [&](auto &, auto &, auto &&upload, auto &&read) {
        if (mode != 0) hold();
        std::jthread releaser;
        if (mode != 0) releaser = release_later();
        upload(0);
        if (mode != 0) taken();
        for (uint64_t i = 1; i < count; ++i) upload(i);
        Require(name, staging != 0 ? "ring reuse" : "bytes", equals_guest(read()),
                "mode " + std::to_string(mode) + " did not upload the guest's bytes");
      });
    }

    // A submission waits, and the check sees the guest store that the late copy took.
    g_upload_jobs = 2;
    fill(7);
    with_context(0, [&](auto &scheduler, auto &cache, auto &&upload, auto &&read) {
      auto &stats = PerfDiag::GetStats();
      const auto wrong = stats.upload_wrong.load();
      hold();
      upload(0);
      taken();
      cache.InvalidateMemory(base, sizeof(u32)); // As the fault of the store does.
      words[0] = 0x600d1abeu;
      const auto releaser = release_later();
      scheduler.Finish();
      Require(name, "submission", !s_hold_upload_jobs.load(), "a submission passed a pending copy");
      Require(name, "check mode", stats.upload_wrong.load() == wrong + 1,
              "a store during a pending copy was not counted");
      upload(0); // The page is dirty again.
      const auto got = read();
      Require(name, "store during a copy", std::memcmp(got.data(), mapped, range) == 0,
              "a store made while a copy was pending did not reach the buffer");
    });

    // A signal to the guest waits: what it stores then is not seen.
    g_upload_jobs = 1;
    fill(11);
    with_context(0, [&](auto &scheduler, auto &cache, auto &&upload, auto &&read) {
      hold();
      upload(0);
      taken();
      const auto releaser = release_later();
      scheduler.NoteGuestSignal();
      Require(name, "signal", !s_hold_upload_jobs.load(), "a guest signal passed a pending copy");
      const auto before = words[0];
      cache.InvalidateMemory(base, sizeof(u32));
      words[0] = ~before;
      Require(name, "bytes before the signal", read()[0] == before,
              "a copy saw what the guest stored after a signal");
    });

    // KYTY_LATE_STORE_CLOSES: whoever makes the copy closes the pages first. A store before that faults for nobody,
    // but is in the copy, and after a signal every page is closed.
    const auto saved_closes = std::exchange(g_late_store_closes, 2);
    fill(23);
    with_context(0, [&](auto &scheduler, auto &cache, auto &&upload, auto &&read) {
      auto &pages = scheduler.Context().GetPageManager();
      const auto wrong = pages.TakeLateCloseCounts().wrong;
      hold();
      upload(0);
      taken();
      Require(name, "pages left open", pages.AwaitsStoreCloses() && (pages.Stamp(base) & 1u) == 0 &&
                                           !cache.IsRegionCpuModified(base, range),
              "the upload closed its pages itself, or they are still dirty");
      words[0] = 0x600d1abeu;
      {
        const auto releaser = release_later();
        scheduler.NoteGuestSignal();
      }
      Require(name, "closed at a signal", !pages.AwaitsStoreCloses() && (pages.Stamp(base) & 1u) != 0,
              "a guest signal came before pages were closed to stores");
      // Too small to be worth a thread for the copy alone.
      hold();
      (void)cache.ObtainBuffer(base + range, UploadJobs::MinBytes / 2, false);
      taken();
      {
        const auto releaser = release_later();
        scheduler.NoteGuestSignal();
      }
      Require(name, "small upload", !pages.AwaitsStoreCloses(), "the pages of a small upload stayed open");
      for (uint64_t i = 1; i < count; ++i) upload(i);
      Require(name, "store before the close", equals_guest(read()),
              "a store made before the page was closed did not reach the buffer");
      Require(name, "check of the closes", pages.TakeLateCloseCounts().wrong == wrong,
              "a page was copied while stores to it did not trap");
    });
    g_late_store_closes = saved_closes;

    // gpuBackend.uploadQueue: large uploads take the transfer queue. Nothing reads the ring before a transfer
    // that starts late has filled it, whether the copies from it go ahead of the section or stay in place.
    if (m_runtime_context.transfer_queue != nullptr) {
      auto &stats = PerfDiag::GetStats();
      const auto wrong = stats.upload_queue_wrong.load();
      g_upload_queue = 2;
      UploadQueue::s_delay_us = 5000;
      for (const int first : {0, 1}) {
        g_front_copies = first;
        const auto checked = stats.upload_queue_checked.load();
        with_context(0, [&](auto &, auto &cache, auto &&upload, auto &&read) {
          for (u32 round = 0; round < 3; ++round) {
            cache.InvalidateMemory(base, size);
            fill(17 + round);
            for (uint64_t i = 0; i < count; ++i) upload(i);
            Require(name, "transfer queue", equals_guest(read()),
                    "round " + std::to_string(round) + " with front copies " + std::to_string(first) +
                        " did not upload the guest's bytes");
          }
        });
        Require(name, "transfer queue check",
                stats.upload_queue_checked.load() >= checked + 3 &&
                    stats.upload_queue_wrong.load() == wrong,
                "uploads did not take the transfer queue, or the check found other bytes");
      }
      // KYTY_UPLOAD_TURNS: the same bytes whichever way each upload of a submission goes.
      const auto saved_turns = std::exchange(g_upload_turns, true);
      with_context(0, [&](auto &, auto &cache, auto &&upload, auto &&read) {
        const auto packages = [&] { return stats.upload_queue_packages.load(); };
        for (const int64_t seconds : {0, 20, 40}) {
          cache.NextFrame(seconds);
          cache.InvalidateMemory(base, size);
          fill(23 + static_cast<u32>(seconds));
          const auto before = packages();
          for (uint64_t i = 0; i < count; ++i) upload(i);
          Require(name, "upload turns", equals_guest(read()) && (packages() != before) == (seconds != 20),
                  "at " + std::to_string(seconds) + " s the uploads went the wrong way or lost bytes");
        }
        cache.InvalidateMemory(base, size);
        fill(31);
        for (uint64_t i = 0; i < count; ++i) {
          cache.NextFrame(i % 2 == 0 ? 0 : 20);
          upload(i);
        }
        Require(name, "mixed upload turns", equals_guest(read()), "uploads of both ways in one submission lost bytes");
      });
      g_upload_turns = saved_turns;
      Require(name, "check of the upload turns", stats.upload_queue_wrong.load() == wrong, "the check found other bytes");
      UploadQueue::s_delay_us = 0;
      g_upload_queue = 0;
      g_front_copies = 0;
    }

    // The end makes what is pending.
    fill(13);
    std::vector<uint8_t> copied(range);
    {
      std::jthread releaser;
      UploadJobs jobs(1);
      hold();
      jobs.Copy(base, copied.data(), range);
      jobs.Publish();
      taken();
      releaser = release_later();
    }
    Require(name, "shutdown", std::memcmp(copied.data(), mapped, range) == 0,
            "pending copies were dropped at the end");

    UploadJobs::s_job_hook = nullptr;
    Require(name, "release",
            LibKernel::Memory::KernelMunmap(base, size) == 0 &&
                LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
            "guest allocation release failed");
    g_upload_jobs = saved_jobs;
    g_front_copies = saved_front_copies;
    std::printf("[gpu]     %-32s ok\n", name);
  }
