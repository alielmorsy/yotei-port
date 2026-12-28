  // Worker threads record command buffers of their own, which the command thread places between its
  // commands. Six of them pass one word on, three dispatches adding 17 to it and three copies bringing it
  // back, so the result shows the order. A seventh writes apart and needs no edge. Run on the renderer's
  // scheduler, which has the recorder's thread, and on one without.
  void CheckChunkBuffers(bool recorded) {
    const char *name = recorded ? "ChunkBuffers" : "ChunkBuffersNoRecorder";
    EnsureRuntimeContext();
    Require(name, "recorder", CommandRecorder::Enabled(), "the harness runs without it");
    std::optional<RenderContext> context;
    std::optional<CommandScheduler> own;
    if (recorded) {
      context.emplace(m_runtime_context);
    } else {
      own.emplace(Renderer(), m_runtime_context);
    }
    auto &scheduler = recorded ? context->GetCommandScheduler() : *own;
    HW::Context registers{};
    HW::UserConfig user_config{};
    HW::Shader shaders{};
    scheduler.Begin(registers, user_config, shaders);

    constexpr u32 Workers = 7, Chain = 6;
    constexpr u32 Gated = 3 * ChunkBuffers::BuffersPerPool, Rounds = Gated + 200;
    // Bytes of `words`, and the guest addresses that stand for its start.
    constexpr uint64_t Size = (65536 + 1024) * sizeof(u32), Written = 0x10000 * sizeof(u32),
                  Apart = 0x9000 * sizeof(u32), Base = 0x10000000;
    const auto seed = [](u32 round) { return round * 1000u + 1u; };

    Libs::Graphics::Buffer words(m_runtime_context, scheduler, MemoryUsage::Download, 0,
                                 vk::BufferUsageFlagBits::eStorageBuffer |
                                     vk::BufferUsageFlagBits::eTransferSrc |
                                     vk::BufferUsageFlagBits::eTransferDst,
                                 Size);
    Libs::Graphics::Buffer results(m_runtime_context, scheduler, MemoryUsage::Download, 0,
                                   vk::BufferUsageFlagBits::eTransferDst, Rounds * sizeof(u32));

    const vk::DescriptorSetLayoutBinding binding{0, vk::DescriptorType::eStorageBuffer, 1,
                                                 vk::ShaderStageFlagBits::eCompute};
    vk::DescriptorSetLayoutCreateInfo descriptors{};
    descriptors.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    descriptors.bindingCount = 1;
    descriptors.pBindings = &binding;
    vk::DescriptorSetLayout descriptor_layout = nullptr;
    RequireVk(name, "descriptors",
              m_device.createDescriptorSetLayout(&descriptors, nullptr, &descriptor_layout),
              "vkCreateDescriptorSetLayout");
    const vk::PushConstantRange push{vk::ShaderStageFlagBits::eCompute, 0, sizeof(u32)};
    vk::PipelineLayoutCreateInfo layout_info{};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &descriptor_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    vk::PipelineLayout layout = nullptr;
    RequireVk(name, "layout", m_device.createPipelineLayout(&layout_info, nullptr, &layout),
              "vkCreatePipelineLayout");
    const auto pipeline = Libs::Graphics::CreateComputePipeline(m_device, GPU_TEST_QUEUE_WALK_SPV,
                                                                layout, "chunk dispatch");

    ChunkBuffers chunks(m_runtime_context, scheduler.GetMasterSemaphore(), Workers);
    // Two of each: the workers record a round while the one before is placed and submitted.
    std::array<std::array<ChunkSummary, Workers>, 2> summaries;
    std::array<std::array<ChunkBuffers::Buffer, Workers>, 2> finished{};

    const auto record = [&](u32 worker, u32 round) {
      auto &summary = summaries[round % 2][worker];
      summary.Clear();
      const auto command = chunks.Begin(worker);
      const uint64_t window = uint64_t{round} * Workers + worker;
      if (worker == Chain) {
        summary.Begin(false, window);
        summary.UseBuffer(Base + Apart, 4, true, vk::PipelineStageFlagBits2::eAllTransfer);
        command.fillBuffer(words.Handle(), Apart, 4, round);
      } else if (worker % 2 == 0) {
        summary.Begin(true, window);
        summary.UseBuffer(Base, 0x4000, false, vk::PipelineStageFlagBits2::eComputeShader);
        summary.UseBuffer(Base + Written, 128, true, vk::PipelineStageFlagBits2::eComputeShader);
        const vk::DescriptorBufferInfo buffer{.buffer = words.Handle(), .offset = 0, .range = Size};
        const vk::WriteDescriptorSet write{.dstBinding = 0,
                                           .descriptorCount = 1,
                                           .descriptorType = vk::DescriptorType::eStorageBuffer,
                                           .pBufferInfo = &buffer};
        const u32 steps = 1; // One group, whose first invocation writes word 0 plus 17.
        command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, 1, &write);
        command.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(steps), &steps);
        command.dispatch(1, 1, 1);
      } else {
        summary.Begin(false, window);
        summary.UseBuffer(Base + Written, 4, false, vk::PipelineStageFlagBits2::eAllTransfer);
        summary.UseBuffer(Base, 4, true, vk::PipelineStageFlagBits2::eAllTransfer);
        const vk::BufferCopy region{.srcOffset = Written, .dstOffset = 0, .size = 4};
        command.copyBuffer(words.Handle(), words.Handle(), 1, &region);
      }
      (void)summary.End();
      finished[round % 2][worker] = chunks.End(worker);
    };

    struct Clean : CpuDirty {
      void Take(uint64_t, uint64_t, std::vector<ChunkRange> &) override {}
    } cpu;
    ChunkStitcher stitcher(cpu);
    ChunkSummary mine; // Of the command thread's own commands.
    const auto edge = [&](const ChunkSummary &summary) {
      const auto between = stitcher.Add(summary);
      if (between.memory) {
        const vk::DependencyInfo dependency{.memoryBarrierCount = 1,
                                            .pMemoryBarriers = &*between.memory};
        scheduler.Buffer().Native().pipelineBarrier2(dependency);
      }
      return between.memory.has_value();
    };
    const auto own_command = [&](bool write) {
      mine.Clear();
      mine.Begin(false, 0);
      mine.UseBuffer(Base, 4, write, vk::PipelineStageFlagBits2::eAllTransfer);
      (void)mine.End();
    };

    // The first submission waits for this, and with it all later ones.
    vk::Semaphore gate;
    vk::SemaphoreTypeCreateInfo type{.semaphoreType = vk::SemaphoreType::eTimeline};
    const vk::SemaphoreCreateInfo gate_info{.pNext = &type};
    RequireVk(name, "gate", m_device.createSemaphore(&gate_info, nullptr, &gate), "createSemaphore");

    std::chrono::steady_clock::duration placing{};
    std::barrier sync(Workers + 1);
    const auto run = [&](u32 first, u32 last) {
      std::vector<std::jthread> threads;
      for (u32 worker = 0; worker < Workers; ++worker) {
        threads.emplace_back([&, worker] {
          for (u32 round = first; round < last; ++round) {
            record(worker, round);
            sync.arrive_and_wait();
          }
        });
      }
      for (u32 round = first; round < last; ++round) {
        sync.arrive_and_wait();
        const auto start = std::chrono::steady_clock::now();
        const auto tick = scheduler.CurrentTick();
        own_command(true);
        edge(mine);
        scheduler.Buffer().Native().fillBuffer(words.Handle(), 0, 4, seed(round));
        for (u32 worker = 0; worker < Workers; ++worker) {
          const bool barrier = edge(summaries[round % 2][worker]);
          const auto pending = scheduler.PendingBuffers();
          scheduler.PlaceBuffers({&finished[round % 2][worker], 1});
          if (worker == Chain) {
            Require(name, "no empty buffer", !barrier && scheduler.PendingBuffers() == pending + 1,
                    "a buffer without an edge did not follow the one before it directly");
          }
        }
        own_command(false);
        (void)stitcher.Add(mine); // Current() orders this one after the placed buffers itself.
        const vk::BufferCopy region{.srcOffset = 0, .dstOffset = round * sizeof(u32), .size = 4};
        scheduler.Current().Handle().copyBuffer(words.Handle(), results.Handle(), 1, &region);
        SubmitInfo submit;
        if (round == 0) {
          submit.AddWait(gate, 1);
        }
        scheduler.Flush(submit);
        Require(name, "one submit", scheduler.CurrentTick() == tick + 1, "not exactly one");
        placing += std::chrono::steady_clock::now() - start;
      }
    };

    run(0, Gated);
    for (u32 worker = 0; worker < Workers; ++worker) {
      Require(name, "pools in flight", chunks.Resets(worker) == 0,
              "a pool was reset before its submissions were done");
    }
    const vk::SemaphoreSignalInfo open{.semaphore = gate, .value = 1};
    RequireVk(name, "open gate", m_device.signalSemaphore(&open), "signalSemaphore");
    scheduler.Finish();
    run(Gated, Rounds);
    for (u32 worker = 0; worker < Workers; ++worker) {
      Require(name, "pools reused", chunks.Resets(worker) != 0, "no pool was reset");
    }
    const vk::MemoryBarrier host{.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                                 .dstAccessMask = vk::AccessFlagBits::eHostRead};
    scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                                 vk::PipelineStageFlagBits::eHost, {}, 1, &host, 0,
                                                 nullptr, 0, nullptr);
    scheduler.Finish();
    results.Invalidate(0, results.Size());
    const auto *result = reinterpret_cast<const u32 *>(results.Mapped().data());
    for (u32 round = 0; round < Rounds; ++round) {
      Require(name, "order", result[round] == seed(round) + 3 * 17,
              "commands ran out of order");
    }
    m_device.destroySemaphore(gate, nullptr);
    m_device.destroyPipeline(pipeline, nullptr);
    m_device.destroyPipelineLayout(layout, nullptr);
    m_device.destroyDescriptorSetLayout(descriptor_layout, nullptr);
    std::printf("[gpu]     %-32s ok, %.1f us per placed buffer with its edge and submit\n", name,
                std::chrono::duration<double, std::micro>(placing).count() / (Rounds * Workers));
  }
