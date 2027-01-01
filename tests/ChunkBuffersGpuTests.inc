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

  // Worker threads record draws into secondary buffers, which the scheduler runs inside a pass, in an order of
  // its own and between draws that it records itself. Every draw blends over what is there with colors and a
  // place of its own, so the pixels show the order. Each round draws the same into another image, all inline,
  // and both have to stay equal. Everything a draw needs is bound and set as the emulator does it, where a
  // state that the scheduler takes for set is left out.
  void CheckChunksInPass(bool recorded) {
    const char *name = recorded ? "ChunksInPass" : "ChunksInPassNoRecorder";
    EnsureRuntimeContext();
    if (!m_runtime_context.maintenance7_enabled) {
      std::printf("[gpu]     %-32s skipped, no VK_KHR_maintenance7\n", name);
      return;
    }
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

    constexpr u32 Workers = 3, Parts = 2, Side = 32;
    // Of a round: 0, 7 and 14 inline, between them three buffers of two draws each.
    constexpr u32 Draws = 15;
    constexpr u32 Gated = 3 * ChunkBuffers::BuffersPerPool / Parts, Rounds = Gated + 150;
    constexpr uint64_t Tile = Side * Side * sizeof(u32);
    enum Target : u32 { Inline, Mixed, Swapped };

    // gpu_test_queue_draw.frag: each pixel walks through the words, as many steps as the constant says.
    const vk::DescriptorSetLayoutBinding binding{0, vk::DescriptorType::eStorageBuffer, 1,
                                                 vk::ShaderStageFlagBits::eFragment};
    vk::DescriptorSetLayoutCreateInfo descriptors{};
    descriptors.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    descriptors.bindingCount = 1;
    descriptors.pBindings = &binding;
    vk::DescriptorSetLayout descriptor_layout = nullptr;
    RequireVk(name, "descriptors",
              m_device.createDescriptorSetLayout(&descriptors, nullptr, &descriptor_layout),
              "vkCreateDescriptorSetLayout");
    const vk::PushConstantRange push{vk::ShaderStageFlagBits::eFragment, 0, sizeof(u32)};
    vk::PipelineLayoutCreateInfo layout_info{};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &descriptor_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    vk::PipelineLayout layout = nullptr;
    RequireVk(name, "layout", m_device.createPipelineLayout(&layout_info, nullptr, &layout),
              "vkCreatePipelineLayout");
    const auto vertex = CompileSPV(GPU_BLIT_FS_TRIANGLE_SPV, m_device);
    const auto fragment = CompileSPV(GPU_TEST_QUEUE_DRAW_SPV, m_device);
    std::array<vk::PipelineShaderStageCreateInfo, 2> stages{};
    stages[0].stage = vk::ShaderStageFlagBits::eVertex;
    stages[0].module = vertex;
    stages[0].pName = "main";
    stages[1].stage = vk::ShaderStageFlagBits::eFragment;
    stages[1].module = fragment;
    stages[1].pName = "main";
    const vk::PipelineVertexInputStateCreateInfo vertex_input{};
    vk::PipelineInputAssemblyStateCreateInfo assembly{};
    assembly.topology = vk::PrimitiveTopology::eTriangleList;
    const vk::PipelineViewportStateCreateInfo viewport_state{}; // Both counts are dynamic.
    vk::PipelineRasterizationStateCreateInfo rasterization{};
    rasterization.lineWidth = 1.0f;
    const vk::PipelineMultisampleStateCreateInfo multisample{};
    vk::PipelineColorBlendAttachmentState attachment{};
    attachment.blendEnable = true;
    attachment.srcColorBlendFactor = vk::BlendFactor::eConstantColor;
    attachment.dstColorBlendFactor = vk::BlendFactor::eOneMinusConstantColor;
    attachment.srcAlphaBlendFactor = vk::BlendFactor::eConstantAlpha;
    attachment.dstAlphaBlendFactor = vk::BlendFactor::eOneMinusConstantAlpha;
    attachment.colorWriteMask =
        vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
        vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    vk::PipelineColorBlendStateCreateInfo blend{};
    blend.attachmentCount = 1;
    blend.pAttachments = &attachment;
    constexpr std::array dynamic_states{vk::DynamicState::eViewportWithCount,
                                        vk::DynamicState::eScissorWithCount,
                                        vk::DynamicState::eBlendConstants};
    vk::PipelineDynamicStateCreateInfo dynamic{};
    dynamic.dynamicStateCount = static_cast<u32>(dynamic_states.size());
    dynamic.pDynamicStates = dynamic_states.data();
    const auto format = vk::Format::eR8G8B8A8Unorm;
    vk::PipelineRenderingCreateInfo rendering_format{};
    rendering_format.colorAttachmentCount = 1;
    rendering_format.pColorAttachmentFormats = &format;
    vk::GraphicsPipelineCreateInfo create{};
    create.pNext = &rendering_format;
    create.stageCount = static_cast<u32>(stages.size());
    create.pStages = stages.data();
    create.pVertexInputState = &vertex_input;
    create.pInputAssemblyState = &assembly;
    create.pViewportState = &viewport_state;
    create.pRasterizationState = &rasterization;
    create.pMultisampleState = &multisample;
    create.pColorBlendState = &blend;
    create.pDynamicState = &dynamic;
    create.layout = layout;
    vk::Pipeline pipeline = nullptr;
    RequireVk(name, "pipeline",
              m_device.createGraphicsPipelines(nullptr, 1, &create, nullptr, &pipeline),
              "vkCreateGraphicsPipelines");

    std::vector<u32> contents(65536 + 1024);
    for (u32 i = 0; i < contents.size(); ++i) contents[i] = i * 2654435761u;
    auto words = CreateHostBuffer(name, contents.size() * sizeof(u32),
                                  vk::BufferUsageFlagBits::eStorageBuffer, contents);
    std::array<Image, 3> images;
    std::array<RenderState, 3> passes{};
    for (u32 i = 0; i < images.size(); ++i) {
      images[i] = CreateImage2D(name, Side, Side, format, vk::ImageUsageFlagBits::eColorAttachment,
                                std::vector<u32>(Side * Side, 0), 1, vk::ImageLayout::eGeneral);
      passes[i].width = passes[i].height = Side;
      passes[i].num_color_attachments = 1;
      passes[i].color_attachments[0].image_view = images[i].view;
      passes[i].color_attachments[0].image_layout = vk::ImageLayout::eGeneral;
    }
    // Two tiles for each round, then that of the swapped order.
    Libs::Graphics::Buffer results(m_runtime_context, scheduler, MemoryUsage::Download, 0,
                                   vk::BufferUsageFlagBits::eTransferDst, (2 * Rounds + 1) * Tile);

    // The inline draws set the same state each time, so what they set before the buffers would be missing if
    // the scheduler still took it for set.
    const auto draw = [&](vk::CommandBuffer command, DynamicState &state, u32 round, u32 index) {
      const u32 seed = round * Draws + index;
      const bool whole = index % 7 == 0;
      const vk::Viewport viewport{0.0f, 0.0f, float(Side), float(Side), 0.0f, 1.0f};
      vk::Rect2D area{{0, 0}, {Side, Side}};
      std::array<float, 4> amount{0.5f, 0.5f, 0.5f, 0.5f};
      if (!whole) {
        area = vk::Rect2D{{static_cast<int32_t>(seed * 7 % (Side / 2)), static_cast<int32_t>(seed * 5 % (Side / 2))},
                          {Side / 2, Side / 2}};
        for (u32 i = 0; i < amount.size(); ++i) {
          amount[i] = 0.2f + 0.6f * static_cast<float>(seed * (37 + i * 6) % 97) / 96.0f;
        }
      }
      state.SetViewports(std::span(&viewport, 1));
      state.SetScissors(std::span(&area, 1));
      state.SetBlendConstants(amount);
      state.SetLineWidth(1.0f);
      state.Commit(m_runtime_context, command);
      const vk::DescriptorBufferInfo buffer{words.buffer, 0, VK_WHOLE_SIZE};
      vk::WriteDescriptorSet write{};
      write.descriptorCount = 1;
      write.descriptorType = vk::DescriptorType::eStorageBuffer;
      write.pBufferInfo = &buffer;
      const u32 steps = 1 + seed % 3;
      command.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, layout, 0, 1, &write);
      command.pushConstants(layout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(steps), &steps);
      command.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
      command.draw(3, 1, 0, 0);
    };

    ChunkBuffers chunks(m_runtime_context, scheduler.GetMasterSemaphore(), Workers,
                        vk::CommandBufferLevel::eSecondary);
    PassFormats formats;
    formats.colors[0] = format;
    formats.color_count = 1;
    // Two of each: the workers record a round while the one before is run and submitted.
    std::array<std::array<std::array<ChunkBuffers::Buffer, Parts>, Workers>, 2> finished{};
    const auto record = [&](u32 worker, u32 round) {
      for (u32 part = 0; part < Parts; ++part) {
        // In the second part the last worker's buffer runs first.
        const u32 index = part == 0 ? 1 + 2 * worker : 8 + 2 * ((worker + 1) % Workers);
        const auto command = chunks.BeginInPass(worker, formats);
        DynamicState state;
        state.Invalidate();
        draw(command, state, round, index);
        draw(command, state, round, index + 1);
        finished[round % 2][worker][part] = chunks.End(worker);
      }
    };

    const auto draw_inline = [&](Target target, u32 round) {
      scheduler.Current().BeginRendering(passes[target]);
      for (u32 i = 0; i < Draws; ++i) {
        u32 index = i;
        if (target == Swapped && (i == 1 || i == 2)) index += 4;
        if (target == Swapped && (i == 5 || i == 6)) index -= 4;
        draw(scheduler.Current().Handle(), scheduler.GetDynamicState(), round, index);
      }
    };
    const auto draw_mixed = [&](u32 round) {
      auto &command = scheduler.Current();
      auto &state = scheduler.GetDynamicState();
      const auto &pieces = finished[round % 2];
      // In every other round it begins as a pass without secondary buffers, which then has to begin again.
      const bool mixed = round % 2 == 0;
      command.BeginRendering(passes[Mixed], mixed);
      draw(command.Handle(), state, round, 0);
      const auto before = command.OpenPass();
      command.BeginRendering(passes[Mixed], true);
      const auto pass = command.OpenPass();
      Require(name, "begin again", (pass == before) == mixed, "wrong pass for secondary buffers");
      const std::array first{pieces[0][0], pieces[1][0], pieces[2][0]};
      scheduler.RunInPass(first);
      command.BeginRendering(passes[Mixed]);
      draw(command.Handle(), state, round, 7);
      const std::array second{pieces[2][1], pieces[0][1], pieces[1][1]};
      scheduler.RunInPass(std::span(second).first(1));
      scheduler.RunInPass(std::span(second).subspan(1));
      draw(command.Handle(), state, round, 14);
      Require(name, "one pass", command.OpenPass() == pass, "a draw after the buffers began another pass");
    };
    const auto keep = [&](Target target, u32 tile) {
      auto &command = scheduler.Current();
      command.EndRendering();
      const vk::BufferImageCopy region{
          .bufferOffset = tile * Tile,
          .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
          .imageExtent = {Side, Side, 1}};
      command.SyncAll(PerfDiag::ComputeBarrier::Command)
          .copyImageToBuffer(images[target].image, vk::ImageLayout::eGeneral, results.Handle(), 1, &region);
      (void)command.SyncAll(PerfDiag::ComputeBarrier::Command);
    };

    // The first submission waits for this, and with it all later ones.
    vk::Semaphore gate;
    vk::SemaphoreTypeCreateInfo type{.semaphoreType = vk::SemaphoreType::eTimeline};
    const vk::SemaphoreCreateInfo gate_info{.pNext = &type};
    RequireVk(name, "gate", m_device.createSemaphore(&gate_info, nullptr, &gate), "createSemaphore");

    std::barrier sync(Workers + 1);
    const auto run = [&](u32 from, u32 to) {
      std::vector<std::jthread> threads;
      for (u32 worker = 0; worker < Workers; ++worker) {
        threads.emplace_back([&, worker] {
          for (u32 round = from; round < to; ++round) {
            record(worker, round);
            sync.arrive_and_wait();
          }
        });
      }
      for (u32 round = from; round < to; ++round) {
        sync.arrive_and_wait();
        draw_inline(Inline, round);
        keep(Inline, 2 * round);
        draw_mixed(round);
        keep(Mixed, 2 * round + 1);
        SubmitInfo submit;
        if (round == 0) {
          draw_inline(Swapped, round);
          keep(Swapped, 2 * Rounds);
          submit.AddWait(gate, 1);
        }
        scheduler.Flush(submit);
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
    const auto *pixels = results.Mapped().data();
    const auto same = [&](u32 a, u32 b) {
      return std::memcmp(pixels + a * Tile, pixels + b * Tile, Tile) == 0;
    };
    Require(name, "order is visible", !same(0, 2 * Rounds), "two swapped buffers gave the same pixels");
    for (u32 round = 0; round < Rounds; ++round) {
      Require(name, "pixels", same(2 * round, 2 * round + 1),
              "round " + std::to_string(round) + " differs from the same draws inline");
    }

    if (recorded) {
      // The recorder's thread stalls at a submission while another thread holds the queue mutex. This one
      // must not wait for it.
      record(0, Rounds);
      std::atomic<bool> held{false}, done{false};
      bool in_time = false;
      std::thread holder([&] {
        Common::LockGuard lock(m_runtime_context.queue_mutex);
        held = true;
        held.notify_one();
        for (u32 i = 0; i < 5000 && !done; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        in_time = done;
      });
      held.wait(false);
      scheduler.Flush();
      scheduler.Current().BeginRendering(passes[Mixed], true);
      scheduler.RunInPass(finished[Rounds % 2][0]);
      done = true;
      holder.join();
      Require(name, "in the ring", in_time, "running secondary buffers waited for the recorder's thread");
      scheduler.Finish();
    }
    if (m_runtime_context.inherited_queries_enabled) {
      const vk::QueryPoolCreateInfo query_info{.queryType = vk::QueryType::eOcclusion, .queryCount = 1};
      vk::QueryPool queries = nullptr;
      RequireVk(name, "queries", m_device.createQueryPool(&query_info, nullptr, &queries),
                "vkCreateQueryPool");
      const auto flags = m_counts_samples_exactly
                             ? vk::QueryControlFlags{vk::QueryControlFlagBits::ePrecise}
                             : vk::QueryControlFlags{};
      auto counted = formats;
      counted.open_query = flags;
      DynamicState state;
      state.Invalidate();
      draw(chunks.BeginInPass(0, counted), state, 0, 1);
      const auto piece = chunks.End(0);
      auto &command = scheduler.Current();
      command.Handle().resetQueryPool(queries, 0, 1);
      command.BeginRendering(passes[Mixed], true);
      command.Handle().beginQuery(queries, 0, flags);
      scheduler.RunInPass({&piece, 1});
      command.Handle().endQuery(queries, 0);
      scheduler.Finish();
      uint64_t samples = 0;
      RequireVk(name, "samples",
                m_device.getQueryPoolResults(queries, 0, 1, sizeof(samples), &samples, sizeof(samples),
                                             vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait),
                "vkGetQueryPoolResults");
      Require(name, "samples", m_counts_samples_exactly ? samples == Side * Side / 4 : samples != 0,
              "an open query did not count the draw of a secondary buffer");
      m_device.destroyQueryPool(queries, nullptr);
    }
    m_device.destroySemaphore(gate, nullptr);
    for (auto &image : images) DestroyImage(&image);
    DestroyBuffer(&words);
    m_device.destroyPipeline(pipeline, nullptr);
    m_device.destroyPipelineLayout(layout, nullptr);
    m_device.destroyDescriptorSetLayout(descriptor_layout, nullptr);
    m_device.destroyShaderModule(fragment, nullptr);
    m_device.destroyShaderModule(vertex, nullptr);
    std::printf("[gpu]     %-32s ok, %u rounds\n", name, Rounds);
  }
