// The guest's markers in nested, broken and chained lists (KYTY_GUEST_MARKERS).
void CheckPm4GuestMarkers(RenderContext &renderer) {
  constexpr const char *name = "Pm4GuestMarkers";
  const auto saved = std::exchange(g_guest_markers, true);
  CommandProcessor processor(renderer, 0);
  uint32_t written = 0;

  // Fills a list through the library, then ends it with a write that shows that it was read in step.
  struct List {
    std::array<uint32_t, 256> words{};
    CommandBufferLayout layout{words.data(), words.data() + words.size(), words.data(),
                               words.data() + words.size(), nullptr, nullptr, 0};
    Agc::CommandBuffer *Buffer() { return reinterpret_cast<Agc::CommandBuffer *>(&layout); }
    void Add(std::initializer_list<uint32_t> packet) {
      layout.cursor_up = std::copy(packet.begin(), packet.end(), layout.cursor_up);
    }
    [[nodiscard]] std::span<const uint32_t> Commands() const {
      return {words.data(), static_cast<size_t>(layout.cursor_up - words.data())};
    }
  };
  const auto low = [](const uint32_t *address) {
    return static_cast<uint32_t>(reinterpret_cast<uint64_t>(address));
  };
  const auto high = [](const uint32_t *address) {
    return static_cast<uint32_t>(reinterpret_cast<uint64_t>(address) >> 32u);
  };
  const auto run = [&](List &list, const char *check, std::string_view path) {
    list.Add({KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0u, low(&written), high(&written), 7u});
    written = 0;
    Pm4Execution execution;
    const auto result = processor.Process(execution, list.Commands());
    Require(name, check, result == Pm4ProcessResult::Complete && written == 7,
            "a marker kept the packets after it from running");
    Require(name, check, processor.GetMarkers().Path() == path, processor.GetMarkers().Path());
    Require(name, check, GuestMarkers::Current().empty(), "a list that has ended left its markers");
  };

  {
    List list;
    Agc::AgcDcbPushMarker(list.Buffer(), "Frame", 0);
    Agc::AgcDcbPushMarker(list.Buffer(), "Shadows", 0);
    Agc::AgcDcbPopMarker(list.Buffer());
    Agc::AgcDcbPushMarker(list.Buffer(), "Cloth", 0);
    run(list, "nested", "Frame/Cloth");
  }
  {
    List list;
    Agc::AgcDcbPushMarker(list.Buffer(), "Frame", 0);
    Agc::AgcDcbSetMarker(list.Buffer(), "Here", 0);
    run(list, "set", "Frame @Here");
  }
  {
    List list;
    Agc::AgcDcbPushMarker(list.Buffer(), "Frame", 0);
    Agc::AgcDcbSetMarker(list.Buffer(), "Here", 0);
    Agc::AgcDcbPopMarker(list.Buffer());
    run(list, "set needs no pop", "");
  }
  {
    List list;
    Agc::AgcDcbPopMarker(list.Buffer());
    Agc::AgcDcbPopMarker(list.Buffer());
    Agc::AgcDcbPushMarker(list.Buffer(), "Frame", 0);
    run(list, "pops without a push", "Frame");
  }
  {
    List list;
    run(list, "left open by the list before", "");
  }
  {
    List list;
    for (uint32_t i = 0; i < GuestMarkers::MaxDepth + 3; ++i) Agc::AgcDcbPushMarker(list.Buffer(), "a", 0);
    for (uint32_t i = 0; i < GuestMarkers::MaxDepth + 1; ++i) Agc::AgcDcbPopMarker(list.Buffer());
    run(list, "too deep", "a/a");
  }
  {
    List list;
    Agc::AgcDcbPushMarker(list.Buffer(), std::string(300, 'x').c_str(), 0);
    run(list, "too long", std::string(GuestMarkers::MaxName, 'x'));
  }
  {
    // No end of the text: what follows in the list is not part of it.
    List list;
    list.Add({KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_PUSH_MARKER), 0x0a80ff41u});
    list.Add({KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_ZERO), 0x42424242u});
    run(list, "garbage", "A???");
  }
  {
    List target;
    Agc::AgcDcbPushMarker(target.Buffer(), "Inner", 0);
    List list;
    Agc::AgcDcbPushMarker(list.Buffer(), "Outer", 0);
    const auto link = [&](bool chain) {
      const auto commands = target.Commands();
      list.Add({KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), low(commands.data()), high(commands.data()),
                0x0f200000u | (chain ? 1u << 20u : 0u) | static_cast<uint32_t>(commands.size())});
    };
    link(false);
    run(list, "called list", "Outer/Inner");

    target.Add({KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 0u, low(&written), high(&written), 9u});
    list.layout.cursor_up = list.words.data();
    Agc::AgcDcbPushMarker(list.Buffer(), "Outer", 0);
    link(true);
    written = 0;
    Pm4Execution execution;
    Require(name, "chained list",
            processor.Process(execution, list.Commands()) == Pm4ProcessResult::Complete &&
                written == 9 && processor.GetMarkers().Path() == "Outer/Inner",
            "the markers did not go on in a chained list");
  }
  {
    g_guest_markers = false;
    List list;
    Agc::AgcDcbPushMarker(list.Buffer(), "Frame", 0);
    run(list, "off", "");
  }
  g_guest_markers = saved;
  std::printf("[host]    %-32s ok\n", name);
}

