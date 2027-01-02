// Real clicks and keys in a window that is never shown.
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Input;
using Avalonia.Media.Imaging;
using Avalonia.VisualTree;
using Yotei;

static class ClickTests
{
    static void Yes(bool ok, string what) { if (!ok) throw new Exception(what); }
    public static T Find<T>(MainWindow w, Func<T, bool> which) where T : Control => w.GetVisualDescendants().OfType<T>().First(c => c.IsEffectivelyVisible && which(c));
    public static void Click(MainWindow w, Control c)
    {
        var at = c.TranslatePoint(new Point(c.Bounds.Width / 2, c.Bounds.Height / 2), w)!.Value;
        w.MouseMove(at); w.MouseDown(at, MouseButton.Left); w.MouseUp(at, MouseButton.Left);
        Tests.Settle(w, 120);
    }
    static string Text(MainWindow w) => string.Join(" ", w.GetVisualDescendants().OfType<TextBlock>().Where(t => t.IsEffectivelyVisible).Select(t => t.Text));

    // The real buttons, on a made-up emulator folder.
    static void CopyAndBringBack()
    {
        if (Emulator.AnyRunning()) { Console.WriteLine("SKIPPED copying saves: an emulator is running"); return; }
        var folder = Emulator.Root;
        var file = Path.Combine(Directory.CreateDirectory(Path.Combine(folder, "_SaveData", "PPSA26344")).FullName, "a.txt");
        File.WriteAllText(file, "first");
        var w = Tests.Open(1280, 800);
        var m = (Model)w.DataContext!;
        w.Show("saves", null);
        Tests.Settle(w, 300);
        Click(w, Find<Button>(w, b => b.Content as string == "Copy now"));
        Tests.Settle(w, 500);
        Yes(m.Emulator.Backups().Length == 1, "copy now");
        File.WriteAllText(file, "second");
        Click(w, Find<Button>(w, b => b.Content as string == "Bring back"));
        Tests.Settle(w, 500);
        Yes(File.ReadAllText(file) == "first", "the copy is back");
        var stored = Directory.GetFiles(Path.Combine(folder, "_SaveBackups"), "a.txt", SearchOption.AllDirectories).Select(File.ReadAllText).Order().ToArray();
        Yes(stored is ["first", "second"], "the save it replaced was kept: " + string.Join(",", stored));
        w.Close();
    }

    static Row RowOf(MainWindow w, string name) => w.GetVisualDescendants().OfType<Row>().First(r => r.Name == name);
    static void ClickIn(MainWindow w, Row row, Func<Control, bool> which)
    {
        row.BringIntoView();
        Tests.Settle(w, 60);
        Click(w, row.GetVisualDescendants().OfType<Control>().First(c => c.IsEffectivelyVisible && which(c)));
    }

    // The nested pause values, automatic folders and extra game patches, on the System page.
    static void SystemPage()
    {
        var patches = Directory.CreateDirectory(Path.Combine(Emulator.Root, "game_patches")).FullName;
        File.WriteAllText(Path.Combine(patches, "a.json"), LogicTests.PatchFile("Less fog", "100", "0011"));
        File.WriteAllText(Path.Combine(patches, "b.json"), LogicTests.PatchFile("No fog", "101", "00"));
        var w = Tests.Open(1280, 800);
        var m = (Model)w.DataContext!;
        w.Show("system", null);
        Tests.Settle(w, 200);

        var prepare = RowOf(w, "PrewarmPipelines");
        Yes(prepare.Usable && !m.Prewarming, "the current emulator offers a normal start");
        ClickIn(w, prepare, c => c is CheckBox);
        var (args, env) = m.Launch;
        Yes(m.Prewarming && args.Contains("--shader-cache") && args.Contains("--shader-list")
            && args.Contains("--no-pipelines-on-demand") && args.Contains("--no-background-shaders")
            && args.Contains("--no-other-shader-lists-background") && env["KYTY_REBUILD_ON_START"] == "1",
            "Play keeps the known pipelines and rebuilds before the game");
        ClickIn(w, prepare, c => c is CheckBox);
        Yes(!m.Prewarming && m.Launch.Args.Count == 0 && m.Launch.Env.Count == 0, "ordinary Play has no overrides");

        Yes(RowOf(w, "WaitWords").IsEffectivelyVisible, "auto shows its values");
        m.S.Compile = "always"; Tests.Settle(w, 60);
        Yes(!RowOf(w, "WaitWords").IsEffectivelyVisible, "always hides them");
        m.S.Compile = "auto"; Tests.Settle(w, 60);
        ClickIn(w, RowOf(w, "LeaveOutDraws"), c => c is CheckBox);
        Yes(!m.S.LeaveOutDraws && !RowOf(w, "DrawWords").Usable && m.PauseChanged, "a switch of the pause");
        ClickIn(w, RowOf(w, "PauseReset"), c => c is Button);
        Yes(m.S.LeaveOutDraws && !m.PauseChanged, "back to standard");

        Yes(!RowOf(w, "AsyncCompute").IsEffectivelyVisible, "advanced values are folded away");
        ClickIn(w, RowOf(w, "Advanced"), c => c is Button { Content: "Show" });
        Yes(!RowOf(w, "AsyncEarlyLabels").Usable && !m.AdvancedChanged, "early labels need async compute");
        ClickIn(w, RowOf(w, "AsyncCompute"), c => c is CheckBox);
        Yes(m.S.AsyncCompute && RowOf(w, "AsyncEarlyLabels").Usable && m.AdvancedChanged, "an advanced switch");
        m.S.Hdr = true; m.S.UpscaleGuard = 2; Tests.Settle(w, 60);
        ClickIn(w, RowOf(w, "Advanced"), c => c is Button { Content: "Back to standard" });
        Yes(m.S is { AsyncCompute: false, UpscaleGuard: 1, Hdr: true } && !m.AdvancedChanged, "advanced back to standard, the rest stays");
        Yes(m.S.OcclusionQueries, "occlusion queries are on by default");
        ClickIn(w, RowOf(w, "OcclusionQueries"), c => c is CheckBox);
        Yes(!m.S.OcclusionQueries && m.AdvancedChanged, "and can be switched off");
        ClickIn(w, RowOf(w, "OcclusionQueries"), c => c is CheckBox);
        ClickIn(w, RowOf(w, "Advanced"), c => c is Button { Content: "Hide" });
        Yes(!RowOf(w, "AsyncCompute").IsEffectivelyVisible, "folded again");

        var untouched = m.S.ToJson();
        ClickIn(w, RowOf(w, "GpuBackend"), c => c is Button { Content: "Show" });
        Yes(m.S.ToJson() == untouched && !m.GpuBackendChanged, "looking at the GPU backend changes nothing");
        foreach (var key in Settings.GpuBackend) Yes(RowOf(w, char.ToUpperInvariant(key[0]) + key[1..]).IsEffectivelyVisible, "a row for " + key);
        ClickIn(w, RowOf(w, "GpuAsyncCompute"), c => c is CheckBox);
        Yes(!m.S.GpuAsyncCompute && m.GpuBackendChanged && !m.AdvancedChanged, "a GPU backend switch");
        ClickIn(w, RowOf(w, "GpuBackend"), c => c is Button { Content: "Back to standard" });
        Yes(m.S is { GpuAsyncCompute: true, Hdr: true } && !m.GpuBackendChanged, "GPU backend back to standard, the rest stays");
        ClickIn(w, RowOf(w, "GpuBackend"), c => c is Button { Content: "Hide" });
        Yes(!RowOf(w, "GpuAsyncCompute").IsEffectivelyVisible, "GPU backend folded again");

        m.S.DlssDir = "C:\\"; Tests.Settle(w, 60);
        ClickIn(w, RowOf(w, "DlssDir"), c => c is Button { Content: "Automatic" });
        Yes(m.S.DlssDir == "", "back to automatic");

        Row Patch(string title) => w.GetVisualDescendants().OfType<Row>().First(r => r.Title == title);
        ClickIn(w, Patch("Less fog"), c => c is CheckBox);
        Yes(m.S.Patches is ["a.json"] && !Patch("No fog").Usable && Patch("No fog").Warn!.Contains("Less fog"), "the second patch for one place is refused");
        ClickIn(w, Patch("Less fog"), c => c is CheckBox);
        Yes(m.S.Patches.Length == 0 && Patch("No fog").Usable, "and free again");
        w.Close();
    }

    // The upscaler by card, as the Picture page offers it.
    static void Upscalers()
    {
        void Page(string[] flags, Action<MainWindow, Model> look)
        {
            var w = Tests.Open(1280, 800, ["fresh", .. flags]);
            w.Show("picture", null);
            Tests.Settle(w, 200);
            look(w, (Model)w.DataContext!);
            w.Close();
            File.Delete(Emulator.ConfigFile);
        }
        static string[] Offered(MainWindow w) => RowOf(w, "Upscaler").GetVisualDescendants().OfType<ListBoxItem>().Where(i => i.IsEffectivelyVisible).Select(i => ((Choice)i.DataContext!).Name).ToArray();
        static bool Asks(MainWindow w, string button) => w.GetVisualDescendants().OfType<Button>().Any(b => b.IsEffectivelyVisible && b.Content as string == button);

        Page(["amd", "fsr", "dlss"], (w, m) =>
        {
            Yes(Offered(w) is ["FSR 4", "FSR 3"] && m is { UpscalerName: "FSR 4", RealUpscaler: "fsr4", UpscalerWarn: null }, "AMD: FSR 4 first, no DLSS");
            ClickIn(w, RowOf(w, "Upscaler"), c => c is ListBoxItem { DataContext: Choice { Name: "FSR 3" } });
            Yes(m is { UpscalerName: "FSR 3", S.Upscaler: "game" }, "FSR 3 chosen");
            ClickIn(w, RowOf(w, "Upscaler"), c => c is ListBoxItem { DataContext: Choice { Name: "FSR 4" } });
            Yes(m is { UpscalerName: "FSR 4", S.Upscaler: "fsr4" }, "and FSR 4 again");
            Yes(m is { Even: true, S: { MaxFps: 34, FlipsWhenReady: true } }, "even frame times on AMD");
            ClickIn(w, RowOf(w, "EvenFrames"), c => c is CheckBox);
            Yes(m is { Even: false, S: { MaxFps: 0, FlipsWhenReady: false } }, "and off");
            m.S.FsrModel = "fsr3"; Tests.Settle(w, 100);
            Yes(Offered(w) is ["FSR 3.1", "FSR 3"] && m.UpscalerName == "FSR 3.1", "the library's FSR 3 by hand");
        });
        Page(["amd", "loader"], (w, m) => Yes(Offered(w) is [] && Asks(w, "Download FSR 4") && !Asks(w, "Download DLSS") && m is { UpscalerName: "FSR 3", HasFsr: true } && m.UpscalerWarn!.Contains("FSR 4"), "AMD without the upscaler is offered it"));
        Page(["nvidia", "loader", "dlss"], (w, m) =>
        {
            Yes(Offered(w) is ["DLSS", "FSR 3"] && !Asks(w, "Download FSR 4") && m is { UpscalerName: "DLSS", UpscalerWarn: null }, "NVIDIA: nothing is missing");
            m.S.Upscaler = "fsr4"; Tests.Settle(w, 100);
            Yes(m.UpscalerName == "FSR 3" && RowOf(w, "Upscaler").GetVisualDescendants().OfType<ListBox>().Single().SelectedItem is Choice { Name: "FSR 3" }, "settings of an AMD PC");
        });
        Page(["nvidia", "fsr"], (w, m) => Yes(Offered(w) is [] && Asks(w, "Download DLSS") && !Asks(w, "Download FSR 4") && m.UpscalerName == "FSR 3", "NVIDIA without DLSS"));
        Page(["intel", "fsr", "dlss"], (w, m) => Yes(Offered(w) is [] && !Asks(w, "Download DLSS") && !Asks(w, "Download FSR 4") && m is { UpscalerName: "FSR 3", UpscalerWarn: null }, "Intel: FSR 3"));
        Page(["amd", "fsr", "old"], (w, m) => Yes(m.UpscalerName == "FSR 3" && !Asks(w, "Download FSR 4"), "an old emulator knows no FSR 4"));
        Page(["amd", "fsr", "game"], (w, m) =>
        {
            void Look() { for (var look = m.Look(); !look.IsCompleted;) Tests.Settle(w, 20); }
            m.S.Suggested = true;
            m.S.GpuImageFills = false;
            Look();
            Yes(m.S.GpuImageFills, "a file from before says nothing about the fills: on with AMD");
            m.S.GpuImageFills = false;
            m.Save();
            Look();
            Yes(!m.S.GpuImageFills, "switched off, they stay off");
        });
        // Frames made by DLSS, only for cards that can.
        static bool Shows(MainWindow w, string row) => w.GetVisualDescendants().OfType<Row>().Single(r => r.Name == row).IsEffectivelyVisible;
        foreach (var card in new[] { "nvidia", "amd", "intel" })
            Page([card, "fsr", "dlss", "streamline", "dlssframes"], (w, m) => Yes(!Shows(w, "FrameGenMethod") && !Shows(w, "FrameGenTimes") && Shows(w, "FrameGenMax") && m is { DlssFrames: false, SyncWarn: null }, card + " sees nothing new"));
        Page(["rtx40", "fsr", "dlss"], (w, m) => Yes(Shows(w, "FrameGenMethod") && Asks(w, "Download NVIDIA's files") && Shows(w, "FrameGenMax") && m is { DlssFrames: false, Generates: true, GeneratorWarn: null } && m.GeneratorHelp.Contains("5 MB"), "RTX 40 without the files: they are offered, and FSR runs"));
        Page(["rtx40", "fsr", "dlss", "dlssframes"], (w, m) => Yes(m is { DlssFrames: false, RealGenerator: "fsr" } && m.GeneratorWarn!.Contains("FSR is used"), "chosen, but the files are gone"));
        Page(["rtx40", "fsr", "dlss", "streamlinepart"], (w, m) => Yes(!m.PicksGenerator && m.GeneratorWarn!.Contains("sl.common.dll"), "the missing file has a name"));
        Page(["rtx40", "fsr", "dlss", "streamline"], (w, m) =>
        {
            Yes(m is { PicksGenerator: true, RealGenerator: "fsr", DlssFrames: false }, "FSR is preselected");
            ClickIn(w, RowOf(w, "FrameGenMethod"), c => c is ListBoxItem { DataContext: Choice { Name: "DLSS" } });
            Yes(m is { DlssFrames: true, S.FrameGenMethod: "dlss", MadeShare: 1 } && !Shows(w, "FrameGenTimes") && !Shows(w, "FrameGenMax") && m.FramesText.Contains("80"), "RTX 40: always 2x");
            m.S.FrameGenMultiplier = 4;
            Yes(m.Multiplier == 2, "from an RTX 50 PC");
            m.S.PresentMode = "Fifo";
            Yes(m.SyncWarn != null, "V-Sync is not possible");
        });
        Page(["rtx50", "dlss", "streamline"], (w, m) =>
        {
            Yes(Asks(w, "Download") && !m.Generates, "without AMD's files FSR is offered");
            ClickIn(w, RowOf(w, "FrameGenMethod"), c => c is ListBoxItem { DataContext: Choice { Name: "DLSS" } });
            Yes(m.HasGenerator && Shows(w, "FrameGenTimes"), "DLSS does not need them");
            m.S.FrameGen = true; Tests.Settle(w, 100);
            ClickIn(w, RowOf(w, "FrameGenTimes"), c => c is ListBoxItem { DataContext: Choice { Name: "3x" } });
            Yes(m is { S.FrameGenMultiplier: 3, MadeShare: 2 } && m.FramesText.Contains("120"), "3x");
        });
        Page(["rtx40", "fsr", "streamline", "old"], (w, m) => Yes(!Shows(w, "FrameGenMethod"), "an old emulator does not know it"));

        // Reflex, only for NVIDIA cards.
        foreach (var card in new[] { "amd", "intel" }) Page([card, "fsr", "dlss"], (w, m) => Yes(!Shows(w, "Reflex"), card + " has no Reflex"));
        Page(["nvidia", "old"], (w, m) => Yes(!Shows(w, "Reflex"), "an old emulator does not know it"));
        Page(["nvidia", "fsr", "dlss"], (w, m) =>
        {
            Yes(Shows(w, "Reflex") && m.S.Reflex == "off", "off unless chosen");
            ClickIn(w, RowOf(w, "Reflex"), c => c is ListBoxItem { DataContext: Choice { Name: "On + Boost" } });
            Yes(m.S.Reflex == "boost" && m.ReflexHelp.Contains("power"), "boost");
            ClickIn(w, RowOf(w, "Reflex"), c => c is ListBoxItem { DataContext: Choice { Name: "On" } });
            Yes(m.S.Reflex == "on", "on");
            var suggest = Find<Button>(w, b => b.Content as string == "Suggest for this PC");
            suggest.BringIntoView(); Tests.Settle(w, 60);
            Click(w, suggest);
            Yes(m.S.Reflex == "off", "a suggestion does not turn it on");
        });

        Directory.Delete(Emulator.GameFolder, true);
        Page(["nvidia"], (w, m) => { }); // the rest goes on with this card and without files
    }

    // Every long page can be scrolled to its end, with the wheel anywhere on it and with the bar.
    static void Scrolling()
    {
        var patches = Directory.CreateDirectory(Path.Combine(Emulator.Root, "game_patches")).FullName;
        foreach (var f in Directory.GetFiles(patches)) File.Delete(f);
        File.WriteAllText(Path.Combine(patches, "size.json"), LogicTests.PatchFile("Render at 1280x720", "D5E33C", "0011"));
        for (var i = 0; i < 11; i++) File.WriteAllText(Path.Combine(patches, $"p{i}.json"), LogicTests.PatchFile("Patch " + i, "10" + i.ToString("X") + "0", "0011"));
        foreach (var (width, height) in new[] { (1280, 800), (1040, 680) })
            foreach (var page in new[] { "system", "picture" })
            {
                var w = Tests.Open(width, height);
                w.Show(page, null);
                Tests.Settle(w, 300);
                if (page == "system") Yes(w.GetVisualDescendants().OfType<Row>().Count(r => r.Title.StartsWith("Patch ")) == 11 && !w.GetVisualDescendants().OfType<Row>().Any(r => r.Title == "Render at 1280x720"), "a patch for the render size is not listed");
                var main = w.GetVisualDescendants().OfType<ScrollViewer>().First(v => v.Name == "Main");
                double End() => main.Extent.Height - main.Viewport.Height;
                foreach (var x in new[] { 60.0, main.Bounds.Width / 2, main.Bounds.Width - 80 })
                {
                    main.Offset = default;
                    for (var i = 0; i < 25; i++) { w.MouseWheel(new(x, height / 2), new(0, -4)); Tests.Settle(w, 5); }
                    Yes(main.Offset.Y > End() - 2, $"{page} {width}: the wheel at x {x:0} stops at {main.Offset.Y:0} of {End():0}");
                }
                main.Offset = default;
                Tests.Settle(w, 100);
                var thumb = main.GetVisualDescendants().OfType<Avalonia.Controls.Primitives.ScrollBar>().First(b => b.Orientation == Avalonia.Layout.Orientation.Vertical && b.IsEffectivelyVisible && b.TemplatedParent == main).GetVisualDescendants().OfType<Avalonia.Controls.Primitives.Thumb>().First();
                var at = thumb.TranslatePoint(new(thumb.Bounds.Width / 2, thumb.Bounds.Height / 2), w)!.Value;
                w.MouseMove(at); w.MouseDown(at, MouseButton.Left);
                for (var y = at.Y; y < height + 100; y += 3) { w.MouseMove(new(at.X, y)); Tests.Settle(w, 1); }
                w.MouseUp(new(at.X, height + 100), MouseButton.Left);
                Tests.Settle(w, 100);
                Yes(main.Offset.Y > End() - 2, $"{page} {width}: dragging the bar stops at {main.Offset.Y:0} of {End():0}, thumb {thumb.Bounds} at {at}");
                w.Close();
            }
        foreach (var f in Directory.GetFiles(patches)) File.Delete(f);
    }

    // A game that is put there or chosen while the launcher is open shows its picture at once.
    static void PictureAtOnce()
    {
        string Game(string name, bool picture)
        {
            var folder = Directory.CreateDirectory(Path.Combine(Emulator.Root, name, "sce_sys")).FullName;
            File.WriteAllText(Path.Combine(folder, "param.json"), """{"titleId":"PPSA26344","contentVersion":"01.512.000"}""");
            File.WriteAllText(Path.Combine(Emulator.Root, name, "eboot.bin"), "");
            if (picture) foreach (var file in new[] { "pic0.png", "icon0.png" })
            {
                using var drawn = new RenderTargetBitmap(new(640, 360));
                using (var c = drawn.CreateDrawingContext()) c.FillRectangle(Avalonia.Media.Brushes.Teal, new(0, 0, 640, 360));
                drawn.Save(Path.Combine(folder, file));
            }
            return Path.Combine(Emulator.Root, name);
        }
        var w = Tests.Open(1280, 800, "fresh");
        var m = (Model)w.DataContext!;
        Tests.Settle(w, 60);
        var plain = w.Icon;
        Yes(m.Art == null && !m.Ready, "no game yet");
        void Wait(Task work) { while (!work.IsCompleted) Tests.Settle(w, 20); work.GetAwaiter().GetResult(); Tests.Settle(w, 60); }
        var game = Game("game", true);
        Wait(m.Return());
        Yes(m.Ready && m.Art != null && w.Icon != plain, "found when the player comes back");
        var first = m.Art;
        m.S.GameDir = Game("bare", false);
        Wait(m.Look());
        Yes(m.Ready && m.Art == null && w.Icon == plain, "another game without a picture");
        m.S.GameDir = Game("second", true);
        Wait(m.Look());
        Yes(m.Art != null && m.Art != first, "a chosen one");
        w.Close();
        Directory.Delete(game, true);
    }

    // Another language shows at once, without a restart, and no page shows an id in place of its words.
    static void Languages()
    {
        var w = Tests.Open(1280, 800, "pad");
        var m = (Model)w.DataContext!;
        foreach (var locale in Localization.Locales.Append("")) // "" is English here
        {
            w.Show("system", null);
            Tests.Settle(w, 60);
            var list = (ComboBox)RowOf(w, "UiLanguage").Content!;
            list.SelectedItem = list.ItemsSource!.OfType<Choice>().First(c => (string)c.Value == locale);
            Tests.Settle(w, 200);
            var words = Strings.Catalog(locale == "" ? Localization.English : locale);
            Yes(m.S.UiLanguage == locale && Text(w).Contains(words["system.uiLanguage"]) && Find<Button>(w, b => b.Classes.Contains("here")).Content as string == words["nav.system"], "at once: " + locale);
            foreach (var page in new[] { "play", "picture", "controls", "trophies", "saves", "versions", "system" })
            {
                w.Show(page, null);
                Tests.Settle(w, 60);
                var shown = w.GetVisualDescendants().OfType<Control>().SelectMany(c => new[] { (c as TextBlock)?.Text, (c as ContentControl)?.Content as string, (c as Row)?.Title, (c as Row)?.Help, Avalonia.Automation.AutomationProperties.GetName(c) });
                var raw = shown.FirstOrDefault(t => t != null && Strings.Catalog(Localization.English).Keys.Any(t.Contains));
                Yes(raw == null, $"{locale}, {page}: shows {raw}");
            }
        }
        w.Close();
    }

    public static void Run()
    {
        Languages();
        {
            var update = Directory.CreateDirectory(Path.Combine(Emulator.Root, "update"));
            var w = Tests.Open(1280, 800, "fresh", "game");
            var m = (Model)w.DataContext!;
            m.S.UpdateDir = update.FullName;
            void Scan() { m.Info = m.Emulator.Look(m.S); m.Refresh(); }
            Scan();
            Yes(m.CanPlay, "an update without param.json is allowed");
            var folder = Directory.CreateDirectory(Path.Combine(update.FullName, "sce_sys"));
            File.WriteAllText(Path.Combine(folder.FullName, "param.json"), """{"titleId":"PPSA00000"}""");
            Scan();
            Yes(m.Ready && !m.CanPlay, "an update for another game blocks Play");
            update.Delete(true);
            Scan();
            Yes(!m.CanPlay, "a missing update blocks Play");
            m.S.UpdateDir = "";
            Scan();
            Yes(m.CanPlay, "removing the update allows Play again");
            w.Close();
        }
        foreach (var flags in new[] { new string[] { }, ["pad"], ["fresh"], ["empty"], ["old"], ["running"] })
        {
            var w = Tests.Open(1280, 800, flags);
            var m = (Model)w.DataContext!;
            var before = m.S.ToJson();
            foreach (var page in new[] { "Picture", "Controls", "Trophies", "Saves", "System", "Play" })
            {
                Click(w, Find<Button>(w, b => b.Classes.Contains("nav") && b.Content as string == page));
                Yes(Find<Button>(w, b => b.Classes.Contains("here")).Content as string == page, "tab " + page);
            }
            Yes(m.S.ToJson() == before, "opening pages changed a setting, with " + string.Join("+", flags));
            w.Close();
        }

        // Play shows its links only with a game.
        var window = Tests.Open(1280, 800, "game");
        Tests.Settle(window, 200);
        var model = (Model)window.DataContext!;
        Click(window, Find<Button>(window, b => b.Classes.Contains("link") && b.Content as string == model.UpscalerName));
        Tests.Settle(window, 200);
        var focus = window.FocusManager!.GetFocusedElement() as Visual;
        Yes(focus?.FindAncestorOfType<Row>(true)?.Name == "Upscaler", "the DLSS link leads to its row, got " + focus);

        var failed = Tests.Open(1280, 800, "failed");
        Tests.Settle(failed, 200);
        Click(failed, Find<Button>(failed, b => b.Content as string == "Copy message"));
        Tests.Settle(failed, 200);
        Yes(Text(failed).Contains("Copied."), "copy message");
        failed.Close();

        var undone = false;
        model.Toast("Something happened.", "Undo", () => undone = true);
        Tests.Settle(window, 100);
        Click(window, Find<Button>(window, b => b.Content as string == "Undo"));
        Yes(undone && !Text(window).Contains("Something happened."), "undo in the message");

        model.S.Hdr = !model.S.Hdr;
        window.Close();
        Yes(Config.Read(Config.Parse(File.ReadAllText(Emulator.ConfigFile))!).Hdr == model.S.Hdr, "a change right before closing is saved");
        Directory.Delete(Path.Combine(Emulator.Root, "game"), true); // the rest starts without one
        Upscalers();
        SystemPage();
        Scrolling();
        PictureAtOnce();
        CopyAndBringBack();
        Console.WriteLine("clicks OK");
    }
}
