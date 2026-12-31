// logic                                 rules, settings, controller reports
// clicks                                clicks and keys through all pages
// controls [folder]                     the Controls page in detail, with pictures of its states if there is a folder
// updates [real|shots <folder>]         new versions and downloads, see UpdatesTests.cs
// shots <folder> <page>[@WxH][+flag]... pictures of pages, without a window on the screen. Flags: lang=zh-Hans (or another) pad amd nvidia intel (pretends such a card) loader fsr (AMD's files without and with the upscaler) dlss game (one that is ready to play) fresh empty (no emulator either) old (an emulator without a version) patches (three, one chosen, one that does not fit) running failed other newer (game version 2.002) advanced (System unfolded, to=<row>) gpu (GPU backend unfolded, to=<row>) offer (the dialog for a new version)
//                                       Reads the folders in the player's own settings, writes only into a temporary folder.
using System.Text.Json.Nodes;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Input;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Yotei;

static class Tests
{
    static string mine = "";

    [STAThread]
    static int Main(string[] args)
    {
        // Report test failures to the invoking terminal, including in the
        // background processes used by the interrupted-update test.
        try { return Run(args); }
        catch (Exception error)
        {
            Console.Error.WriteLine($"Failed {args.FirstOrDefault() ?? "logic"}: {error}");
            return 1;
        }
    }

    static int Run(string[] args)
    {
        Localization.SystemLocale = Localization.English; // the checks compare English words, whatever this PC speaks
        if (args is ["updates", "victim", var sandbox, _])
        {
            // This worker only installs into the parent's throwaway folder.
            // It needs neither Avalonia nor a reset of the parent's data.
            Environment.SetEnvironmentVariable("YOTEI_LAUNCHER_DATA", sandbox);
            return UpdatesTests.Run(args);
        }
        mine = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "YoteiLauncher", "settings.json");
        var root = Path.Combine(Path.GetTempPath(), "yotei-tests-" + (args.FirstOrDefault() ?? "logic"));
        if (Directory.Exists(root)) Directory.Delete(root, true);
        Directory.CreateDirectory(root);
        Environment.SetEnvironmentVariable("YOTEI_LAUNCHER_DATA", root);
        if (args is [] or ["logic"]) { LogicTests.Run(); return 0; }
        AppBuilder.Configure<App>().UseSkia().UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
        Motion.On = false;
        if (args is ["motion", var destination]) return MotionShots(destination);
        if (args is ["shots", var folder, .. var pages]) return Shots(folder, pages);
        Emulator.PcOf = Card("nvidia"); // the same on every PC
        if (args[0] == "updates") return UpdatesTests.Run(args);
        if (args[0] == "controls") return ControlsTests.Run(args.ElementAtOrDefault(1) ?? "");
        ClickTests.Run();
        return 0;
    }

    // Capture the same live interaction with and without Windows animation effects.
    static int MotionShots(string folder)
    {
        foreach (var animate in new[] { true, false })
        {
            Motion.On = animate;
            var path = Directory.CreateDirectory(Path.Combine(folder, animate ? "normal" : "reduced")).FullName;
            var window = Open(1280, 800, "fresh", "pad");
            window.Show("controls", "pad");
            Settle(window);
            var key = window.GetVisualDescendants().OfType<KeyChip>().First(c => c.Control.Id == "Cross");
            var pad = window.GetVisualDescendants().OfType<PadView>().Single();
            var frames = new List<(long Time, Avalonia.Media.Imaging.Bitmap Frame)>();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            frames.Add((0, window.CaptureRenderedFrame()!));
            window.MouseMove(key.TranslatePoint(new(10, 10), window)!.Value);
            foreach (var ms in new[] { 15, 65, 130, 210, 380 })
            {
                Settle(window, (int)Math.Max(1, ms - clock.ElapsedMilliseconds));
                frames.Add((clock.ElapsedMilliseconds, window.CaptureRenderedFrame()!));
            }
            if (pad.Hot != "Cross") throw new Exception("Binding did not highlight");
            foreach (var (time, frame) in frames) using (frame) frame.Save(Path.Combine(path, $"trace-{time:000}.png"));
            window.MouseMove(new(4, 4));
            Settle(window, 350);
            if (pad.Hot != null) throw new Exception("Highlight did not clear");
            window.CaptureRenderedFrame()!.Save(Path.Combine(path, "exit.png"));
            window.Close();
        }
        return 0;
    }

    static int Shots(string folder, string[] pages)
    {
        Directory.CreateDirectory(folder);
        foreach (var spec in pages)
        {
            var flags = spec.Split('+')[1..];
            var place = spec.Split('+')[0].Split('@');
            var size = place.Length > 1 ? place[1].Split('x').Select(int.Parse).ToArray() : [1280, 800];
            var window = Open(size[0], size[1], flags);
            window.Show(place[0], flags.FirstOrDefault(f => f.StartsWith("row="))?[4..]);
            Settle(window);
            if (flags.Contains("advanced"))
            {
                var button = ClickTests.Find<Avalonia.Controls.Button>(window, b => b.Name == "AdvancedButton");
                button.BringIntoView(); Settle(window, 100);
                ClickTests.Click(window, button);
                window.GetVisualDescendants().OfType<Row>().First(r => r.Name == (flags.FirstOrDefault(f => f.StartsWith("to="))?[3..] ?? "RayTracingEarly")).BringIntoView();
                Settle(window);
            }
            if (flags.Contains("gpu"))
            {
                var button = ClickTests.Find<Avalonia.Controls.Button>(window, b => b.Name == "GpuBackendButton");
                button.BringIntoView(); Settle(window, 100);
                ClickTests.Click(window, button);
                window.GetVisualDescendants().OfType<Row>().First(r => r.Name == (flags.FirstOrDefault(f => f.StartsWith("to="))?[3..] ?? "GpuAsyncCompute")).BringIntoView();
                Settle(window);
            }
            if (flags.Contains("offer"))
            {
                var offer = typeof(MainWindow).GetMethod("OfferUpdate", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
                offer.Invoke(window, [new Release(new(9, 9, 9), false, DateTime.Now, new("", 60 << 20, "", "")), new Version(0, 5, 0)]);
                Settle(window);
            }
            var file = Path.Combine(folder, spec.Replace('@', '_').Replace('+', '_').Replace('=', '-') + ".png");
            window.CaptureRenderedFrame()!.Save(file);
            Console.WriteLine(file);
            window.Close();
        }
        return 0;
    }

    static Func<string[], Pc> Card(string maker)
    {
        var (name, memory) = maker switch { "amd" => ("AMD Radeon RX 7900 XT", 20), "intel" => ("Intel(R) Arc(TM) A770 Graphics", 16), "rtx40" => ("NVIDIA GeForce RTX 4070 Ti", 12), "rtx50" => ("NVIDIA GeForce RTX 5080", 16), _ => ("NVIDIA GeForce RTX 3070 Ti", 8) };
        return _ => new(name, "AMD Ryzen 7 9800X3D 8-Core Processor", memory, 32);
    }

    static bool IsCard(string flag) => flag is "amd" or "nvidia" or "intel" or "rtx40" or "rtx50";

    public static MainWindow Open(int width, int height, params string[] flags)
    {
        // Only a file with a version (this program's own), or without one.
        var exe = Path.Combine(Emulator.Root, "kyty_emulator.exe");
        if (flags.Contains("empty")) File.Delete(exe); else if (flags.Contains("old")) File.WriteAllText(exe, ""); else File.Copy(Environment.ProcessPath!, exe, true);
        if (flags.Contains("patches"))
        {
            var folder = Directory.CreateDirectory(Path.Combine(Emulator.Root, "game_patches")).FullName;
            foreach (var (file, name, at) in new[] { ("fog.json", "Less fog", "100"), ("no_fog.json", "No fog", "100"), ("lock.json", "Render at 1280x720", "D5E33C") }) File.WriteAllText(Path.Combine(folder, file), LogicTests.PatchFile(name, at, "0011"));
        }
        foreach (var folder in new[] { "fsr", "dlss", "streamline" }) if (Directory.Exists(Path.Combine(Emulator.Root, folder)) && flags.Any(IsCard)) Directory.Delete(Path.Combine(Emulator.Root, folder), true);
        if (flags.Contains("game")) LogicTests.PutGame();
        void Library(string file) => File.WriteAllText(Path.Combine(Directory.CreateDirectory(Path.Combine(Emulator.Root, file.StartsWith("sl.") || file.StartsWith("nvngx_dlssg") ? "streamline" : file.StartsWith("nv") ? "dlss" : "fsr")).FullName, file), "");
        if (flags.Contains("fsr") || flags.Contains("loader")) Library("amd_fidelityfx_loader_vk.dll");
        if (flags.Contains("fsr")) Library(Updates.FsrUpscaler);
        if (flags.Contains("dlss")) Library("nvngx_dlss.dll");
        if (flags.Contains("streamline")) foreach (var file in Updates.Streamline) Library(file);
        if (flags.Contains("streamlinepart")) Library(Updates.Streamline[0]);
        if (flags.FirstOrDefault(IsCard) is { } maker) Emulator.PcOf = Card(maker);
        var model = new Model();
        if (!flags.Contains("empty") && !flags.Contains("fresh") && File.Exists(mine)) model.Use(Settings.Parse(File.ReadAllText(mine)));
        if (flags.Contains("patches")) model.S.Patches = ["fog.json", "lock.json"];
        model.Info = model.Emulator.Look(model.S);
        model.Info.Screen = new(2560, 1440);
        if (flags.Contains("amd")) { (model.Info.Screen, model.Info.Hz) = (new(3840, 2160), 240); Logic.Suggest(model.S, model.Info); }
        if (flags.Contains("dlssframes")) model.S.FrameGenMethod = "dlss";
        if (flags.FirstOrDefault(f => f.StartsWith("lang=")) is { } lang) model.S.UiLanguage = lang[5..];
        if (flags.Contains("newer")) (model.Info.GameOk, model.Info.GameVersion) = (true, Logic.NewerVersion);
        if (flags.Contains("pad")) model.Pad = new("DualSense", 82, false, true, true, true);
        if (flags.Contains("running")) model.Game = new(GameKind.Running, DateTime.Now.AddMinutes(-12));
        if (flags.Contains("other")) model.Game = new(GameKind.Other);
        if (flags.Contains("failed")) model.Game = new(GameKind.Failed, Code: 1, Tail: "Invalid input mapping: Cross=Spcae");
        var window = new MainWindow(model, live: false) { Width = width, Height = height };
        window.Show();
        window.Begin();
        return window;
    }

    /// Lets background loading, layout and rendering finish.
    public static void Settle(MainWindow window, int ms = 600)
    {
        for (var end = Environment.TickCount64 + ms; Environment.TickCount64 < end; Thread.Sleep(15)) { Dispatcher.UIThread.RunJobs(); AvaloniaHeadlessPlatform.ForceRenderTimerTick(); }
    }
}
