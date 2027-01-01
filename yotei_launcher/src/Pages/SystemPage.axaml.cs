using System.ComponentModel;
using System.Text.Json.Nodes;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Controls.Documents;
using Avalonia.Input.Platform;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Threading;

namespace Yotei;

public partial class SystemPage : Page
{
    /// "" follows Windows. Every language is listed by its own name.
    public static Choice[] OwnLanguages => [new("", Tr("system.sameAsWindows")), .. Localization.Locales.Select(l => new Choice(l, Localization.NameOf(l)))];
    public static Choice[] Holds => [new("auto", Tr("system.holdAuto")), new("always", Tr("system.holdAlways")), new("never", Tr("system.holdNever"))];
    public static Choice[] Guards => [new(0, Tr("system.off")), new(1, Tr("system.guardMotion")), new(2, Tr("system.guardAll"))];
    public static Choice[] Emitters => [new(0, Tr("system.off")), new(1, Tr("system.emittersProven")), new(3, Tr("system.emittersAll"))];
    public static Choice[] Outputs => [new("TV", Tr("system.audio.tv")), new("Headphones", Tr("system.audio.headphones")), new("SoundBar", Tr("system.audio.soundBar")), new("AVReceiver", Tr("system.audio.receiver"))];
    public static Choice[] Languages => Localization.ConsoleLanguages.Select(l => new Choice(l.Id, Tr("system.console." + l.Locale))).ToArray();
    public static Choice[] PushModes => [new("off", Tr("system.off")), new("incremental", Tr("system.pushIncremental")), new("verify", Tr("system.pushVerify"))];
    public static readonly Choice[] PipeSizes = Enumerable.Range(0, 11).Select(i => new Choice((double)(1 << i), $"{1 << i} MiB")).ToArray();
    Info? known;
    string[] lines = [];
    readonly Dictionary<string, (Row Row, CheckBox Box)> patches = [];

    public SystemPage() => InitializeComponent();
    async void OnDiscord(object? sender, RoutedEventArgs e) => await M.Browse("https://discord.gg/YFV6MTaXEX");
    public override void Shown()
    {
        // A saved number above this PC's own must not be cut down just by looking at it.
        Threads.Maximum = Math.Max(Math.Max(1, M.Info.Threads - 1), M.S.ShaderThreads);
        M.PropertyChanged += Follow;
        Follow(null, null);
    }
    public override void Left() => M.PropertyChanged -= Follow;

    void Follow(object? sender, PropertyChangedEventArgs? e)
    {
        if (known != M.Info)
        {
            known = M.Info;
            Versions.ItemsSource = known.Exes.Select(x => new Choice(x.Name, x.Label)).Prepend(new("", Tr("system.newest"))).ToArray();
            Cards.ItemsSource = known.Gpus.Select((name, i) => new Choice(i, $"{i}: {name}")).Prepend(new(-1, Tr("system.automatic"))).ToArray();
            MakePatches(known.Patches.Where(p => !p.Picture).ToArray());
        }
        var refused = M.Refused;
        foreach (var (file, (row, box)) in patches)
        {
            row.Warn = refused.GetValueOrDefault(file);
            row.Usable = row.Warn == null || M.S.Patches.Contains(file); // one that stopped fitting can still be switched off
            box.IsChecked = M.S.Patches.Contains(file);
        }
        ShowCommand();
    }

    /// Made anew only when the files changed, so a switch keeps the focus.
    void MakePatches(GamePatch[] files)
    {
        if (PatchRows.Children.Count > 0 && files.Select(p => p.File + p.Title + p.Text).SequenceEqual(patches.Select(p => p.Key + p.Value.Row.Title + p.Value.Row.Help))) return;
        PatchRows.Children.Clear();
        patches.Clear();
        foreach (var p in files)
        {
            var box = new CheckBox();
            box.Click += (_, _) => M.S.Patches = box.IsChecked == true ? [.. M.S.Patches, p.File] : M.S.Patches.Where(f => f != p.File).ToArray();
            patches[p.File] = (new Row { Title = p.Title, Help = p.Text, Content = box }, box);
            AutomationProperties.SetName(box, p.Title);
            PatchRows.Children.Add(patches[p.File].Row);
        }
        if (files.Length == 0) PatchRows.Children.Add(new Row { Title = Tr("system.noPatches"), Help = Tr("system.noPatchesHelp") });
        PatchRows.Children[^1].Classes.Add("last");
    }

    /// Lines that were not there before are marked and scrolled into view.
    void ShowCommand()
    {
        var next = M.CommandText.Split('\n');
        if (next.SequenceEqual(lines)) return;
        var before = lines;
        lines = next;
        var (inlines, at, mark) = (new InlineCollection(), 0, -1);
        foreach (var line in next)
        {
            var run = new Run(line);
            if (before.Length > 0 && line != "" && !before.Contains(line))
            {
                run.Background = Paint("Ginkgo");
                run.Foreground = Paint("Ink");
                if (mark < 0) mark = at;
            }
            if (at > 0) inlines.Add(new Run("\n"));
            inlines.Add(run);
            at += line.Length + 1;
        }
        Command.Inlines = inlines;
        if (mark >= 0) Dispatcher.UIThread.Post(() =>
        {
            if (lines == next) Scroller.Offset = new(0, Command.TextLayout.HitTestTextPosition(mark).Top + Command.Padding.Top - Scroller.Viewport.Height / 2);
        }, DispatcherPriority.Loaded);
    }
    IBrush? Paint(string name) => this.TryFindResource(name, out var brush) ? brush as IBrush : null;

    async void OnChoose(object? sender, RoutedEventArgs e) { var m = M; await m.Try(() => Folders.Choose(this, m, (string)((Button)sender!).Tag!)); }
    void OnAutomatic(object? sender, RoutedEventArgs e)
    {
        switch ((string)((Button)sender!).Tag!) { case "gameDir": M.S.GameDir = ""; break; case "updateDir": M.S.UpdateDir = ""; break; case "dlssDir": M.S.DlssDir = ""; break; case "streamlineDir": M.S.StreamlineDir = ""; break; default: M.S.FsrDir = ""; break; }
        _ = M.Try(M.Look);
    }
    async void OnFolder(object? sender, RoutedEventArgs e) => await M.Try(() => { M.Emulator.OpenFolder("emulator"); return Task.CompletedTask; });
    void OnPauseReset(object? sender, RoutedEventArgs e)
    {
        var (m, before) = (M, M.S.Copy());
        m.StandardPause();
        m.Toast(Tr("message.standard"), Tr("message.undo"), () => { m.Use(before); m.Save(); });
    }
    void OnAdvanced(object? sender, RoutedEventArgs e)
    {
        AdvancedValues.IsVisible = !AdvancedValues.IsVisible;
        AdvancedButton.Content = AdvancedValues.IsVisible ? Tr("system.hide") : Tr("system.show");
    }
    void OnAdvancedReset(object? sender, RoutedEventArgs e)
    {
        var (m, before) = (M, M.S.Copy());
        m.StandardAdvanced();
        m.Toast(Tr("message.standard"), Tr("message.undo"), () => { m.Use(before); m.Save(); });
    }
    void OnGpuBackend(object? sender, RoutedEventArgs e)
    {
        GpuBackendValues.IsVisible = !GpuBackendValues.IsVisible;
        GpuBackendButton.Content = Tr(GpuBackendValues.IsVisible ? "system.hide" : "system.show");
    }
    void OnGpuBackendReset(object? sender, RoutedEventArgs e)
    {
        var (m, before) = (M, M.S.Copy());
        m.StandardGpuBackend();
        m.Toast(Tr("message.standard"), Tr("message.undo"), () => { m.Use(before); m.Save(); });
    }
    async void OnCopy(object? sender, RoutedEventArgs e) => await Clipboards.Put(this, M, M.CommandText);
}

public sealed partial class Model
{
    static string NotFound => Tr("system.notFound");
    public string EmulatorPlace => Tr("system.place", Emulator.Root);
    public string? EmulatorMissing => Exe != null ? null : Tr("system.noEmulator");
    public string VersionHelp => Tr("system.versionHelp", Emulator.LauncherVersion);
    public string GamePlace => Info.GameOk ? Info.GameDir : S.GameDir != "" ? Emulator.Full(S.GameDir) : Tr("system.gameBelongs", Emulator.GameFolder);
    public string? GameMissing => Info.GameOk ? null : NotFound;
    public string UpdatePlace => S.UpdateDir == "" ? Tr("system.updateHelp")
        : Emulator.Full(S.UpdateDir) + (Info.UpdateDir != "" && Info.GameVersion != "" ? "\n" + Tr("system.updateVersion", Info.GameVersion) : "");
    public string? UpdateMissing => S.UpdateDir == "" || Info.UpdateDir != "" ? null : Directory.Exists(Emulator.Full(S.UpdateDir)) ? Tr("system.updateOther") : NotFound;
    public string DlssPlace => Place(Tr("system.dlssFiles"), "dlss", S.DlssDir, Info.DlssDir);
    public string? DlssMissing => HasDlss ? null : NotFound;
    public string FsrPlace => Place(Tr("system.fsrFiles"), "fsr", S.FsrDir, Info.FsrDir);
    public string StreamlinePlace => Info.StreamlineDir != "" ? Tr("system.streamlineFound", Info.StreamlineDir) : S.StreamlineDir != "" ? Emulator.Full(S.StreamlineDir)
        : Tr("system.streamlineBelongs", Path.Combine(Emulator.Root, "streamline"));
    public string? StreamlineMissing => Info.StreamlineDir != "" && Info.StreamlineLacks is { } file ? Tr("system.fileMissing", file) : S.StreamlineDir != "" && Info.StreamlineDir == "" ? NotFound : null;
    static string Place(string what, string folder, string chosen, string found) => chosen != "" ? Tr("system.filesChosen", what, Emulator.Full(chosen))
        : found != "" ? Tr("system.filesFound", what, found) : Tr("system.filesMissing", Path.Combine(Emulator.Root, folder));
    public string? FsrMissing => HasFsr ? null : NotFound;
    public string ThreadsHelp => Tr("system.threads", Info.Threads);
    public string CommandName => Modern ? "config.json" : Tr("system.command");
    public string CommandHelp => Tr(Modern ? "system.commandNew" : "system.commandOld");

    // ---- the automatic pause ----
    public bool HoldsForBig => S.Compile == "auto";
    static readonly Settings Standard = new();
    public bool PauseChanged => (S.WaitWords, S.DrawWords, S.SumWords, S.LeaveOutDraws, S.SkipNonPausing) != (Standard.WaitWords, Standard.DrawWords, Standard.SumWords, Standard.LeaveOutDraws, Standard.SkipNonPausing);
    public string PauseTitle => PauseChanged ? Tr("system.pauseChanged") : Tr("system.pauseStandard");
    public void StandardPause() => (S.WaitWords, S.DrawWords, S.SumWords, S.LeaveOutDraws, S.SkipNonPausing) = (Standard.WaitWords, Standard.DrawWords, Standard.SumWords, Standard.LeaveOutDraws, Standard.SkipNonPausing);

    // ---- the advanced settings ----
    public bool AdvancedChanged => Differs(Settings.Advanced);
    public string AdvancedTitle => AdvancedChanged ? Tr("system.advancedChanged") : Tr("system.advancedStandard");
    public void StandardAdvanced() => Standardize(Settings.Advanced);
    public bool GpuBackendChanged => Differs(Settings.GpuBackend);
    public string GpuBackendTitle => GpuBackendChanged ? Tr("system.gpuBackendChanged") : Tr("system.gpuBackendStandard");
    public void StandardGpuBackend() => Standardize(Settings.GpuBackend);
    bool Differs(string[] keys) { var (now, standard) = (S.ToNode(), Standard.ToNode()); return keys.Any(k => !JsonNode.DeepEquals(now[k], standard[k])); }
    void Standardize(string[] keys)
    {
        var (now, standard) = (S.ToNode(), Standard.ToNode());
        foreach (var key in keys) now[key] = standard[key]!.DeepClone();
        Use(Settings.Parse(now));
        Save();
    }

    // ---- extra game patches ----
    /// File name and the reason for every one that cannot be used now.
    public Dictionary<string, string> Refused => Patches.Combine(S, Info.Patches, Info.PatchVersion).Refused;
    /// Those the player wants and does not get.
    public string? PatchWarning
    {
        get
        {
            var refused = Refused;
            var lost = Info.Patches.Where(p => !p.Picture && S.Patches.Contains(p.File) && refused.ContainsKey(p.File)).Select(p => $"“{p.Title}”").ToArray();
            return lost.Length == 0 ? null : Tr("play.patchesLeftOut", string.Join(Tr("list.and"), lost));
        }
    }
    /// Also when a card is set that is gone, so that it can be changed back.
    public bool AskForGpu => Info.Gpus.Length > 1 || S.Gpu >= 0;
}
