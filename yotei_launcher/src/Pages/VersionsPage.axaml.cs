using System.ComponentModel;
using Avalonia.Collections;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Threading;

namespace Yotei;

/// One line of the drawing of the folder. Changes: an update replaces it.
public sealed record FolderLine(string Name, string What, bool Changes);

public partial class VersionsPage : Page
{
    public static FolderLine[] Folder =>
    [
        new("YoteiLauncher.exe", Tr("versions.folder.launcher"), true), new("kyty_emulator.exe", Tr("versions.folder.emulator"), true), new("assets, fsr", Tr("versions.folder.files"), true), new("game_patches", Tr("versions.folder.patches"), true),
        new("game", Tr("versions.folder.game"), false), new("dlss, streamline", Tr("versions.folder.dlss"), false), new("_SaveData", Tr("versions.folder.saves"), false), new("_PipelineCache", Tr("versions.folder.shaders"), false), new("config.json", Tr("versions.folder.settings"), false),
    ];
    readonly AvaloniaList<VersionLine> lines = [];
    bool working;

    public VersionsPage() { InitializeComponent(); List.ItemsSource = lines; }
    public override void Shown() { M.PropertyChanged += Follow; Follow(null, null); }
    public override void Left() => M.PropertyChanged -= Follow;

    /// Lines that stay are not made anew, so the focus stays too.
    void Follow(object? sender, PropertyChangedEventArgs? e)
    {
        var next = M.VersionLines;
        for (var i = 0; i < next.Length; i++) if (i >= lines.Count) lines.Add(next[i]); else if (lines[i] != next[i]) lines[i] = next[i];
        while (lines.Count > next.Length) lines.RemoveAt(lines.Count - 1);
        List.IsVisible = next.Length > 0;
        // The buttons further down start something that shows at the top.
        if (M.HasJob && !working) Dispatcher.UIThread.Post(() => Working.BringIntoView(), DispatcherPriority.Loaded);
        working = M.HasJob;
    }

    async void OnCheck(object? sender, RoutedEventArgs e) => await M.Check();
    void OnStop(object? sender, RoutedEventArgs e) => M.StopJob();
    void OnRestart(object? sender, RoutedEventArgs e) => M.Restart();
    async void OnDlss(object? sender, RoutedEventArgs e) => await M.FetchDlss();
    async void OnFsr(object? sender, RoutedEventArgs e) => await M.FetchFsr();
    async void OnStreamline(object? sender, RoutedEventArgs e) => await M.FetchStreamline();
    async void OnStreamlineLicence(object? sender, RoutedEventArgs e) => await M.Browse(Updates.StreamlineLicence);
    async void OnPatches(object? sender, RoutedEventArgs e) => await M.FetchPatches();
    async void OnLine(object? sender, RoutedEventArgs e)
    {
        if ((sender as Control)?.DataContext is not VersionLine line) return;
        if (line.Exe is { } exe) M.S.EmulatorExe = exe;
        else if (line.Release is { } release) await M.Install(release);
    }
    async void OnNotes(object? sender, RoutedEventArgs e) { if ((sender as Control)?.DataContext is VersionLine { Release: { } r }) await M.Browse(r.Notes); }
    async void OnLicence(object? sender, RoutedEventArgs e) { if ((sender as Control)?.Tag is Kit kit) await M.Browse(kit.Licence); }
    async void OnFolder(object? sender, RoutedEventArgs e) => await M.Try(() => { M.Emulator.OpenFolder("root"); return Task.CompletedTask; });
}
