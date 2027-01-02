using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Threading;

namespace Yotei;

public partial class PlayPage : Page
{
    readonly DispatcherTimer clock = new() { Interval = TimeSpan.FromSeconds(30) };
    public PlayPage() { InitializeComponent(); clock.Tick += (_, _) => Draw(); }
    public override void Shown() { M.PropertyChanged += Follow; clock.Start(); Draw(); }
    public override void Left() { M.PropertyChanged -= Follow; clock.Stop(); }
    // Scale hero type and measure cleanly from 1040x680 up to 2560x1440.
    protected override void OnSizeChanged(SizeChangedEventArgs e)
    {
        base.OnSizeChanged(e);
        var w = e.NewSize.Width;
        var titleSize = w > 1050 ? 106 : w < 640 ? 70 : 84;
        Title1.FontSize = Title2.FontSize = titleSize;
        Title2.Margin = new(-2, -Math.Round(titleSize * 0.27), 0, -Math.Round(titleSize * 0.07));
        PlayBtn.FontSize = w > 1050 ? 28 : w < 640 ? 22 : 25;
        PlayBtn.Padding = w > 1050 ? new(58, 22) : w < 640 ? new(42, 16) : new(48, 18);
    }
    void Follow(object? sender, System.ComponentModel.PropertyChangedEventArgs e) => Draw();

    void Draw()
    {
        var (s, info, game) = (M.S, M.Info, M.Game);
        Setup.IsVisible = !M.Ready;
        Intro.IsVisible = !M.Ready;
        Intro.Text = M.Exe == null ? Tr("play.needBoth") : Tr("play.needGame");
        Summary.IsVisible = M.Ready;
        var native = M.RenderSize == M.OutputSize;
        Scaler.Content = native ? Tr("picture.scale.native") : M.UpscalerName;
        ToolTip.SetTip(Scaler, native ? null : M.UpscalerTip);
        SourceSize.Text = native ? "" : Tr("play.from", M.RenderSize);
        Tracing.Content = s.RayTracing ? Tr("play.tracingOn") : Tr("play.tracingOff");
        Generation.Content = !M.Generates ? Tr("play.framesOff") : M.DlssFrames ? Tr("play.framesDlss", M.Multiplier) : Tr("play.framesOn", s.FrameGenMax);
        InputDevice.Content = M.Pad?.Title ?? Tr("controls.keyboard");
        var hasExe = M.Exe != null;
        ExeOk.IsVisible = hasExe; ExeFind.IsVisible = !hasExe; ExeText.Text = hasExe ? Tr("play.exeHere", M.Exe!.Label) : Tr("play.exeMissing", Emulator.Root);
        GameOk.IsVisible = info.GameOk; GameFind.IsVisible = !info.GameOk; GameText.Text = info.GameOk ? info.GameDir : Tr("play.gameMissing", Emulator.GameFolder);
        ExeFind.Classes.Set("ink", !hasExe); GameOpen.Classes.Set("ink", hasExe);
        StyleStep(ExeStep, ExeStepText, hasExe, "1");
        StyleStep(GameStep, GameStepText, info.GameOk, "2");
        var wrong = info.GameOk && !Logic.Knows(info.PatchVersion) ? Tr("play.otherVersion", info.GameVersion, Logic.GameVersion, Logic.NewerVersion) : M.PatchWarning;
        if (M.Still && Updates.Pending(Emulator.Root)) wrong = Tr("fault.updateCut");
        Wrong.IsVisible = wrong != null;
        Wrong.Text = wrong;

        (Line1.Text, Line2.Text) = !M.Ready ? (Tr(hasExe ? "play.noGame" : "play.incomplete"), Tr("play.looksAgain"))
            : M.Busy ? (Tr("play.starting"), Tr("play.startingNote"))
            : game.Kind == GameKind.Running ? (Tr("play.playingFor", Since(DateTime.Now - game.Since)), Tr("play.playingNote"))
            : game.Kind == GameKind.Other ? (Tr("play.other"), Tr("play.otherNote"))
            : (Tr(s.Backup ? "play.saveCopied" : "play.saveNotCopied"), info.GameVersion == "" ? Tr("play.versionUnknown") : Tr("play.version", info.GameVersion));

        PlayBtn.Classes.Set("playing", game.Kind == GameKind.Running);
        StateDot.IsVisible = M.Busy || game.Kind is GameKind.Running or GameKind.Other;
        StateDot.Fill = M.Busy ? Paint("Ginkgo") : game.Kind == GameKind.Running ? Paint("Good") : Paint("Warn");

        Problem.IsVisible = game.Kind == GameKind.Failed;
        var badKey = game.Tail.Contains("Invalid input mapping");
        var badConfig = game.Tail.Contains(": wrong value for "); // the emulator read config.json and stopped
        ProblemHead.Text = Tr("play.failed", game.Code);
        ProblemText.Text = game.Tail == "" ? Tr("play.failedSilent") : game.Tail;
        ProblemHelp.Text = badKey ? Tr("play.badKey")
            : badConfig ? Tr("play.badConfig")
            : s.Logs ? Tr("play.seeLog", M.Modern ? "_kyty.txt" : "_kyty_launcher.txt") : Tr("play.tryAgain");
        ToKeys.IsVisible = badKey;
        Retry.IsVisible = !badKey && !badConfig && !s.Logs;
    }

    static string Since(TimeSpan t) => t.TotalMinutes < 1 ? Tr("play.moment") : t.TotalHours < 1 ? Tr("play.minutes", (int)t.TotalMinutes) : Tr("play.hours", (int)t.TotalHours, t.Minutes);

    void OnOutput(object? sender, RoutedEventArgs e) => M.Go("picture", "Output");
    void OnScaler(object? sender, RoutedEventArgs e) => M.Go("picture", M.RenderSize == M.OutputSize ? "Scale" : "Upscaler");
    void OnTracing(object? sender, RoutedEventArgs e) => M.Go("picture", "RayTracing");
    void OnFrames(object? sender, RoutedEventArgs e) => M.Go("picture", "FrameGen");
    void OnInput(object? sender, RoutedEventArgs e) => M.Go("controls", M.Pad == null ? "keyboard" : "pad");

    void StyleStep(Border badge, TextBlock label, bool ok, string num)
    {
        badge.Background = Paint(ok ? "GoodBg" : "Sunk");
        label.Foreground = Paint(ok ? "Good" : "Text");
        label.Text = ok ? "✓" : num;
    }
    Avalonia.Media.IBrush? Paint(string key) => this.TryFindResource(key, ActualThemeVariant, out var b) ? b as Avalonia.Media.IBrush : null;

    async void OnPlay(object? sender, RoutedEventArgs e) => await M.Play();
    async void OnRetry(object? sender, RoutedEventArgs e) { M.S.Logs = true; await M.Play(); }
    void OnKeys(object? sender, RoutedEventArgs e) => M.Go("controls", "keyboard");
    async void OnCopy(object? sender, RoutedEventArgs e) => await Clipboards.Put(this, M, Tr("play.code", M.Game.Code) + "\n" + M.Game.Tail);
    async void OnFolder(object? sender, RoutedEventArgs e) => await M.Try(() => { M.Emulator.OpenFolder("emulator"); return Task.CompletedTask; });
    void OnGetExe(object? sender, RoutedEventArgs e) => M.Go("versions");
    async void OnGameFolder(object? sender, RoutedEventArgs e) => await M.Try(() => { M.Emulator.OpenFolder("game"); return Task.CompletedTask; });
    async void OnFindGame(object? sender, RoutedEventArgs e) => await M.Try(() => Folders.Choose(this, M, "gameDir"));
}
