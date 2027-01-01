using System.ComponentModel;
using System.Text.RegularExpressions;
using Avalonia.Interactivity;

namespace Yotei;

public partial class PicturePage : Page
{
    public static Choice[] Outputs => Logic.Outputs.Select(o => new Choice(o.Id, o.Id == Logic.Ultrawide ? Tr("picture.ultrawide") : o.Name, new Pixels(o.W, o.H).ToString())).ToArray();
    public static Choice[] Scales => Logic.Scales.Select(x => new Choice(x.Id, x.Name)).ToArray();
    public static readonly Choice[] Limits = [new(30, "30"), new(60, "60")];
    public static Choice[] Syncs => [new("Mailbox", "Mailbox"), new("Fifo", Tr("picture.fifo")), new("Immediate", "Immediate")];
    public static Choice[] Reflexes => [new("off", Tr("system.off")), new("on", Tr("picture.reflexOn")), new("boost", Tr("picture.reflexBoost"))];
    public static readonly Choice[] Generators = [new("fsr", "FSR"), new("dlss", "DLSS")];
    public static readonly Choice[] Multipliers = [new(2, "2x"), new(3, "3x"), new(4, "4x")];
    public static Choice[] Details => Logic.Details.Select(d => new Choice(d.Id, d.Title)).ToArray();
    public static Choice[] EffectsChoices => [new(false, Tr("picture.effects.full")), new(true, Tr("picture.effects.adaptive"))];
    public static Choice[] Textures => Enumerable.Range(0, 5).Select(i => new Choice(i, Tr($"picture.textures.{i}"))).ToArray();

    public PicturePage() => InitializeComponent();
    public override void Shown() { M.PropertyChanged += Follow; Follow(null, null); }
    public override void Left() => M.PropertyChanged -= Follow;

    void Follow(object? sender, PropertyChangedEventArgs? e)
    {
        foreach (Choice c in ScaleList.ItemsSource!) c.Sub = Logic.RenderSize(M.S, (string)c.Value).ToString();
    }

    async void OnGetDlss(object? sender, RoutedEventArgs e) => await M.GetDlss();
    async void OnGetFsr4(object? sender, RoutedEventArgs e) => await M.GetFsr4();
    async void OnGetFsr(object? sender, RoutedEventArgs e) => await M.GetFsr();
    async void OnGetStreamline(object? sender, RoutedEventArgs e) => await M.GetStreamline();
    void OnStopDownload(object? sender, RoutedEventArgs e) => M.StopJob();
    async void OnStreamlineLicence(object? sender, RoutedEventArgs e) => await M.Browse(Updates.StreamlineLicence);
    async void OnLicence(object? sender, RoutedEventArgs e) { if ((sender as Avalonia.Controls.Control)?.Tag is Kit kit) await M.Browse(kit.Licence); }

    void OnPreset(object? sender, RoutedEventArgs e)
    {
        if (!M.AllPatches || sender is not Avalonia.Controls.Button { Tag: string scale }) return;
        var (model, before) = (M, M.S);
        var next = before.Copy();
        next.Scale = scale;
        next.Detail = scale == "performance" ? "reduced" : "full";
        next.GpuTrueCardTimes = scale != "native";
        model.Use(next);
        model.Save();
        model.Toast(Tr("picture.preset.applied"), Tr("message.undo"), () => { model.Use(before); model.Save(); });
    }

    void OnSuggest(object? sender, RoutedEventArgs e)
    {
        var (m, before) = (M, M.S.Copy());
        Logic.Suggest(m.S, m.Info);
        m.Toast(Tr(m.S is { Output: "3840x2160", Scale: "twothirds" } && m.UpscalerName == "FSR 4" ? "picture.suggestedAmd" : "picture.suggested"), Tr("message.undo"), () => { m.Use(before); m.Save(); });
    }
}

public sealed partial class Model
{
    public string PcLine
    {
        get
        {
            var (pc, parts) = (Info.Pc, new List<string>());
            if (pc.Gpu != "") parts.Add(pc.Vram > 0 ? Tr("picture.card", pc.Gpu, pc.Vram) : pc.Gpu);
            if (pc.Cpu != "") parts.Add(Regex.Replace(pc.Cpu, @"\s+\d+-Core Processor.*|\s+CPU @.*", "", RegexOptions.IgnoreCase));
            if (pc.Ram > 0) parts.Add(Tr("picture.memory", pc.Ram));
            parts.Add(Tr("picture.screen", Info.Screen));
            return string.Join(Tr("list.comma"), parts);
        }
    }
    public string OutputHelp => Info.Screen == OutputSize ? Tr("picture.sameAsScreen") : Tr("picture.otherThanScreen", Info.Screen);
    public string? ScaleWarn => !AllPatches ? VersionWarn : Info.PatchVersion != Logic.GameVersion ? Tr("picture.sizesUntested", Info.GameVersion)
        : Logic.IsTested(S) ? null : Tr("picture.untested");
    public bool AllPatches => Logic.Knows(Info.PatchVersion);
    public string? VersionWarn => AllPatches ? null : Tr("picture.impossible", Info.GameVersion);
    static readonly Choice Dlss = new("dlss", "DLSS"), Fsr4 = new("fsr4", "FSR 4"), Fsr31 = new("fsr4", "FSR 3.1"), Fsr3 = new("game", "FSR 3");
    static readonly Choice[] ForNvidia = [Dlss, Fsr3], ForAmd = [Fsr4, Fsr3], ByHand = [Fsr31, Fsr3], ByHandToo = [Dlss, Fsr31, Fsr3], Nothing = [];
    /// What this card can run with the files that are here; empty when there is nothing to choose. FSR 3.1 only for who wrote it into config.json.
    public Choice[] Upscalers
    {
        get
        {
            var (dlss, hand) = (Logic.IsNvidia(Info) && HasDlss, HasFsrUpscaler && S.FsrModel == "fsr3");
            return hand ? dlss ? ByHandToo : ByHand : dlss ? ForNvidia : HasFsrUpscaler && Logic.IsAmd(Info) ? ForAmd : Nothing;
        }
    }
    public bool PicksUpscaler => Upscalers.Length > 0;
    public bool AsksDlss => !PicksUpscaler && Logic.IsNvidia(Info);
    public bool AsksFsr4 => !Info.FsrUpscales && Logic.IsAmd(Info);
    public bool OneUpscaler => !PicksUpscaler && !AsksDlss && !AsksFsr4;
    public string? UpscalerWarn => AsksDlss ? Tr("picture.noDlss") : AsksFsr4 ? Tr("picture.noFsr4") : null;
    public string UpscalerHelp => AsksDlss ? Tr("picture.dlssGet") : AsksFsr4 ? Tr("picture.fsr4Get")
        : Upscalers.Contains(Dlss) ? Tr("picture.dlssHelp") : Upscalers.Contains(Fsr4) ? Tr("picture.fsr4Help") : Tr("picture.gameHelp");
    /// It needs sparse memory, which the emulator leaves off there: AMD's driver loses the card with it.
    public string? TextureWarn => Logic.IsAmd(Info) ? Tr("picture.textureAmd") : null;
    public string? FrameGenWarn => HasGenerator ? null : Tr("picture.noFsr");
    public string FrameGenHelp => HasGenerator ? Tr("picture.framesHelp") : Tr("picture.framesGet");

    public bool PicksGenerator => OffersDlssFrames && Info.StreamlineLacks == null;
    public bool PicksMultiplier => DlssFrames && Logic.MostFrames(Info) > 2;
    public string? GeneratorWarn => PicksGenerator ? null : Info.StreamlineDir != "" ? Tr("picture.streamlineLacks", Info.StreamlineLacks, Info.StreamlineDir)
        : S.FrameGenMethod == "dlss" ? Tr("picture.streamlineGone") : null;
    public string GeneratorHelp => PicksGenerator ? Tr("picture.generatorHelp")
        : Tr("picture.generatorGet");
    public string? SyncWarn => S.PresentMode == "Fifo" && Generates && DlssFrames ? Tr("picture.syncDlss") : null;

    // What really runs is shown. The player's own choice stays saved for the day the files are there.
    public string RealUpscaler
    {
        get => Logic.RunningUpscaler(S, Info) is var runs && runs == "fsr4" && !HasFsrUpscaler ? "game" : runs;
        set { if (Upscalers.Any(u => Equals(u.Value, value))) S.Upscaler = value; }
    }
    public string RealGenerator { get => DlssFrames ? "dlss" : "fsr"; set { if (PicksGenerator) S.FrameGenMethod = value; } }
    public bool Even { get => S.MaxFps > 0; set { if (value) Logic.KeepEven(S, Info.Hz); else Logic.DropEven(S); } }
    public string EvenHelp => Even ? Tr("picture.evenOn", S.MaxFps) : Tr("picture.evenOff");
    public string ReflexHelp => Tr(S.Reflex == "boost" ? "picture.reflexHelpBoost" : "picture.reflexHelp");
    public bool RealFrameGen { get => Generates; set { if (HasGenerator) S.FrameGen = value; } }

    // ---- the stage ----
    bool Native => RenderSize == OutputSize;
    public string DrawnHead => Native ? Tr("picture.drawnAll") : Tr("picture.drawn", 100.0 * RenderSize.W * RenderSize.H / (OutputSize.W * OutputSize.H));
    public string DrawnText => Native ? Tr("picture.drawnAllNote") : Tr("picture.drawnNote", UpscalerName);
    public double MadeShare => !Generates ? 0 : DlssFrames ? Multiplier - 1 : S.FrameGenMax / 100;
    public string FramesText => Generates && DlssFrames ? Tr("picture.framesBecome", 40 * Multiplier) : Generates ? Tr("picture.framesUpTo", Math.Floor(40 + 0.4 * S.FrameGenMax)) : Tr("picture.framesReal");
    public string FramesNote => Generates ? Tr("picture.framesLegend") : HasGenerator ? Tr("picture.framesTurnOn") : Tr("picture.framesNeedFiles");
}
