using System.ComponentModel;
using System.Text.RegularExpressions;
using Avalonia.Interactivity;

namespace Yotei;

public partial class PicturePage : Page
{
    public static readonly Choice[] Outputs = Logic.Outputs.Select(o => new Choice(o.Id, o.Name, new Pixels(o.W, o.H).ToString())).ToArray();
    public static readonly Choice[] Scales = Logic.Scales.Select(x => new Choice(x.Id, x.Name)).ToArray();
    public static readonly Choice[] Limits = [new(30, "30"), new(60, "60")];
    public static readonly Choice[] Syncs = [new("Mailbox", "Mailbox"), new("Fifo", "Fifo (V-Sync)"), new("Immediate", "Immediate")];
    public static readonly Choice[] Reflexes = [new("off", "Off"), new("on", "On"), new("boost", "On + Boost")];
    public static readonly Choice[] Generators = [new("fsr", "FSR"), new("dlss", "DLSS")];
    public static readonly Choice[] Multipliers = [new(2, "2x"), new(3, "3x"), new(4, "4x")];
    public static readonly Choice[] Details = Logic.Details.Select(d => new Choice(d.Id, d.Name)).ToArray();
    public static readonly Choice[] Textures = [new(0, "Full"), new(1, "Sharp (standard)"), new(2, "Medium"), new(3, "Soft"), new(4, "Very soft")];

    public PicturePage() => InitializeComponent();
    public override void Shown() { M.PropertyChanged += Follow; Follow(null, null); }
    public override void Left() => M.PropertyChanged -= Follow;

    void Follow(object? sender, PropertyChangedEventArgs? e)
    {
        foreach (var c in Scales) c.Sub = Logic.RenderSize(M.S, (string)c.Value).ToString();
    }

    async void OnGetDlss(object? sender, RoutedEventArgs e) => await M.GetDlss();
    async void OnGetFsr4(object? sender, RoutedEventArgs e) => await M.GetFsr4();
    async void OnGetFsr(object? sender, RoutedEventArgs e) => await M.GetFsr();
    async void OnStreamline(object? sender, RoutedEventArgs e) => await M.Browse(Updates.StreamlinePage);
    async void OnLicence(object? sender, RoutedEventArgs e) { if ((sender as Avalonia.Controls.Control)?.Tag is Kit kit) await M.Browse(kit.Licence); }

    void OnSuggest(object? sender, RoutedEventArgs e)
    {
        var (m, before) = (M, M.S.Copy());
        Logic.Suggest(m.S, m.Info);
        m.Toast(m.S is { Output: "3840x2160", Scale: "twothirds" } && m.UpscalerName == "FSR 4" ? "Set as it was tested on an RX 7900 XT." : "Set from your card and screen. An estimate, not a test.", "Undo", () => { m.Use(before); m.Save(); });
    }
}

public sealed partial class Model
{
    public string PcLine
    {
        get
        {
            var (pc, parts) = (Info.Pc, new List<string>());
            if (pc.Gpu != "") parts.Add(pc.Gpu + (pc.Vram > 0 ? $" with {pc.Vram}\u00a0GB" : ""));
            if (pc.Cpu != "") parts.Add(Regex.Replace(pc.Cpu, @"\s+\d+-Core Processor.*|\s+CPU @.*", "", RegexOptions.IgnoreCase));
            if (pc.Ram > 0) parts.Add($"{pc.Ram}\u00a0GB\u00a0memory");
            parts.Add($"{Info.Screen}\u00a0screen");
            return string.Join(", ", parts);
        }
    }
    public string OutputHelp => "What you see on the screen. " + (Info.Screen == OutputSize ? "The same as your screen." : $"Your screen is {Info.Screen}.");
    public string? ScaleWarn => !AllPatches ? VersionWarn : Info.PatchVersion != Logic.GameVersion ? $"Nobody has tested the sizes with version {Info.GameVersion} of the game yet."
        : Logic.IsTested(S) ? null : "Nobody has tested this combination yet.";
    public bool AllPatches => Logic.Knows(Info.PatchVersion);
    public string? VersionWarn => AllPatches ? null : $"Not possible with version {Info.GameVersion} of the game.";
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
    public string? UpscalerWarn => AsksDlss ? "DLSS is not here yet, so FSR 3 is used." : AsksFsr4 ? "FSR 4 is not here yet, so FSR 3 is used." : null;
    public string UpscalerHelp => AsksDlss ? "Needs an NVIDIA RTX card. Comes from NVIDIA, under NVIDIA's licence." : AsksFsr4 ? "Needs an AMD card. Comes from AMD, under AMD's licence."
        : (Upscalers.Contains(Dlss) ? "DLSS needs an NVIDIA RTX card. " : Upscalers.Contains(Fsr4) ? "FSR 4 needs an AMD card. " : "") + "FSR 3 is the game's own and runs on every card.";
    /// It needs sparse memory, which the emulator leaves off there: AMD's driver loses the card with it.
    public string? TextureWarn => Logic.IsAmd(Info) ? "Has no effect on AMD cards yet." : null;
    public string? FrameGenWarn => HasGenerator ? null : "Its files from AMD are not here yet.";
    public string FrameGenHelp => HasGenerator ? "Puts calculated frames between real ones. Looks smoother, but input reacts half a frame later." : "Puts calculated frames between real ones. Comes from AMD, under AMD's licence.";

    public bool PicksGenerator => OffersDlssFrames && Info.StreamlineLacks == null;
    public bool PicksMultiplier => DlssFrames && Logic.MostFrames(Info) > 2;
    public string? GeneratorWarn => PicksGenerator ? null : Info.StreamlineDir != "" ? $"{Info.StreamlineLacks} is missing in {Info.StreamlineDir}, so FSR is used."
        : S.FrameGenMethod == "dlss" ? "NVIDIA's files are not here, so FSR is used." : null;
    public string GeneratorHelp => PicksGenerator ? "FSR runs on every card. DLSS is NVIDIA's, and nobody has tested it here yet. It needs \"Hardware-accelerated GPU scheduling\" turned on in Windows, and where it cannot start, FSR is used."
        : $"Your card can also do it with DLSS. For that, get {Updates.StreamlineZip} from NVIDIA. Its folder bin\\x64 has {string.Join(", ", Updates.Streamline[..^1])} and {Updates.Streamline[^1]}. They belong into\n{Path.Combine(Emulator.Root, "streamline")}";
    public string? SyncWarn => S.PresentMode == "Fifo" && Generates && DlssFrames ? "DLSS frame generation cannot wait for the screen, so Immediate is used." : null;

    // What really runs is shown. The player's own choice stays saved for the day the files are there.
    public string RealUpscaler
    {
        get => Logic.RunningUpscaler(S, Info) is var runs && runs == "fsr4" && !HasFsrUpscaler ? "game" : runs;
        set { if (Upscalers.Any(u => Equals(u.Value, value))) S.Upscaler = value; }
    }
    public string RealGenerator { get => DlssFrames ? "dlss" : "fsr"; set { if (PicksGenerator) S.FrameGenMethod = value; } }
    public bool Even { get => S.MaxFps > 0; set { if (value) Logic.KeepEven(S, Info.Hz); else Logic.DropEven(S); } }
    public string EvenHelp => Even ? $"Shows at most {S.MaxFps} frames per second, evenly spaced. Turn it off for more, but uneven ones." : "Fewer frames, but evenly spaced. Moves more calmly.";
    public string ReflexHelp => (S.Reflex == "boost" ? "Also keeps the card's clocks up, which takes more power. " : "Less delay between the controller and the picture where the card is the limit. ") + "Nobody has measured it in this game yet.";
    public bool RealFrameGen { get => Generates; set { if (HasGenerator) S.FrameGen = value; } }

    // ---- the stage ----
    bool Native => RenderSize == OutputSize;
    public string DrawnHead => Native ? "Every pixel is drawn" : $"{100.0 * RenderSize.W * RenderSize.H / (OutputSize.W * OutputSize.H):0}\u00a0% of the pixels are drawn";
    public string DrawnText => Native ? "The sharpest and the slowest choice." : $"{UpscalerName} works out the rest.";
    public double MadeShare => !Generates ? 0 : DlssFrames ? Multiplier - 1 : S.FrameGenMax / 100;
    public string FramesText => Generates && DlssFrames ? $"40 real frames become {40 * Multiplier} on the screen." : Generates ? $"40 real frames can become up to {Math.Floor(40 + 0.4 * S.FrameGenMax)} on the screen." : "Only real frames.";
    public string FramesNote => Generates ? "White frames are real, striped ones are generated." : HasGenerator ? "Turn on frame generation for smoother motion." : "Generated ones need the FidelityFX files.";
}
