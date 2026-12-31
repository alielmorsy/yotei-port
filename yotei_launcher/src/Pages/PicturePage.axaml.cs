using System.ComponentModel;
using System.Text.RegularExpressions;
using Avalonia.Interactivity;

namespace Yotei;

public partial class PicturePage : Page
{
    public static readonly Choice[] Outputs = Logic.Outputs.Select(o => new Choice(o.Id, o.Name, new Pixels(o.W, o.H).ToString())).ToArray();
    public static Choice[] Scales => Logic.Scales.Select(x => new Choice(x.Id, x.Name)).ToArray();
    public static readonly Choice[] Limits = [new(30, "30"), new(60, "60")];
    public static Choice[] Syncs => [new("Mailbox", "Mailbox"), new("Fifo", Tr("picture.fifo")), new("Immediate", "Immediate")];
    public static Choice[] Details => Logic.Details.Select(d => new Choice(d.Id, d.Title)).ToArray();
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
    async void OnLicence(object? sender, RoutedEventArgs e) { if ((sender as Avalonia.Controls.Control)?.Tag is Kit kit) await M.Browse(kit.Licence); }

    void OnSuggest(object? sender, RoutedEventArgs e)
    {
        var (m, before) = (M, M.S.Copy());
        Logic.Suggest(m.S, m.Info);
        m.Toast(m.S is { Output: "3840x2160", Scale: "twothirds" } && m.UpscalerName == "FSR 4" ? "Set as it was tested on an RX 7900 XT." : Tr("picture.suggested"), Tr("message.undo"), () => { m.Use(before); m.Save(); });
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
    public string? UpscalerWarn => AsksDlss ? Tr("picture.noDlss") : AsksFsr4 ? "FSR 4 is not here yet, so FSR 3 is used." : null;
    public string UpscalerHelp => AsksDlss ? Tr("picture.dlssGet") : AsksFsr4 ? "Needs an AMD card. Comes from AMD, under AMD's licence."
        : Upscalers.Contains(Dlss) ? Tr("picture.dlssHelp") : Upscalers.Contains(Fsr4) ? "FSR 4 needs an AMD card. FSR 3 is the game's own and runs on every card." : "FSR 3 is the game's own and runs on every card.";
    /// It needs sparse memory, which the emulator leaves off there: AMD's driver loses the card with it.
    public string? TextureWarn => Logic.IsAmd(Info) ? "Has no effect on AMD cards yet." : null;
    public string? FrameGenWarn => HasFsr ? null : Tr("picture.noFsr");
    public string FrameGenHelp => HasFsr ? Tr("picture.framesHelp") : Tr("picture.framesGet");

    // What really runs is shown. The player's own choice stays saved for the day the files are there.
    public string RealUpscaler
    {
        get => Logic.RunningUpscaler(S, Info) is var runs && runs == "fsr4" && !HasFsrUpscaler ? "game" : runs;
        set { if (Upscalers.Any(u => Equals(u.Value, value))) S.Upscaler = value; }
    }
    public bool Even { get => S.MaxFps > 0; set { if (value) Logic.KeepEven(S, Info.Hz); else Logic.DropEven(S); } }
    public string EvenHelp => Even ? $"Shows at most {S.MaxFps} frames per second, evenly spaced. Turn it off for more, but uneven ones." : "Fewer frames, but evenly spaced. Moves more calmly.";
    public bool RealFrameGen { get => Generates; set { if (HasFsr) S.FrameGen = value; } }

    // ---- the stage ----
    bool Native => RenderSize == OutputSize;
    public string DrawnHead => Native ? Tr("picture.drawnAll") : Tr("picture.drawn", 100.0 * RenderSize.W * RenderSize.H / (OutputSize.W * OutputSize.H));
    public string DrawnText => Native ? Tr("picture.drawnAllNote") : Tr("picture.drawnNote", UpscalerName);
    public double MadeShare => Generates ? S.FrameGenMax / 100 : 0;
    public string FramesText => Generates ? Tr("picture.framesUpTo", Math.Floor(40 + 0.4 * S.FrameGenMax)) : Tr("picture.framesReal");
    public string FramesNote => Generates ? Tr("picture.framesLegend") : HasFsr ? Tr("picture.framesTurnOn") : Tr("picture.framesNeedFiles");
}
