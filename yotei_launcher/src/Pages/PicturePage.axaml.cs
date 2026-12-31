using System.ComponentModel;
using System.Text.RegularExpressions;
using Avalonia.Interactivity;

namespace Yotei;

public partial class PicturePage : Page
{
    public static readonly Choice[] Outputs = Logic.Outputs.Select(o => new Choice(o.Id, o.Name, new Pixels(o.W, o.H).ToString())).ToArray();
    public static Choice[] Scales => Logic.Scales.Select(x => new Choice(x.Id, x.Name)).ToArray();
    public static readonly Choice[] Upscalers = [new("dlss", "DLSS"), new("game", "FSR 3")];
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
    async void OnGetFsr(object? sender, RoutedEventArgs e) => await M.GetFsr();
    async void OnLicence(object? sender, RoutedEventArgs e) { if ((sender as Avalonia.Controls.Control)?.Tag is Kit kit) await M.Browse(kit.Licence); }

    void OnSuggest(object? sender, RoutedEventArgs e)
    {
        var (m, before) = (M, M.S.Copy());
        Logic.Suggest(m.S, m.Info);
        m.Toast(Tr("picture.suggested"), Tr("message.undo"), () => { m.Use(before); m.Save(); });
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
    public string? UpscalerWarn => HasDlss ? null : Tr("picture.noDlss");
    public string UpscalerHelp => HasDlss ? Tr("picture.dlssHelp") : Tr("picture.dlssGet");
    public string? FrameGenWarn => HasFsr ? null : Tr("picture.noFsr");
    public string FrameGenHelp => HasFsr ? Tr("picture.framesHelp") : Tr("picture.framesGet");

    // What really runs is shown. The player's own choice stays saved for the day the files are there.
    public string RealUpscaler { get => HasDlss ? S.Upscaler : "game"; set { if (HasDlss) S.Upscaler = value; } }
    public bool RealFrameGen { get => Generates; set { if (HasFsr) S.FrameGen = value; } }

    // ---- the stage ----
    bool Native => RenderSize == OutputSize;
    public string DrawnHead => Native ? Tr("picture.drawnAll") : Tr("picture.drawn", 100.0 * RenderSize.W * RenderSize.H / (OutputSize.W * OutputSize.H));
    public string DrawnText => Native ? Tr("picture.drawnAllNote") : Tr("picture.drawnNote", UpscalerName);
    public double MadeShare => Generates ? S.FrameGenMax / 100 : 0;
    public string FramesText => Generates ? Tr("picture.framesUpTo", Math.Floor(40 + 0.4 * S.FrameGenMax)) : Tr("picture.framesReal");
    public string FramesNote => Generates ? Tr("picture.framesLegend") : HasFsr ? Tr("picture.framesTurnOn") : Tr("picture.framesNeedFiles");
}
