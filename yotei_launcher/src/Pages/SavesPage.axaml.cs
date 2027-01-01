using System.Globalization;
using Avalonia;
using Avalonia.Animation;
using Avalonia.Collections;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Platform.Storage;

namespace Yotei;

/// One copy in the list.
public sealed record SaveLine(string Name, string When, string Size)
{
    public static string Megabytes(long bytes) => (bytes / 1048576.0).ToString("0.0", CultureInfo.InvariantCulture) + "\u00a0MB";
    public static SaveLine Of(SaveCopy c) => new(c.Name, DateTime.TryParseExact(c.Name[..Math.Min(19, c.Name.Length)], "yyyy-MM-dd_HH-mm-ss", CultureInfo.InvariantCulture, DateTimeStyles.None, out var at)
        ? Tr("saves.when", at) : c.Name, Megabytes(c.Bytes));
}

public partial class SavesPage : Page
{
    readonly AvaloniaList<SaveLine> lines = [];
    bool working, choosing;
    string? importPath;

    public SavesPage() { InitializeComponent(); List.ItemsSource = lines; }

    public override async void Shown() { var m = M; await m.Try(() => Reload(m)); Reading.IsVisible = false; }

    async Task Reload(Model m)
    {
        var copies = await Task.Run(m.Emulator.Backups);
        var next = copies.Select(SaveLine.Of).ToArray();
        // Lines that stay are not made anew, so the focus stays too.
        foreach (var gone in lines.Except(next).ToArray()) lines.Remove(gone);
        for (var i = 0; i < next.Length; i++) if (i >= lines.Count || lines[i] != next[i]) lines.Insert(i, next[i]);
        Empty.IsVisible = copies.Length == 0;
        Total.Text = copies.Length == 0 ? Tr("saves.none") : Tr(copies.Length == 1 ? "saves.one" : "saves.many", copies.Length, SaveLine.Megabytes(copies.Sum(c => c.Bytes)));
    }

    /// One at a time: the second click of a double click must not hit the line that moved under the pointer.
    async Task Work(Action<Emulator> work, Func<string> done)
    {
        if (working) return;
        working = true;
        var m = M;
        await m.Try(async () => { await Task.Run(() => work(m.Emulator)); await Reload(m); m.Toast(done()); });
        working = false;
    }

    async void OnCopy(object? sender, RoutedEventArgs e)
    {
        var before = lines.Count;
        await Work(x => x.Backup(), () => lines.Count > before ? Tr("saves.copied") : Tr("saves.nothing"));
    }
    async void OnBringBack(object? sender, RoutedEventArgs e)
    {
        if ((sender as Control)?.DataContext is SaveLine line) await Work(x => x.Restore(line.Name), () => Tr("saves.back", line.When));
    }
    async void OnChooseImport(object? sender, RoutedEventArgs e)
    {
        if (working || choosing || !M.CanImportSave || TopLevel.GetTopLevel(this) is not { } top) return;
        choosing = true;
        await M.Try(async () =>
        {
            var files = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
            {
                Title = Tr("saves.ps5.choose"),
                FileTypeFilter = [new FilePickerFileType(Tr("saves.ps5.zip")) { Patterns = ["*.zip"] }],
            });
            if (files.Count == 0 || files[0].TryGetLocalPath() is not { } path) return;
            importPath = path;
            ImportFile.Text = Path.GetFileName(path);
            ImportConfirmation.IsVisible = true;
        });
        choosing = false;
    }

    void OnCancelImport(object? sender, RoutedEventArgs e)
    {
        importPath = null;
        ImportConfirmation.IsVisible = false;
        ChooseImport.Focus();
    }

    async void OnImport(object? sender, RoutedEventArgs e)
    {
        var m = M;
        if (working || !m.CanImportSave || importPath is not { } archive) return;
        OnCancelImport(sender, e);
        working = true;
        try { await m.ImportPs5Save(archive); }
        finally { working = false; }
    }

    async void OnFolder(object? sender, RoutedEventArgs e) => await M.Try(() => { M.Emulator.OpenFolder("backups"); return Task.CompletedTask; });
}

public sealed partial class Model
{
    public string? SaveImportWarning => Info.GameVersion == Logic.NewerVersion ? null : Tr("saves.ps5.version", Logic.NewerVersion);
    public bool CanImportSave => Still && Exe != null && SaveImportWarning == null;

    internal async Task ImportPs5Save(string archive)
    {
        if (!CanImportSave) return;
        Busy = true;
        Refresh();
        try
        {
            await Try(async () =>
            {
                var backup = await Task.Run(() => Emulator.ImportSave(archive));
                if (backup == null) Toast(Tr("saves.ps5.done"));
                else Toast(Tr("saves.ps5.backedUp"), Tr("common.openFolder"), () =>
                    _ = Browse(Path.GetDirectoryName(backup)!));
            });
        }
        finally { Busy = false; Refresh(); }
    }

    public string NoCopies => Tr(S.Backup ? "saves.noneYetAuto" : "saves.noneYet");
}

/// The game's picture rising out of the dark half, cut along its slanted edge.
public class SaveArt : Cover
{
    static readonly IBrush Fade = new LinearGradientBrush
    {
        StartPoint = new(0, 0, RelativeUnit.Relative), EndPoint = new(0, 1, RelativeUnit.Relative),
        GradientStops = [new(Color.Parse("#0D0D0C"), 0.24), new(Color.Parse("#CC0D0D0C"), 0.42), new(Color.Parse("#000D0D0C"), 0.76)],
    }.ToImmutable();

    public SaveArt()
    {
        IsHitTestVisible = false;
        if (!Motion.On) return;
        // Waits for the dark ground to slide in below it.
        Opacity = 0;
        Transitions = [new DoubleTransition { Property = OpacityProperty, Duration = TimeSpan.FromMilliseconds(400), Delay = TimeSpan.FromMilliseconds(200) }];
        Loaded += (_, _) => Opacity = 1;
    }

    public override void Render(DrawingContext context)
    {
        if (Source == null) return;
        var dark = new StreamGeometry();
        using (var g = dark.Open())
        {
            g.BeginFigure(new(Slant.Lean, 0), true);
            g.LineTo(new(Bounds.Width, 0));
            g.LineTo(new(Bounds.Width, Bounds.Height));
            g.LineTo(new(0, Bounds.Height));
            g.EndFigure(true);
        }
        using (context.PushGeometryClip(dark))
        {
            base.Render(context);
            context.FillRectangle(Fade, new Rect(Bounds.Size));
        }
    }
}
