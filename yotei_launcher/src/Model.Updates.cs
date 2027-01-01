using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Threading;

namespace Yotei;

/// One line in the list of versions. Do: what its button says. Release: null when the version is only on this PC.
public sealed record VersionLine(string Name, bool Pre, string Note, string Do, bool Usable, Release? Release, string? Exe)
{
    public string Spoken => $"{Name}: {Do}";
}

/// DLSS or FSR: what lies in root and what its maker offers. From: the id of the words that say who made it.
public sealed class KitState(Kit kit, string from)
{
    public Kit Kit { get; } = kit;
    public KitNews? News;
    public string? Fault;
    /// The card can run FSR 4. For others its file is neither missing nor fetched.
    public bool Fsr4;
    Version? have;
    bool newest, lacks;

    /// Reads the disk.
    public void Read(string root)
    {
        have = Updates.Have(root, Kit);
        newest = Needed(root) is { } news && Updates.IsNewest(root, Kit, news);
        lacks = Fsr4 && have != null && !File.Exists(Path.Combine(root, Kit.Folder, Updates.FsrUpscaler));
    }
    /// What there is, without the file for FSR 4 where it is of no use. One that is there already is kept up to date.
    public KitNews? Needed(string root) => News == null ? null : News with { Files = News.Files.Where(f => Fsr4 || f.Name != Updates.FsrUpscaler || File.Exists(Path.Combine(root, Kit.Folder, f.Name))).ToArray() };
    public bool Wanted => !newest;
    public string Do => newest ? Tr("versions.installed") : have == null || lacks ? Tr("versions.download") : Tr("versions.update");
    public string Help(string own)
    {
        var state = have == null ? Tr("versions.kitNone") : newest ? Tr("versions.kitNewest", have) : lacks ? Tr("versions.kitNoFsr4", have) : News == null ? Tr("versions.kitHave", have)
            : Kit.TagIsVersion ? Tr("versions.kitOld", have, News.Tag.TrimStart('v')) : Tr("versions.kitOlder", have);
        return Tr(from) + "\n" + state + (Fault == null ? "" : "\n" + Fault) + (own == "" ? "" : "\n" + Tr("versions.kitOwn", own));
    }
}

public sealed partial class Model
{
    static string Root => Emulator.Root;
    Release[]? releases; // null: not asked yet
    string? quiet; // why GitHub could not be asked
    Version? present;
    string[] kept = [];
    CancellationTokenSource? job;
    string jobName = "";
    long jobDone, jobSize;
    bool unpacking;
    readonly KitState dlss = new(Updates.Dlss, "versions.fromNvidia"), fsr = new(Updates.Fsr, "versions.fromAmd");

    public bool Checking { get; private set; }
    public bool MayCheck => !Checking && job == null;
    public bool NeedsRestart { get; private set; }
    /// The last job's fault, until the next one.
    public string? JobFault { get; private set; }

    // ---- what the page shows ----
    public string VersionHead => present == null ? Tr("versions.noEmulator") : Tr("versions.have", present);
    public string VersionNews => Checking ? Tr("versions.asking")
        : quiet ?? (releases == null ? Tr("versions.notAsked")
        : releases.Length == 0 ? Tr("versions.nothingPublished")
        : Newer is { } n ? Tr("versions.isOut", n.Number)
        : Tr("versions.newest"));
    Release? Newer => releases?.FirstOrDefault(r => !r.Pre && (present == null || r.Number > present));

    public VersionLine[] VersionLines
    {
        get
        {
            var used = Exe?.Name;
            var lines = new List<(Version Number, VersionLine Line)>();
            string Dated(Release? r, string note) => r == null ? note : Tr("versions.dated", r.Date.ToLocalTime(), note);
            VersionLine Here(string name, Release? r, string place, string exe) => new(name, r?.Pre == true, Dated(r, place), used == exe ? Tr("versions.inUse") : Tr("versions.use"), used != exe && job == null, r, exe);
            foreach (var r in releases ?? [])
                if (r.Number != present && !(kept.Contains(r.Number.ToString()) && r.Number < present))
                    lines.Add((r.Number, new(r.Number.ToString(), r.Pre, Dated(r, SaveLine.Megabytes(r.Package.Size)), present == null ? Tr("versions.install") : r.Number > present ? Tr("versions.update") : Tr("versions.installBeside"), job == null && Still, r, null)));
            if (present != null) lines.Add((present, Here(present.ToString(), releases?.FirstOrDefault(r => r.Number == present), Tr("versions.here"), Updates.EmulatorExe)));
            foreach (var name in kept)
                lines.Add((Version.TryParse(name.Split('_')[0], out var v) ? v : new(), Here(name, releases?.FirstOrDefault(r => r.Number.ToString() == name), Tr("versions.kept", name), $"versions/{name}/{Updates.EmulatorExe}")));
            return lines.OrderByDescending(l => l.Number).Select(l => l.Line).ToArray();
        }
    }

    /// The folder the player chose instead of the launcher's, or "".
    static string Own(string chosen, Kit kit) => Emulator.Full(chosen).Equals(Path.Combine(Root, kit.Folder), StringComparison.OrdinalIgnoreCase) ? "" : chosen;
    public string DlssHelp => dlss.Help(Own(S.DlssDir, Updates.Dlss));
    public string DlssDo => dlss.Do;
    public bool DlssWanted => dlss.Wanted && job == null && Still;
    public string FsrHelp => fsr.Help(Own(S.FsrDir, Updates.Fsr));
    public string FsrDo => fsr.Do;
    public bool FsrWanted => fsr.Wanted && job == null && Still;
    public bool MayFetch => job == null && Still;
    string? streamline; // the version in root/streamline, null: not all files are there
    bool OwnStreamline => S.StreamlineDir != "" && !Emulator.Full(S.StreamlineDir).Equals(Path.Combine(Root, "streamline"), StringComparison.OrdinalIgnoreCase);
    public string StreamlineHelp => Tr("versions.fromNvidia") + "\n" + (streamline == null ? Tr("versions.kitNone") : Tr("versions.kitHave", streamline)) + (OwnStreamline ? "\n" + Tr("versions.kitOwn", S.StreamlineDir) : "");
    public string StreamlineDo => streamline == null ? Tr("versions.download") : Tr("versions.installed");
    public bool StreamlineWanted => streamline == null && MayFetch;
    public string PatchHelp => Tr("versions.patchHelp");

    public bool HasJob => job != null;
    public bool JobStopping => job?.IsCancellationRequested == true;
    public string JobText => JobStopping ? Tr("versions.cancelling") : unpacking ? Tr("versions.unpacking", jobName) : jobSize == 0 ? jobName : Tr("versions.progress", jobName, Interlocked.Read(ref jobDone) >> 20, jobSize >> 20);
    public double JobPart => jobSize == 0 || unpacking ? 0 : 100.0 * Interlocked.Read(ref jobDone) / jobSize;
    public bool JobVague => job != null && (jobSize == 0 || unpacking);

    // ---- what it does ----
    /// Called once, when the window is open and the settings are read.
    public async Task StartUpdates()
    {
        try
        {
            if (await Task.Run(() => Updates.Finish(Root)))
            {
                NeedsRestart = true;
                Toast(Tr("versions.finished"));
                await Look();
            }
        }
        catch (Exception e) { Toast(Tr("versions.unfinished", e.Message)); }
        await ReadVersions();
        if (!S.CheckUpdates) return;
        await Check();
        if (Newer is { } n && !closed && Game.Kind != GameKind.Running && !HasJob) UpdateOffered?.Invoke(n, present);
    }

    /// What lies in root now.
    async Task ReadVersions()
    {
        fsr.Fsr4 = Logic.IsAmd(Info);
        try
        {
            (present, kept) = await Task.Run(() =>
            {
                dlss.Read(Root); fsr.Read(Root);
                var folder = Path.Combine(Root, "streamline");
                streamline = Updates.Streamline.All(f => File.Exists(Path.Combine(folder, f))) ? Updates.VersionOf(Path.Combine(folder, Updates.Streamline[0]))?.ToString() ?? Updates.StreamlineVersion : null;
                return (Updates.Present(Root), Updates.Kept(Root));
            });
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { JobFault = e.Message; }
        Refresh();
    }

    public async Task Check()
    {
        if (Checking) return;
        Checking = true;
        Refresh();
        try
        {
            releases = await Updates.Releases();
            quiet = null;
            foreach (var kit in new[] { dlss, fsr }) await Learn(kit);
        }
        catch (Exception e) { quiet = e.Message; }
        Checking = false;
        await ReadVersions();
    }

    static async Task Learn(KitState kit, CancellationToken stop = default)
    {
        try { kit.News = await Updates.News(kit.Kit, stop); kit.Fault = null; }
        catch (InvalidDataException e) { kit.Fault = e.Message; }
    }

    /// One at a time, and no game meanwhile. work returns what to tell the player.
    async Task Job(string name, long size, Func<CancellationToken, Task<string>> work)
    {
        if (job != null || !Still) return;
        var stop = job = new();
        (jobName, jobSize, jobDone, unpacking, JobFault, Busy) = (name, size, 0, false, null, true);
        Refresh();
        var beat = new DispatcherTimer(TimeSpan.FromMilliseconds(250), DispatcherPriority.Background, (_, _) => Refresh());
        beat.Start();
        string? said = null;
        try { said = await Task.Run(() => work(stop.Token)); }
        catch (OperationCanceledException) { said = Tr("versions.cancelled"); }
        catch (Offline e) { said = quiet = e.Message; }
        catch (Exception e) { said = JobFault = e.Message; }
        beat.Stop();
        (job, Busy) = (null, false);
        stop.Dispose();
        await Try(Look);
        await ReadVersions();
        Toast(said);
    }
    void Count(long done) => Interlocked.Exchange(ref jobDone, done);
    public void StopJob() { job?.Cancel(); Refresh(); }

    /// Newer than the present one: takes its place. Older: goes beside it.
    public Task Install(Release r)
    {
        var into = present == null || r.Number > present;
        return Job(Tr("versions.job", r.Number), r.Package.Size, async stop =>
        {
            await Updates.Install(Root, r, into, Count, () => unpacking = true, stop);
            if (into) NeedsRestart = true;
            return into ? Tr("versions.inPlace", r.Number) : Tr("versions.ready", r.Number);
        });
    }

    public Task FetchDlss() => Fetch(dlss, Own(S.DlssDir, Updates.Dlss) != "");
    public Task FetchFsr() => Fetch(fsr, Own(S.FsrDir, Updates.Fsr) != "");
    Task Fetch(KitState kit, bool own) => Job(kit.Kit.Name, kit.Needed(Root)?.Files.Sum(f => f.Size) ?? 0, async stop =>
    {
        if (kit.News == null) await Learn(kit, stop);
        if (kit.Needed(Root) is not { } news) throw new InvalidDataException(kit.Fault);
        if (Updates.IsNewest(Root, kit.Kit, news)) return Tr("versions.kitIsNewest", kit.Kit.Name);
        jobSize = news.Files.Sum(f => f.Size);
        await Updates.Install(Root, kit.Kit, news, Count, stop);
        return Tr(own ? "versions.kitDoneOwn" : "versions.kitDone", kit.Kit.Name, kit.Kit.Folder);
    });

    public Task FetchStreamline() => Job("Streamline", 0, async stop =>
    {
        await Updates.InstallStreamline(Root, (done, total) => { jobSize = total; Count(done); }, stop);
        return Tr(OwnStreamline ? "versions.kitDoneOwn" : "versions.kitDone", "Streamline", "streamline");
    });

    // The same from the Picture page: asked for there, so it is used at once.
    string Getting(string name, string text) => job == null || jobName != name ? text : jobSize == 0 ? Tr("versions.downloading") : Tr("versions.megabytes", Interlocked.Read(ref jobDone) >> 20, jobSize >> 20);
    string Getting(KitState kit, string text) => Getting(kit.Kit.Name, text);
    public string GetStreamlineText => Getting("Streamline", Tr("versions.downloadStreamline"));
    public bool GettingStreamline => job != null && jobName == "Streamline";
    public async Task GetStreamline()
    {
        await FetchStreamline();
        if (Info.StreamlineLacks != null && streamline != null && OwnStreamline) { S.StreamlineDir = ""; await Try(Look); } // a chosen folder without the files
    }
    public string GetDlssText => Getting(dlss, Tr("versions.downloadDlss"));
    public string GetFsrText => Getting(fsr, Tr("versions.download"));
    public string GetFsr4Text => Getting(fsr, Tr("versions.downloadFsr4"));
    public async Task GetDlss()
    {
        await FetchDlss();
        if (!HasDlss && S.DlssDir != "") { S.DlssDir = ""; await Try(Look); } // a chosen folder without the file
        if (HasDlss) S.Upscaler = "dlss";
    }
    public async Task GetFsr()
    {
        await FetchFsr();
        if (!HasFsr && S.FsrDir != "") { S.FsrDir = ""; await Try(Look); }
        if (HasFsr) S.FrameGen = true;
    }
    public async Task GetFsr4()
    {
        await FetchFsr();
        // A chosen folder without the file, but only for one that has it.
        if (!Info.FsrUpscales && File.Exists(Path.Combine(Root, Updates.Fsr.Folder, Updates.FsrUpscaler))) { S.FsrDir = ""; await Try(Look); }
        if (Info.FsrUpscales) S.Upscaler = "fsr4";
    }

    public Task OpenDiscord() => Browse("https://discord.gg/YFV6MTaXEX");
    public Task Browse(string address) => Try(() => { System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(address) { UseShellExecute = true })?.Dispose(); return Task.CompletedTask; });

    public Task FetchPatches() => Job(Tr("versions.patches"), 0, async stop =>
    {
        var (added, changed, beside) = await Updates.FetchPatches(Root, stop);
        return added + changed + beside == 0 ? Tr("versions.patchesNewest")
            : Tr(beside == 0 ? "versions.patchesDone" : "versions.patchesDoneBeside", added, changed, beside);
    });

    /// A second launcher only wakes the first, so the new one starts when this one is gone.
    public void Restart()
    {
        AppDomain.CurrentDomain.ProcessExit += (_, _) => System.Diagnostics.Process.Start(Path.Combine(Root, Updates.LauncherExe))?.Dispose();
        (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)?.Shutdown();
    }
}
