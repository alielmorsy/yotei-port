using System.ComponentModel;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace Yotei;

/// Everything the player can change. Config puts it into config.json; the names here are those of the old settings.json.
public sealed class Settings : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;

    void Set<T>(ref T field, T value, [CallerMemberName] string? name = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value)) return;
        field = value;
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
    }

    string emulatorExe = "", gameDir = "", updateDir = "", dlssDir = "", fsrDir = "", streamlineDir = "", output = "2560x1440", scale = "quality", upscaler = "dlss", dlssPreset = "", fsrModel = "int8-lite", frameGenMethod = "fsr",
        detail = "full", presentMode = "Mailbox", reflex = "off", mouseLook = "always", lightMode = "game", lightColor = "#F0AE14", audio = "TV", compile = "auto", extra = "", uiLanguage = "";
    bool frameGen = true, rayTracing = true, fullscreen = true, hdr, stretch, flipsWhenReady, backup = true, minimize = true, audio3d, skipIntro = true, overlay = true, logs,
        trophyNotice = true, above, amdCpu, checkUpdates = true, suggested, leaveOutDraws = true, skipNonPausing = true, cheatMenu,
        asyncCompute, tessellation = true, lastParticleCount, occlusionQueries = true, asyncEarlyLabels = true, fastImageClears = true, narrowImageStages = true, skipEmptySubmits = true, loadInPlace = true, rayTracingEarly = true, uniformDescriptors = true, vectorLoads = true, amdNativeFloats, backgroundShaders = true;
    int fps = 60, frameGenMultiplier = 2, textureSkip = 1, gpu = -1, language = Localization.SystemConsoleLanguage, upscaleGuard = 1, emitterLoads = 3, chunks, maxFps;
    double frameGenMax = 100, mouseSpeed = 1, vibration = 100, speaker = 50, trophySeconds = 6, shaderThreads = Logic.UsualShaderThreads(Environment.ProcessorCount), waitWords = 90000, drawWords = 90000, sumWords = 270000, drawSpin = 100, protectGapPages = 64, uploadGapPages = 32;
    bool gpuKeepRenderTargets = true, gpuStrictBudgetGc = true, gpuMemoryPriority = true, gpuAsyncCompute = true, gpuForceDescriptorPool, gpuLazyLinearReadback = true, gpuImageFills = true, gpuTrueCardTimes, gpuVmemLateCloses = true, gpuVmemLoadInPlace = true, gpuVmemStoreInPlace = true, gpuVmemFastWrites = true, gpuProfileGroups, gpuDebugLabels;
    double gpuDeviceBlockMb = 16, gpuVramBudgetMb = 0, gpuPipeCapacityMb = 16, gpuPipeSpinUs = 100, gpuImageHeapSlots = 1024, gpuVmemProtectMaxGapPages = 64, gpuCpuSampleStride = 64;
    string gpuPushDescriptorMode = "off";
    string[] patches = [];
    bool pcKeys = true;
    Dictionary<string, string> keys = Logic.Preset("tsushima"), padKeys = Logic.Preset("pad");

    public int Version { get; set; } = 1;
    /// One of Info.Exes by name, or "" for the newest.
    public string EmulatorExe { get => emulatorExe; set => Set(ref emulatorExe, value ?? ""); }
    /// This, DlssDir, FsrDir and StreamlineDir: "" is automatic. A relative path counts from Emulator.Root.
    public string GameDir { get => gameDir; set => Set(ref gameDir, value); }
    /// A folder whose files are read in place of the game's. "" is none.
    public string UpdateDir { get => updateDir; set => Set(ref updateDir, value); }
    public string DlssDir { get => dlssDir; set => Set(ref dlssDir, value); }
    public string FsrDir { get => fsrDir; set => Set(ref fsrDir, value); }
    public string StreamlineDir { get => streamlineDir; set => Set(ref streamlineDir, value); }
    public string Output { get => output; set => Set(ref output, value ?? output); }
    public string Scale { get => scale; set => Set(ref scale, value ?? scale); }
    /// "dlss", "fsr4" (AMD's library, with FsrModel) or "game" (its own FSR 3). What the card can take of it: Logic.ChosenUpscaler.
    public string Upscaler { get => upscaler; set => Set(ref upscaler, value ?? upscaler); }
    public string DlssPreset { get => dlssPreset; set => Set(ref dlssPreset, value); }
    /// Only by hand in config.json. The lite model is the one that was tested, "" is the library's choice and "fsr3" its FSR 3.1.
    public string FsrModel { get => fsrModel; set => Set(ref fsrModel, value); }
    public int Fps { get => fps; set => Set(ref fps, value); }
    public bool FrameGen { get => frameGen; set => Set(ref frameGen, value); }
    /// "fsr" or "dlss". What the card can take of it: Logic.ChosenGenerator.
    public string FrameGenMethod { get => frameGenMethod; set => Set(ref frameGenMethod, value ?? frameGenMethod); }
    /// Frames shown for each real one, with DLSS.
    public int FrameGenMultiplier { get => frameGenMultiplier; set => Set(ref frameGenMultiplier, value); }
    /// Generated frames for every 100 real ones, with FSR.
    public double FrameGenMax { get => frameGenMax; set => Set(ref frameGenMax, Math.Round(value)); }
    public bool RayTracing { get => rayTracing; set => Set(ref rayTracing, value); }
    public string Detail { get => detail; set => Set(ref detail, value ?? detail); }
    public int TextureSkip { get => textureSkip; set => Set(ref textureSkip, value); }
    public bool Fullscreen { get => fullscreen; set => Set(ref fullscreen, value); }
    public bool Hdr { get => hdr; set => Set(ref hdr, value); }
    public bool Stretch { get => stretch; set => Set(ref stretch, value); }
    public string PresentMode { get => presentMode; set => Set(ref presentMode, value ?? presentMode); }
    /// A late frame does not wait for the next 60th of a second. With the most frames per second (0: no limit) it keeps the time between frames even.
    public bool FlipsWhenReady { get => flipsWhenReady; set => Set(ref flipsWhenReady, value); }
    public int MaxFps { get => maxFps; set => Set(ref maxFps, value); }
    /// NVIDIA Reflex: "off", "on" or "boost".
    public string Reflex { get => reflex; set => Set(ref reflex, value ?? reflex); }
    public int Gpu { get => gpu; set => Set(ref gpu, value); }
    /// Control id -> key or controller button. Replace the whole table to change it, so that everybody hears of it.
    public Dictionary<string, string> Keys { get => keys; set => Set(ref keys, value); }
    public bool PcKeys { get => pcKeys && Logic.IsTsushimaMap(Keys); set => Set(ref pcKeys, value); }
    public Dictionary<string, string> PadKeys { get => padKeys; set => Set(ref padKeys, value); }
    public string MouseLook { get => mouseLook; set => Set(ref mouseLook, value ?? mouseLook); }
    public double MouseSpeed { get => mouseSpeed; set => Set(ref mouseSpeed, Math.Round(value, 2)); }
    public string LightMode { get => lightMode; set => Set(ref lightMode, value ?? lightMode); }
    public string LightColor { get => lightColor; set => Set(ref lightColor, value); }
    public double Vibration { get => vibration; set => Set(ref vibration, Math.Round(value)); }
    public double Speaker { get => speaker; set => Set(ref speaker, Math.Round(value)); }
    public bool Backup { get => backup; set => Set(ref backup, value); }
    public bool Minimize { get => minimize; set => Set(ref minimize, value); }
    public int Language { get => language; set => Set(ref language, value); }
    /// The launcher's own language: one of Localization.Locales, or "" for that of Windows.
    public string UiLanguage { get => uiLanguage; set => Set(ref uiLanguage, value ?? ""); }
    public string Audio { get => audio; set => Set(ref audio, value ?? audio); }
    public bool Audio3d { get => audio3d; set => Set(ref audio3d, value); }
    public bool SkipIntro { get => skipIntro; set => Set(ref skipIntro, value); }
    public bool Overlay { get => overlay; set => Set(ref overlay, value); }
    public bool Logs { get => logs; set => Set(ref logs, value); }
    public bool TrophyNotice { get => trophyNotice; set => Set(ref trophyNotice, value); }
    public double TrophySeconds { get => trophySeconds; set => Set(ref trophySeconds, Math.Round(value)); }
    public bool Above { get => above; set => Set(ref above, value); }
    public string Compile { get => compile; set => Set(ref compile, value ?? compile); }
    public double ShaderThreads { get => shaderThreads; set => Set(ref shaderThreads, Math.Round(value)); }
    public bool AmdCpu { get => amdCpu; set => Set(ref amdCpu, value); }
    public bool CheatMenu { get => cheatMenu; set => Set(ref cheatMenu, value); }
    public string Extra { get => extra; set => Set(ref extra, value ?? ""); }

    /// Look for new versions on the internet.
    public bool CheckUpdates { get => checkUpdates; set => Set(ref checkUpdates, value); }
    /// The settings were fitted to this PC once, or somebody chose them.
    public bool Suggested { get => suggested; set => Set(ref suggested, value); }
    /// File names from game_patches. Replace the whole list to change it.
    public string[] Patches { get => patches; set => Set(ref patches, value); }
    // When Compile is "auto": sizes in words of compiled shader code.
    public double WaitWords { get => waitWords; set => Set(ref waitWords, Math.Round(value)); }
    public double DrawWords { get => drawWords; set => Set(ref drawWords, Math.Round(value)); }
    public double SumWords { get => sumWords; set => Set(ref sumWords, Math.Round(value)); }
    public bool LeaveOutDraws { get => leaveOutDraws; set => Set(ref leaveOutDraws, value); }
    public bool SkipNonPausing { get => skipNonPausing; set => Set(ref skipNonPausing, value); }

    // Advanced: the start values are the emulator's own, see docs/config.md. Names here are also in Advanced.
    public bool AsyncCompute { get => asyncCompute; set => Set(ref asyncCompute, value); }
    public bool Tessellation { get => tessellation; set => Set(ref tessellation, value); }
    public bool LastParticleCount { get => lastParticleCount; set => Set(ref lastParticleCount, value); }
    public bool OcclusionQueries { get => occlusionQueries; set => Set(ref occlusionQueries, value); }
    public bool AsyncEarlyLabels { get => asyncEarlyLabels; set => Set(ref asyncEarlyLabels, value); }
    public bool FastImageClears { get => fastImageClears; set => Set(ref fastImageClears, value); }
    public bool NarrowImageStages { get => narrowImageStages; set => Set(ref narrowImageStages, value); }
    public bool SkipEmptySubmits { get => skipEmptySubmits; set => Set(ref skipEmptySubmits, value); }
    public bool LoadInPlace { get => loadInPlace; set => Set(ref loadInPlace, value); }
    public bool RayTracingEarly { get => rayTracingEarly; set => Set(ref rayTracingEarly, value); }
    public bool UniformDescriptors { get => uniformDescriptors; set => Set(ref uniformDescriptors, value); }
    public bool VectorLoads { get => vectorLoads; set => Set(ref vectorLoads, value); }
    public bool AmdNativeFloats { get => amdNativeFloats; set => Set(ref amdNativeFloats, value); }
    public bool BackgroundShaders { get => backgroundShaders; set => Set(ref backgroundShaders, value); }
    public int UpscaleGuard { get => upscaleGuard; set => Set(ref upscaleGuard, value); }
    public int EmitterLoads { get => emitterLoads; set => Set(ref emitterLoads, value); }
    public double DrawSpin { get => drawSpin; set => Set(ref drawSpin, Math.Round(value)); }
    public double ProtectGapPages { get => protectGapPages; set => Set(ref protectGapPages, Math.Round(value)); }
    public double UploadGapPages { get => uploadGapPages; set => Set(ref uploadGapPages, Math.Round(value)); }
    /// Only by hand in config.json: what it switches is not finished.
    public int Chunks { get => chunks; set => Set(ref chunks, value); }
    public static readonly string[] Advanced =
    [
        "asyncCompute", "tessellation", "lastParticleCount", "occlusionQueries", "asyncEarlyLabels", "fastImageClears", "narrowImageStages", "skipEmptySubmits", "loadInPlace",
        "rayTracingEarly", "uniformDescriptors", "vectorLoads", "amdNativeFloats", "backgroundShaders", "upscaleGuard", "emitterLoads", "drawSpin", "protectGapPages", "uploadGapPages", "chunks",
    ];

    // The "gpuBackend" group of config.json, for an emulator built with the V2 GPU backend. The start values are those of its config.h.
    public double GpuDeviceBlockMb { get => gpuDeviceBlockMb; set => Set(ref gpuDeviceBlockMb, Math.Round(value)); }
    public bool GpuStrictBudgetGc { get => gpuStrictBudgetGc; set => Set(ref gpuStrictBudgetGc, value); }
    public bool GpuKeepRenderTargets { get => gpuKeepRenderTargets; set => Set(ref gpuKeepRenderTargets, value); }
    public double GpuVramBudgetMb { get => gpuVramBudgetMb; set => Set(ref gpuVramBudgetMb, Math.Round(value)); }
    public bool GpuMemoryPriority { get => gpuMemoryPriority; set => Set(ref gpuMemoryPriority, value); }
    public double GpuPipeCapacityMb { get => gpuPipeCapacityMb; set => Set(ref gpuPipeCapacityMb, BitOperations.RoundUpToPowerOf2((uint)Math.Clamp(value, 1, 1024))); }
    public double GpuPipeSpinUs { get => gpuPipeSpinUs; set => Set(ref gpuPipeSpinUs, Math.Round(value)); }
    public bool GpuAsyncCompute { get => gpuAsyncCompute; set => Set(ref gpuAsyncCompute, value); }
    public string GpuPushDescriptorMode { get => gpuPushDescriptorMode; set => Set(ref gpuPushDescriptorMode, value ?? gpuPushDescriptorMode); }
    public bool GpuForceDescriptorPool { get => gpuForceDescriptorPool; set => Set(ref gpuForceDescriptorPool, value); }
    public double GpuImageHeapSlots { get => gpuImageHeapSlots; set => Set(ref gpuImageHeapSlots, Math.Round(value)); }
    public bool GpuLazyLinearReadback { get => gpuLazyLinearReadback; set => Set(ref gpuLazyLinearReadback, value); }
    public bool GpuImageFills { get => gpuImageFills; set => Set(ref gpuImageFills, value); }
    /// On the Picture page: the game then draws smoke and fire smaller while the card is busy.
    public bool GpuTrueCardTimes { get => gpuTrueCardTimes; set => Set(ref gpuTrueCardTimes, value); }
    public bool GpuVmemLateCloses { get => gpuVmemLateCloses; set => Set(ref gpuVmemLateCloses, value); }
    public double GpuVmemProtectMaxGapPages { get => gpuVmemProtectMaxGapPages; set => Set(ref gpuVmemProtectMaxGapPages, Math.Round(value)); }
    public bool GpuVmemLoadInPlace { get => gpuVmemLoadInPlace; set => Set(ref gpuVmemLoadInPlace, value); }
    public bool GpuVmemStoreInPlace { get => gpuVmemStoreInPlace; set => Set(ref gpuVmemStoreInPlace, value); }
    public bool GpuVmemFastWrites { get => gpuVmemFastWrites; set => Set(ref gpuVmemFastWrites, value); }
    public bool GpuProfileGroups { get => gpuProfileGroups; set => Set(ref gpuProfileGroups, value); }
    public bool GpuDebugLabels { get => gpuDebugLabels; set => Set(ref gpuDebugLabels, value); }
    public double GpuCpuSampleStride { get => gpuCpuSampleStride; set => Set(ref gpuCpuSampleStride, Math.Round(value)); }
    public static readonly string[] GpuBackend =
    [
        "gpuDeviceBlockMb", "gpuStrictBudgetGc", "gpuKeepRenderTargets", "gpuVramBudgetMb", "gpuMemoryPriority",
        "gpuPipeCapacityMb", "gpuPipeSpinUs", "gpuAsyncCompute", "gpuPushDescriptorMode", "gpuForceDescriptorPool", "gpuImageHeapSlots",
        "gpuLazyLinearReadback", "gpuImageFills", "gpuVmemLateCloses", "gpuVmemProtectMaxGapPages", "gpuVmemLoadInPlace",
        "gpuVmemStoreInPlace", "gpuVmemFastWrites", "gpuProfileGroups", "gpuDebugLabels", "gpuCpuSampleStride",
    ];

    public JsonObject ToNode() => JsonSerializer.SerializeToNode(this, SettingsJson.Default.Settings)!.AsObject();
    public string ToJson() => JsonSerializer.Serialize(this, SettingsJson.Default.Settings);
    public Settings Copy() => Parse(ToJson());

    static readonly Dictionary<string, string[]> Allowed = new()
    {
        ["output"] = Logic.Outputs.Select(o => o.Id).ToArray(), ["scale"] = Logic.Scales.Select(o => o.Id).ToArray(), ["detail"] = Logic.Details.Select(o => o.Id).ToArray(),
        ["upscaler"] = ["dlss", "fsr4", "game"], ["frameGenMethod"] = ["fsr", "dlss"], ["presentMode"] = ["Fifo", "Mailbox", "Immediate"], ["reflex"] = ["off", "on", "boost"], ["mouseLook"] = ["always", "never"],
        ["lightMode"] = ["game", "mine"], ["compile"] = ["auto", "always", "never"], ["audio"] = ["TV", "Headphones", "SoundBar", "AVReceiver"],
        ["gpuPushDescriptorMode"] = ["off", "incremental", "verify"],
    };
    static readonly Dictionary<string, (double Low, double High)> Ranges = new()
    {
        ["frameGenMax"] = (1, 100), ["frameGenMultiplier"] = (2, 4), ["textureSkip"] = (0, 4), ["mouseSpeed"] = (0.1, 5), ["vibration"] = (0, 100), ["speaker"] = (0, 100),
        ["shaderThreads"] = (1, 64), ["trophySeconds"] = (5, 10), ["language"] = (0, 30), ["gpu"] = (-1, 16), ["maxFps"] = (0, 1000),
        ["waitWords"] = (0, 1000000), ["drawWords"] = (0, 1000000), ["sumWords"] = (0, 1000000),
        ["upscaleGuard"] = (0, 2), ["emitterLoads"] = (0, 3), ["drawSpin"] = (0, 1000), ["protectGapPages"] = (0, 1024), ["uploadGapPages"] = (0, 256), ["chunks"] = (0, 2),
        ["gpuDeviceBlockMb"] = (4, 64),
        ["gpuVramBudgetMb"] = (0, 65536),
        ["gpuPipeCapacityMb"] = (1, 1024),
        ["gpuPipeSpinUs"] = (0, 10000),
        ["gpuImageHeapSlots"] = (64, 65536),
        ["gpuVmemProtectMaxGapPages"] = (0, 1024),
        ["gpuCpuSampleStride"] = (0, 1024),
    };
    static readonly string[] Whole = ["maxFps", "frameGenMultiplier", "textureSkip", "language", "gpu", "upscaleGuard", "emitterLoads", "chunks"];

    /// A damaged or older settings file must never stop the launcher: bad values fall back one by one.
    public static Settings Parse(string text) => Config.Parse(text) is { } saved ? Parse(saved) : new Settings();
    public static Settings Parse(JsonObject saved)
    {
        var merged = new Settings().ToNode();
        foreach (var (key, normal) in merged.ToArray())
        {
            if (saved[key] is not { } value || normal == null) continue;
            var kind = value.GetValueKind();
            if (normal is JsonObject table)
            {
                if (value is JsonObject given)
                    foreach (var (id, _) in table.ToArray()) if (given[id]?.GetValueKind() == JsonValueKind.String) table[id] = given[id]!.GetValue<string>();
            }
            else if (normal is JsonArray)
            {
                if (value is JsonArray list) merged[key] = new JsonArray(list.Where(x => x?.GetValueKind() == JsonValueKind.String).Select(x => x!.DeepClone()).ToArray());
            }
            else if (kind == JsonValueKind.String && normal.GetValueKind() == JsonValueKind.String)
            {
                var word = value.GetValue<string>();
                if (key == "gpuPushDescriptorMode") word = word.ToLowerInvariant(); // the emulator takes any case
                if (Allowed.TryGetValue(key, out var words) ? words.Contains(word) : !word.Contains('\0')) merged[key] = word;
            }
            else if (kind == JsonValueKind.Number && normal.GetValueKind() == JsonValueKind.Number &&
                     double.TryParse(value.ToJsonString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var number) && double.IsFinite(number))
            {
                if (key == "fps") { if (number is 30 or 60) merged[key] = (int)number; }
                else if (Ranges.TryGetValue(key, out var range))
                {
                    number = Math.Clamp(number, range.Low, range.High);
                    if (Whole.Contains(key)) merged[key] = (int)number; else merged[key] = number;
                }
            }
            else if (kind is JsonValueKind.True or JsonValueKind.False && normal.GetValueKind() is JsonValueKind.True or JsonValueKind.False) merged[key] = kind == JsonValueKind.True;
        }
        var result = merged.Deserialize(SettingsJson.Default.Settings)!;
        if (!Regex.IsMatch(result.LightColor, "^#[0-9a-fA-F]{6}$")) result.LightColor = "#F0AE14";
        if (!Regex.IsMatch(result.DlssPreset, "^[A-O]?$")) result.DlssPreset = "";
        if (!Localization.Locales.Contains(result.UiLanguage)) result.UiLanguage = "";
        return result;
    }
}

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(Settings))]
partial class SettingsJson : JsonSerializerContext;
