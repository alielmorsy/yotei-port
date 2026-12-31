using Avalonia;
using Avalonia.Controls;
using Avalonia.Platform.Storage;

namespace Yotei;

/// Asks for a folder. Where one file must be in it, the player points at that.
static class Folders
{
    /// key: gameDir, updateDir, dlssDir, streamlineDir or fsrDir
    public static async Task Choose(Visual from, Model m, string key)
    {
        var storage = TopLevel.GetTopLevel(from)!.StorageProvider;
        if (key == "updateDir")
        {
            var chosen = await storage.OpenFolderPickerAsync(new FolderPickerOpenOptions { Title = "Choose the folder with the files of the update" });
            if (chosen.Count == 0 || chosen[0].TryGetLocalPath() is not { } update) return;
            m.S.UpdateDir = Emulator.Short(update);
            await m.Look();
            if (m.UpdateMissing is { } fault) m.Toast(fault);
            return;
        }
        var (title, name, pattern, missing) = key switch
        {
            "gameDir" => ("Choose eboot.bin in the folder of your game", "Game", "eboot.bin", "No eboot.bin of Ghost of Yōtei in that folder."),
            "dlssDir" => ("Choose nvngx_dlss.dll", "DLSS", "nvngx_dlss.dll", "No nvngx_dlss.dll in that folder."),
            "streamlineDir" => ("Choose sl.interposer.dll", "Streamline", "sl.interposer.dll", "Not all files of NVIDIA Streamline are in that folder."),
            _ => ("Choose amd_fidelityfx_loader_vk.dll", "FidelityFX", "amd_fidelityfx_loader_vk.dll", "No FidelityFX files in that folder."),
        };
        var start = key switch { "gameDir" => m.Info.GameDir, "dlssDir" => m.Info.DlssDir, "streamlineDir" => m.Info.StreamlineDir, _ => m.Info.FsrDir };
        var files = await storage.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = title, FileTypeFilter = [new FilePickerFileType(name) { Patterns = [pattern] }],
            SuggestedStartLocation = start == "" ? null : await storage.TryGetFolderFromPathAsync(start),
        });
        if (files.Count == 0 || Path.GetDirectoryName(files[0].TryGetLocalPath()) is not { } folder) return;
        folder = Emulator.Short(folder);
        switch (key) { case "gameDir": m.S.GameDir = folder; break; case "dlssDir": m.S.DlssDir = folder; break; case "streamlineDir": m.S.StreamlineDir = folder; break; default: m.S.FsrDir = folder; break; }
        await m.Look();
        if (!(key switch { "gameDir" => m.Info.GameOk, "dlssDir" => m.HasDlss, "streamlineDir" => m.Info.StreamlineLacks == null, _ => m.HasFsr })) m.Toast(missing);
    }
}
