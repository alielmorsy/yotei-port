using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

internal static class Importer
{
    internal const string Title = "PPSA26344";
    static readonly Regex Slot = new Regex(@"^(sce_sdmemory[1-3]?|suckerpunch(?:AutoE?|User)[0-9]+)\z");

    internal static bool IsRoot(string root) =>
        File.Exists(Path.Combine(root, "YoteiLauncher.exe")) ||
        File.Exists(Path.Combine(root, "kyty_emulator.exe"));

    internal static string? Install(string archive, string root)
    {
        if (!IsRoot(root)) throw new InvalidDataException("Choose the public emulator folder.");
        string id = Guid.NewGuid().ToString("N");
        string staged = Path.Combine(root, ".yotei-import-" + id);
        string saves = Path.Combine(root, "_SaveData");
        string target = Path.Combine(saves, Title);
        string? backup = null;
        Directory.CreateDirectory(staged);
        try
        {
            using (var zip = ZipFile.OpenRead(archive)) ConvertSlots(zip, staged);
            Directory.CreateDirectory(saves);
            if (Directory.Exists(target))
            {
                backup = Path.Combine(root, "_SaveImportBackups", DateTime.Now.ToString("yyyyMMdd-HHmmss-") + id, Title);
                Directory.CreateDirectory(Path.GetDirectoryName(backup)!);
                Directory.Move(target, backup);
            }
            try { Directory.Move(staged, target); }
            catch
            {
                if (backup != null && !Directory.Exists(target)) Directory.Move(backup, target);
                throw;
            }
            return backup;
        }
        finally
        {
            if (Directory.Exists(staged)) Directory.Delete(staged, true);
        }
    }

    // Only read named files. No archive path is used as an output path.
    static byte[] Read(ZipArchiveEntry entry, int limit)
    {
        if (entry.Length <= 0 || entry.Length > limit) throw new InvalidDataException("Invalid ZIP entry size.");
        using var stream = entry.Open();
        using var reader = new BinaryReader(stream);
        var data = reader.ReadBytes((int)entry.Length);
        if (data.Length != entry.Length || stream.ReadByte() != -1)
            throw new InvalidDataException("ZIP entry size mismatch.");
        return data;
    }

    static void ConvertSlots(ZipArchive zip, string staged)
    {
        if (zip.Entries.Count > 1024 || zip.Entries.Sum(e => e.Length) > 256L * 1024 * 1024)
            throw new InvalidDataException("Save export is too large.");
        var files = new Dictionary<string, ZipArchiveEntry>(StringComparer.OrdinalIgnoreCase);
        foreach (var e in zip.Entries)
        {
            string key = e.FullName.Replace('\\', '/');
            if (key.EndsWith("/")) continue;
            if (files.ContainsKey(key)) throw new InvalidDataException("Duplicate ZIP entry.");
            files.Add(key, e);
        }

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        bool hasProgress = false;
        const string suffix = "/sce_sys/param.sfo";
        foreach (var pair in files)
        {
            if (!pair.Key.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)) continue;
            string folder = pair.Key.Substring(0, pair.Key.Length - suffix.Length);
            string slot = folder.Substring(folder.LastIndexOf('/') + 1);
            if (slot.StartsWith("sdimg_", StringComparison.Ordinal)) slot = slot.Substring(6);
            if (slot.Length > 31 || !Slot.IsMatch(slot)) continue;
            if (!seen.Add(slot)) throw new InvalidDataException("Duplicate save slot " + slot);
            var sfo = ReadSfo(Read(pair.Value, 65536));
            if (Text(sfo, "TITLE_ID") != Title || Text(sfo, "SAVEDATA_DIRECTORY") != slot)
                throw new InvalidDataException("Unexpected title or directory in " + slot);

            bool memory = slot.StartsWith("sce_sdmemory", StringComparison.Ordinal);
            string name = memory ? "memory.dat" : "dis.dat";
            if (!files.TryGetValue(folder + "/" + name, out var input))
                throw new InvalidDataException("Missing " + name + " in " + slot);
            byte[] data = Read(input, 616448);
            if (SaveFormat.Prepare(data, memory) && !memory) hasProgress = true;

            string output = Path.Combine(staged, slot);
            if (memory) output = Path.Combine(output, "1000");
            string metadata = memory ? output : Path.Combine(output, "sce_sys");
            Directory.CreateDirectory(metadata);
            var time = input.LastWriteTime;
            void Write(string path, byte[] bytes)
            {
                File.WriteAllBytes(path, bytes);
                File.SetLastWriteTimeUtc(path, time.UtcDateTime);
            }
            Write(Path.Combine(output, name), data);
            Write(Path.Combine(metadata, "param.bin"), MakeParam(sfo, time));
            if (memory) continue;
            if (!sfo.TryGetValue("SAVEDATA_BLOCKS", out var blocks) || blocks.Length != 8 ||
                BitConverter.ToUInt64(blocks, 0) is < 48 or > 16384)
                throw new InvalidDataException("Invalid block allocation in " + slot);
            Write(Path.Combine(metadata, "blocks.bin"), blocks);
            if (files.TryGetValue(folder + "/sce_sys/icon0.png", out var icon))
                Write(Path.Combine(metadata, "icon0.png"), Read(icon, 8 * 1024 * 1024));
        }
        if (!seen.Contains("sce_sdmemory") || !hasProgress)
            throw new InvalidDataException("Choose a decrypted PPSA26344 ZIP containing startup memory and a populated slot.");
    }

    static Dictionary<string, byte[]> ReadSfo(byte[] data)
    {
        int Word(int pos) => BitConverter.ToInt32(data, pos);
        if (data.Length < 20 || Word(0) != 0x46535000) throw new InvalidDataException("Invalid param.sfo.");
        int keys = Word(8), values = Word(12), count = Word(16);
        if (count < 1 || 20 + 16L * count > keys || keys > values || values > data.Length)
            throw new InvalidDataException("Invalid param.sfo tables.");
        var fields = new Dictionary<string, byte[]>();
        for (int i = 20; i < 20 + 16 * count; i += 16)
        {
            int key = keys + BitConverter.ToUInt16(data, i);
            int length = Word(i + 4), offset = Word(i + 12);
            if (key >= values || length < 0 || offset < 0 || offset > data.Length - values - length)
                throw new InvalidDataException("Invalid param.sfo entry.");
            int end = Array.IndexOf(data, (byte)0, key, values - key);
            if (end <= key) throw new InvalidDataException("Invalid param.sfo key.");
            var field = new byte[length];
            Array.Copy(data, values + offset, field, 0, length);
            fields.Add(Encoding.ASCII.GetString(data, key, end - key), field);
        }
        return fields;
    }

    static string Text(Dictionary<string, byte[]> sfo, string key) =>
        sfo.TryGetValue(key, out var bytes) ? Encoding.UTF8.GetString(bytes).Split('\0')[0] : "";

    static byte[] MakeParam(Dictionary<string, byte[]> sfo, DateTimeOffset time)
    {
        // SaveDataParam in src/libs/libSaveData.cpp. Leave space for NUL and alignment.
        var param = new byte[1328];
        void Put(string key, int offset, int size)
        {
            var chars = Text(sfo, key).ToCharArray();
            if (chars.Length != 0)
                Encoding.UTF8.GetEncoder().Convert(chars, 0, chars.Length, param, offset, size - 1,
                    true, out _, out _, out _);
        }
        Put("MAINTITLE", 0, 128);
        Put("SUBTITLE", 128, 128);
        Put("DETAIL", 256, 1024);
        if (sfo.TryGetValue("SAVEDATA_LIST_PARAM", out var user) && user.Length == 4) user.CopyTo(param, 1280);
        BitConverter.GetBytes(time.ToUnixTimeSeconds()).CopyTo(param, 1288);
        return param;
    }
}
