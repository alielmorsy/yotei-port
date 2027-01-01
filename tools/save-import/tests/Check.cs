using System;
using System.IO;
using System.IO.Compression;
using System.Linq;

if (args.Length != 1) throw new ArgumentException("Supply a decrypted ZIP to test in a temporary directory.");
string root = Directory.CreateTempSubdirectory().FullName;
try
{
    File.WriteAllBytes(Path.Combine(root, "kyty_emulator.exe"), Array.Empty<byte>());
    string target = Path.Combine(root, "_SaveData", Importer.Title);
    Directory.CreateDirectory(target);
    File.WriteAllText(Path.Combine(target, "previous"), "existing");
    string backup = Importer.Install(args[0], root) ?? throw new Exception("No backup.");
    if (File.ReadAllText(Path.Combine(backup, "previous")) != "existing") throw new Exception("Backup failed.");
    string memory = Path.Combine(target, "sce_sdmemory", "1000", "memory.dat");
    byte[] data = File.ReadAllBytes(memory);
    if (BitConverter.ToInt32(data, 16) != 136 || !SaveFormat.Prepare(data, true) ||
        !data.SequenceEqual(File.ReadAllBytes(memory))) throw new Exception("Unexpected startup format.");

    string bad = Path.Combine(root, "bad.zip");
    File.Copy(args[0], bad);
    using (var zip = ZipFile.Open(bad, ZipArchiveMode.Update))
    {
        var entry = zip.Entries.First(e => e.FullName.EndsWith("memory.dat"));
        using var stream = entry.Open();
        stream.Position = 12;
        int value = stream.ReadByte();
        stream.Position = 12;
        stream.WriteByte((byte)(value ^ 1));
    }
    try
    {
        Importer.Install(bad, root);
        throw new Exception("Accepted a corrupt checksum.");
    }
    catch (InvalidDataException) { }
    if (!File.ReadAllBytes(memory).SequenceEqual(data)) throw new Exception("Changed an existing save.");
    Console.WriteLine("Import, backup, repeat conversion and checksum rejection passed.");
}
finally { Directory.Delete(root, true); }
