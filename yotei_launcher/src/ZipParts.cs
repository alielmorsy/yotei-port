using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;

namespace Yotei;

/// One file inside a zip on a server, as the zip's directory describes it. At: where its local header is.
public sealed record ZipPart(uint Crc, int Method, int Packed, int Size, long At);

/// Reads single files out of a large zip on a server: the end record, the directory, then only what is asked for. No zip64.
public static class ZipParts
{
    const int Largest = 64 << 20; // no file or directory taken from a zip is larger

    static int U16(byte[] d, int at) => BinaryPrimitives.ReadUInt16LittleEndian(d.AsSpan(at));
    static uint U32(byte[] d, int at) => BinaryPrimitives.ReadUInt32LittleEndian(d.AsSpan(at));
    static InvalidDataException Wrong(Remote zip) => new(Tr("fault.notAsDescribed", zip.Name));

    public static async Task<Dictionary<string, ZipPart>> List(Remote zip, CancellationToken stop)
    {
        var length = (int)Math.Min(zip.Size, 22 + 0xFFFF);
        var tail = await Downloads.Part(zip, zip.Size - length, length, null, stop);
        var end = tail.Length - 22;
        while (end >= 0 && !(U32(tail, end) == 0x06054b50 && end + 22 + U16(tail, end + 20) == tail.Length)) end--;
        if (end < 0) throw Wrong(zip);
        long size = U32(tail, end + 12), at = U32(tail, end + 16), inTail = at - (zip.Size - length);
        if (size is 0 or > Largest || at + size > zip.Size) throw Wrong(zip);
        var list = inTail >= 0 && inTail + size <= tail.Length ? tail[(int)inTail..(int)(inTail + size)] : await Downloads.Part(zip, at, (int)size, null, stop);
        var found = new Dictionary<string, ZipPart>(StringComparer.Ordinal);
        for (var i = 0; i + 46 <= list.Length && U32(list, i) == 0x02014b50;)
        {
            int name = U16(list, i + 28), next = i + 46 + name + U16(list, i + 30) + U16(list, i + 32);
            uint packed = U32(list, i + 20), whole = U32(list, i + 24);
            if (next > list.Length) throw Wrong(zip);
            if (packed <= Largest && whole <= Largest)
                found.TryAdd(Encoding.UTF8.GetString(list, i + 46, name), new(U32(list, i + 16), U16(list, i + 10), (int)packed, (int)whole, U32(list, i + 42)));
            i = next;
        }
        return found;
    }

    /// The content of one file, with the size and checksum of the directory.
    public static async Task<byte[]> Get(Remote zip, ZipPart part, Action<int>? progress, CancellationToken stop)
    {
        if (part.Packed == 0 || part.Method is not (0 or 8) || part.At + 30 > zip.Size) throw Wrong(zip);
        // The local header can have other lengths than the directory's, so the data's place is taken from it.
        var head = await Downloads.Part(zip, part.At, 30, null, stop);
        var from = part.At + 30 + U16(head, 26) + U16(head, 28);
        if (U32(head, 0) != 0x04034b50 || from + part.Packed > zip.Size) throw Wrong(zip);
        var data = await Downloads.Part(zip, from, part.Packed, progress, stop);
        if (part.Method == 8)
        {
            var whole = new byte[part.Size + 1];
            using var inflate = new DeflateStream(new MemoryStream(data), CompressionMode.Decompress);
            int n;
            try { n = inflate.ReadAtLeast(whole, whole.Length, false); } catch (InvalidDataException) { throw Wrong(zip); }
            data = whole[..n];
        }
        if (data.Length != part.Size || Crc32(data) != part.Crc) throw Wrong(zip);
        return data;
    }

    public static uint Crc32(ReadOnlySpan<byte> data)
    {
        var crc = ~0u;
        foreach (var b in data)
        {
            crc ^= b;
            for (var i = 0; i < 8; i++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1)));
        }
        return ~crc;
    }
}
