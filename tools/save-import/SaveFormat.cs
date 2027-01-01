using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;

internal static class SaveFormat
{
    // Fingerprints of the ordered 64-bit feature IDs only. No player data.
    const string Recent = "6F52A5EB6D1A3DFDDBB0E17EFDF52A245DCC4452415FB5CD1221C90DAA1C85C9";
    const string Native = "E281B3FD52A073A6EE7ABAFDAB560787DC8BD3A5F464EAA30C50BF836F803EB3";
    const string Legacy = "94508EDD5C450A35AACF5C00BD2202EE260E2A4F4C73400DCA3F46F64D1C7BA4";
    const int Header = 20;
    const int Version = 0x150;

    static uint Sum(byte[] data, int end)
    {
        uint sum = (uint)(Version + end);
        for (int i = 16; i < end; i++) sum = unchecked(sum + data[i]);
        return sum;
    }

    static string Registry(byte[] data, int count)
    {
        using var sha = SHA256.Create();
        return BitConverter.ToString(sha.ComputeHash(data, Header, count * 8)).Replace("-", "");
    }

    // The second inventory table starts with 48 entries and a length-prefixed name.
    static readonly byte[] Inventory = Encoding.ASCII.GetBytes("\x30\0\0\0\x0b\0\0\0ArrowNormal");
    static readonly byte[] BeforeTable = Encoding.ASCII.GetBytes("\0\0\0\0\x03\0\0\0Nil" + new string('\0', 12));

    static int SecondTable(byte[] data, int end)
    {
        int found = 0, offset = 0;
        for (int i = Header + 139 * 8; i <= end - Inventory.Length; i++)
        {
            if (data[i] != Inventory[0]) continue;
            int j = 1;
            while (j < Inventory.Length && data[i + j] == Inventory[j]) j++;
            if (j == Inventory.Length) { found++; offset = i; }
        }
        if (found != 2 || offset < Header + 139 * 8 + BeforeTable.Length) throw new InvalidDataException("Unrecognized inventory layout.");
        return offset;
    }

    internal static bool Prepare(byte[] data, bool memory)
    {
        if (data.Length != 616448 && data.Length != 585728)
            throw new InvalidDataException("Unexpected save size. Choose a decrypted PS5 export.");
        if (Array.TrueForAll(data, b => b == 0))
        {
            if (memory) throw new InvalidDataException("The startup save is empty.");
            return false;
        }

        int end = BitConverter.ToInt32(data, 8);
        int count = BitConverter.ToInt32(data, 16);
        if (BitConverter.ToInt32(data, 0) != Version || count < 1 || count > 139 ||
            end < Header + count * 8 + 4 || end > data.Length ||
            BitConverter.ToUInt32(data, end - 4) != 0xdeadfeed ||
            BitConverter.ToUInt32(data, 12) != Sum(data, end))
            throw new InvalidDataException("Invalid or unsupported save header, end marker or checksum.");

        string registry = Registry(data, count);
        if (registry == Native || (registry == Legacy && !memory)) return true;
        if (registry != Recent || data.Length != 616448)
            throw new InvalidDataException("Unknown save revision. This importer targets 02.002.000.");

        int table = SecondTable(data, end);
        // Only handle the observed empty extension, 'Nil' record and trailing zero.
        // Dropping populated fields could silently discard progress.
        int extension = table - BeforeTable.Length;
        for (int i = 0; i < BeforeTable.Length; i++)
            if (data[extension + i] != BeforeTable[i])
                throw new InvalidDataException("Unsupported data before the second inventory.");
        if (data[end - 5] != 0) throw new InvalidDataException("Unsupported save trailer.");

        // Compact in place from left to right. The write cursor never passes the read cursor.
        int write = Header + 135 * 8;
        void Keep(int start, int stop)
        {
            Array.Copy(data, start, data, write, stop - start);
            write += stop - start;
        }
        Keep(Header + 136 * 8, Header + 137 * 8); // Skip feature IDs 135, 137 and 138.
        Keep(Header + 139 * 8, extension);
        Keep(extension + 4, end - 5); // Omit four zero bytes before the Nil record.
        Keep(end - 4, end);           // Omit one byte before the end marker.
        end = write;
        Array.Clear(data, end, data.Length - end);
        BitConverter.GetBytes(136).CopyTo(data, 16);
        BitConverter.GetBytes(end).CopyTo(data, 8);
        BitConverter.GetBytes(Sum(data, end)).CopyTo(data, 12);
        if (Registry(data, 136) != Native) throw new InvalidDataException("Invalid converted registry.");
        return true;
    }
}
