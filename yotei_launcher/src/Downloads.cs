using System.Net;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Yotei;

/// A file on GitHub. Hash: SHA-256 (64 digits) of a file of a release, or git's own SHA-1 (40 digits) of a file in a repository.
public sealed record Remote(string Name, long Size, string Hash, string Url);

/// GitHub cannot be asked now. Nothing is broken, so this is a quiet line and not a message.
public sealed class Offline(string text) : Exception(text);

/// Asks GitHub and fetches files. A file only gets its name after its size and hash were right.
public static class Downloads
{
    internal static string Api = "https://api.github.com/"; // the tests have their own
    internal static TimeSpan Patience = TimeSpan.FromSeconds(30); // without a single byte
    static readonly HttpClient http = Client();

    static HttpClient Client()
    {
        var client = new HttpClient { Timeout = TimeSpan.FromSeconds(20) };
        client.DefaultRequestHeaders.UserAgent.ParseAdd("YoteiLauncher");
        client.DefaultRequestHeaders.Accept.ParseAdd("application/vnd.github+json, */*");
        return client;
    }

    /// Null when there is no such thing on GitHub.
    public static async Task<JsonNode?> Ask(string path, CancellationToken stop)
    {
        try
        {
            using var answer = await http.GetAsync(Api + path, stop);
            if (answer.StatusCode == HttpStatusCode.NotFound) return null;
            if (answer.StatusCode is HttpStatusCode.Forbidden or HttpStatusCode.TooManyRequests) throw new Offline(Tr("fault.rateLimit", Again(answer.Headers)));
            if (!answer.IsSuccessStatusCode) throw new Offline(Tr("fault.github", (int)answer.StatusCode));
            return JsonNode.Parse(await answer.Content.ReadAsStringAsync(stop));
        }
        catch (Exception e) when (IsNetwork(e, stop) || e is JsonException) { throw new Offline(Tr("fault.offline")); }
    }

    static string Again(HttpResponseHeaders headers) =>
        headers.TryGetValues("x-ratelimit-reset", out var all) && long.TryParse(all.First(), out var at) && at is > 0 and < 99999999999
            ? Tr("fault.tryAfter", DateTimeOffset.FromUnixTimeSeconds(at).ToLocalTime()) : Tr("fault.tryInAnHour");

    static bool IsNetwork(Exception e, CancellationToken stop) =>
        e is HttpRequestException or HttpIOException or IOException { InnerException: SocketException } || (e is OperationCanceledException && !stop.IsCancellationRequested);

    public static async Task Fetch(Remote file, string to, Action<long>? progress, CancellationToken stop)
    {
        var part = to + ".part";
        Directory.CreateDirectory(Path.GetDirectoryName(to)!);
        try
        {
            using (var hash = Hasher(file))
            using (var quiet = CancellationTokenSource.CreateLinkedTokenSource(stop))
            using (var answer = await http.GetAsync(file.Url, HttpCompletionOption.ResponseHeadersRead, stop))
            using (var disk = File.Create(part))
            {
                answer.EnsureSuccessStatusCode();
                using var net = await answer.Content.ReadAsStreamAsync(stop);
                var buffer = new byte[1 << 17];
                long done = 0;
                while (true)
                {
                    quiet.CancelAfter(Patience);
                    var n = await net.ReadAsync(buffer, quiet.Token);
                    if (n == 0) break;
                    if ((done += n) > file.Size) break;
                    hash.AppendData(buffer, 0, n);
                    await disk.WriteAsync(buffer.AsMemory(0, n), stop);
                    progress?.Invoke(done);
                }
                if (done != file.Size || !Convert.ToHexString(hash.GetHashAndReset()).Equals(file.Hash, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException(Tr("fault.notAsDescribed", file.Name));
                disk.Flush(true);
            }
            File.Move(part, to, true);
        }
        catch (Exception e)
        {
            try { File.Delete(part); } catch (Exception x) when (x is IOException or UnauthorizedAccessException) { }
            if (IsNetwork(e, stop)) throw new Offline(Tr("fault.brokeOff", file.Name));
            throw;
        }
    }

    /// The bytes from..from+length-1 of a file that has exactly file.Size bytes. A server that would send the whole file is turned down.
    public static async Task<byte[]> Part(Remote file, long from, int length, Action<int>? progress, CancellationToken stop)
    {
        InvalidDataException Wrong() => new(Tr("fault.notAsDescribed", file.Name));
        try
        {
            using var quiet = CancellationTokenSource.CreateLinkedTokenSource(stop);
            quiet.CancelAfter(Patience);
            using var request = new HttpRequestMessage(HttpMethod.Get, file.Url);
            request.Headers.Range = new(from, from + length - 1);
            using var answer = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, quiet.Token);
            if (answer.StatusCode == HttpStatusCode.OK) throw new InvalidDataException(Tr("fault.noRanges", file.Size >> 20));
            answer.EnsureSuccessStatusCode();
            var range = answer.Content.Headers.ContentRange;
            if (answer.StatusCode != HttpStatusCode.PartialContent || range?.From != from || range.Length != file.Size) throw Wrong();
            using var net = await answer.Content.ReadAsStreamAsync(quiet.Token);
            var data = new byte[length];
            for (var done = 0; done < length;)
            {
                quiet.CancelAfter(Patience);
                var n = await net.ReadAsync(data.AsMemory(done), quiet.Token);
                if (n == 0) throw Wrong();
                done += n;
                progress?.Invoke(done);
            }
            return data;
        }
        catch (Exception e) when (IsNetwork(e, stop)) { throw new Offline(Tr("fault.brokeOff", file.Name)); }
    }

    static IncrementalHash Hasher(Remote file)
    {
        if (file.Hash.Length == 64) return IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var git = IncrementalHash.CreateHash(HashAlgorithmName.SHA1);
        git.AppendData(BlobHead(file.Size));
        return git;
    }

    static byte[] BlobHead(long size) => Encoding.ASCII.GetBytes("blob " + size + "\0");

    /// The name git gives a file with this content.
    public static string Blob(ReadOnlySpan<byte> data)
    {
        using var git = IncrementalHash.CreateHash(HashAlgorithmName.SHA1);
        git.AppendData(BlobHead(data.Length));
        git.AppendData(data);
        return Convert.ToHexString(git.GetHashAndReset()).ToLowerInvariant();
    }

    // ---- who signed a file ----
    [StructLayout(LayoutKind.Sequential)] struct TrustFile { public int size; public IntPtr path, handle, subject; }
    [StructLayout(LayoutKind.Sequential)]
    struct TrustData
    {
        public int size; public IntPtr policy, sip; public int ui, revocation, choice; public IntPtr file;
        public int action; public IntPtr state, url; public int flags, context; public IntPtr settings;
    }
    [DllImport("wintrust.dll")] static extern int WinVerifyTrust(IntPtr window, ref Guid action, ref TrustData data);

    /// The company that signed the file, or null when it is not signed, was changed afterwards or Windows does not trust the signature.
    public static string? Signer(string file)
    {
        var path = Marshal.StringToHGlobalUni(file);
        var about = Marshal.AllocHGlobal(Marshal.SizeOf<TrustFile>());
        try
        {
            Marshal.StructureToPtr(new TrustFile { size = Marshal.SizeOf<TrustFile>(), path = path }, about, false);
            // No window, no question to the certificate's maker over the network, one file.
            var data = new TrustData { size = Marshal.SizeOf<TrustData>(), ui = 2, revocation = 0, choice = 1, file = about, action = 1, flags = 0x1010 };
            var verify = new Guid("00AAC56B-CD44-11d0-8CC2-00C04FC295EE");
            var bad = WinVerifyTrust(-1, ref verify, ref data);
            data.action = 2; // free what the check opened
            WinVerifyTrust(-1, ref verify, ref data);
            if (bad != 0) return null;
            using var signer = new X509Certificate2(X509Certificate.CreateFromSignedFile(file));
            return signer.GetNameInfo(X509NameType.SimpleName, false);
        }
        catch (CryptographicException) { return null; }
        finally { Marshal.FreeHGlobal(about); Marshal.FreeHGlobal(path); }
    }
}
