using System.IO.Compression;
using System.Net;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;

namespace D4RInstaller.Tests;

/// <summary>A temporary folder; D4R_HOME points into one, so the tests never touch the real %LOCALAPPDATA%\d4r.</summary>
internal sealed class TempDir : IDisposable
{
    public string Path { get; } = Directory.CreateTempSubdirectory("d4r-gui-test-").FullName;
    public string this[string relative] => System.IO.Path.Combine(Path, relative);

    public string Write(string relative, string text)
    {
        string path = this[relative];
        Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path)!);
        File.WriteAllText(path, text);
        return path;
    }

    public void Dispose()
    {
        try { Directory.Delete(Path, true); } catch (IOException) { }
    }

    [ModuleInitializer]
    internal static void IsolateHome()
    {
        string home = Directory.CreateTempSubdirectory("d4r-gui-home-").FullName;
        Environment.SetEnvironmentVariable("D4R_HOME", home);
        AppDomain.CurrentDomain.ProcessExit += (_, _) => { try { Directory.Delete(home, true); } catch (IOException) { } };
    }
}

/// <summary>Answers every request in memory; a missing URL is a 404.</summary>
internal sealed class FakeWeb : HttpMessageHandler
{
    public Dictionary<string, byte[]> Files { get; } = [];
    public HashSet<string> NeverAnswers { get; } = [];
    public Func<HttpRequestMessage, HttpStatusCode?>? Refuse { get; set; }
    public List<(string Url, string? Token)> Requests { get; } = [];

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        string url = request.RequestUri!.ToString();
        lock (Requests) Requests.Add((url, request.Headers.Authorization?.Parameter));
        if (NeverAnswers.Contains(url)) await Task.Delay(Timeout.Infinite, ct);
        HttpStatusCode? refused = Refuse?.Invoke(request);
        var response = new HttpResponseMessage(refused ?? (Files.ContainsKey(url) ? HttpStatusCode.OK : HttpStatusCode.NotFound)) { RequestMessage = request };
        if (response.IsSuccessStatusCode) response.Content = new ByteArrayContent(Files[url]);
        return response;
    }

    public static byte[] Zip(params (string Name, string Text)[] entries)
    {
        var memory = new MemoryStream();
        using (var zip = new ZipArchive(memory, ZipArchiveMode.Create, true))
            foreach (var (name, text) in entries)
            {
                using var writer = new StreamWriter(zip.CreateEntry(name).Open());
                writer.Write(text);
            }
        return memory.ToArray();
    }

    public static string Sha256(byte[] data) => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();
    public static byte[] Text(string text) => Encoding.UTF8.GetBytes(text);
}
