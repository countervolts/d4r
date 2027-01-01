using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace D4RInstaller;

internal enum ReleaseChannel
{
    Stable,
    Nightly,
    Custom
}

internal enum ReleaseKind
{
    GitHubAsset,
    DirectUrl,
    LocalZip,
    LocalFolder
}

internal sealed record ReleaseInfo(
    ReleaseChannel Channel,
    ReleaseKind Kind,
    string Tag,
    string Title,
    DateTimeOffset PublishedAt,
    string HtmlUrl,
    string AssetName,
    string DownloadUrl,
    long AssetSizeBytes,
    string? Sha256Url,
    string? ApiAssetUrl = null,
    bool IsPrivateAuth = false)
{
    /// <summary>A download without a published checksum: the tool runs it, but says that it could not verify it.</summary>
    public bool IsUnverifiable => Kind is ReleaseKind.GitHubAsset or ReleaseKind.DirectUrl && string.IsNullOrEmpty(Sha256Url);
    public double SizeMb => AssetSizeBytes / (1024.0 * 1024.0);
    public string ShortLabel => Channel switch
    {
        ReleaseChannel.Stable => Tag,
        ReleaseChannel.Nightly => Tag.Replace("windows.asi.", "nightly ").Replace("windows.", "nightly "),
        _ => Tag
    };
    public string VersionListLabel(bool isLatest)
    {
        string date = PublishedAt > DateTimeOffset.MinValue ? PublishedAt.ToLocalTime().ToString("yyyy-MM-dd") : "";
        return !string.IsNullOrEmpty(date)
            ? $"{ShortLabel} · {date}{(IsPrivateAuth ? " 🔒" : "")}"
            : $"{ShortLabel}{(IsPrivateAuth ? " 🔒" : "")}";
    }
}

internal sealed record LocalVersionInfo(string? Version, string? Channel, string? PublishedDate, string? SourceId = null);

internal enum InstallMode
{
    Universal,
    Classic
}

internal sealed class GuiSettings
{
    public string? CustomSource { get; set; }
    public string? Theme { get; set; }
    public string? InstallMode { get; set; }
    public string? AcceptedNvidiaKey { get; set; }
    public string? AcceptedFsrRrKey { get; set; }
    public string? AcceptedOptiPatcherKey { get; set; }
    public string? AcceptedStreamlineKey { get; set; }

    private static string PathFor(string cacheDir) => Path.Combine(cacheDir, ".d4r-gui.json");

    public static GuiSettings Load(string cacheDir)
    {
        try
        {
            string path = PathFor(cacheDir);
            if (File.Exists(path))
                return JsonSerializer.Deserialize<GuiSettings>(File.ReadAllText(path)) ?? new GuiSettings();
        }
        catch { /* ignore */ }
        return new GuiSettings();
    }

    public void Save(string cacheDir)
    {
        try
        {
            Directory.CreateDirectory(cacheDir);
            File.WriteAllText(PathFor(cacheDir), JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true }));
        }
        catch { /* non-fatal */ }
    }
}

internal static partial class ReleaseChecker
{
    private const string StableRepo = "countervolts/d4r";
    private const string NightlyRepo = "countervolts/d4r-nightly";
    private const string MarkerFileName = ".d4r-version";
    private const string ReleasesCacheFileName = ".d4r-releases-cache.json";

    internal static HttpClient Http { get; set; } = CreateClient(TimeSpan.FromSeconds(10), maxConns: 4);   // settable for the tests
    internal static HttpClient DownloadHttp { get; set; } = CreateClient(Timeout.InfiniteTimeSpan, maxConns: 20);
    private static string? _cachedGhToken;
    private static bool _ghTokenChecked;

    private static HttpClient CreateClient(TimeSpan timeout, int maxConns)
    {
        var client = new HttpClient(CreateHandler(maxConns)) { Timeout = timeout };
        client.DefaultRequestHeaders.UserAgent.ParseAdd("d4r-installer-gui/1.0");
        client.DefaultRequestHeaders.Accept.ParseAdd("application/vnd.github+json");
        return client;
    }

    // Uses the proxy variables or else the Windows proxy settings (the default), as install.ps1's downloads do
    internal static SocketsHttpHandler CreateHandler(int maxConns) =>
        new()
        {
            ConnectTimeout = TimeSpan.FromSeconds(6),
            PooledConnectionLifetime = TimeSpan.FromMinutes(5),
            MaxConnectionsPerServer = maxConns,
            EnableMultipleHttp2Connections = true,
            AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate | DecompressionMethods.Brotli
        };

    private static readonly object ReleasesCacheLock = new();

    public static void SaveReleasesCache(string cacheDir, ReleaseChannel channel, IReadOnlyList<ReleaseInfo> releases)
    {
        if (channel == ReleaseChannel.Custom || releases.Count == 0) return;
        lock (ReleasesCacheLock)
        {
            try
            {
                Directory.CreateDirectory(cacheDir);
                string path = Path.Combine(cacheDir, ReleasesCacheFileName);
                var map = new Dictionary<string, List<ReleaseInfo>>(StringComparer.OrdinalIgnoreCase);
                if (File.Exists(path))
                {
                    try
                    {
                        map = JsonSerializer.Deserialize<Dictionary<string, List<ReleaseInfo>>>(File.ReadAllText(path))
                              ?? new Dictionary<string, List<ReleaseInfo>>(StringComparer.OrdinalIgnoreCase);
                    }
                    catch { /* overwrite corrupted cache */ }
                }
                map[channel.ToString()] = releases.ToList();
                File.WriteAllText(path, JsonSerializer.Serialize(map));
            }
            catch { /* non-fatal */ }
        }
    }

    public static IReadOnlyList<ReleaseInfo> LoadReleasesCache(string cacheDir, ReleaseChannel channel)
    {
        if (channel == ReleaseChannel.Custom) return [];
        lock (ReleasesCacheLock)
        {
            try
            {
                string path = Path.Combine(cacheDir, ReleasesCacheFileName);
                if (!File.Exists(path)) return [];
                var map = JsonSerializer.Deserialize<Dictionary<string, List<ReleaseInfo>>>(File.ReadAllText(path));
                if (map != null && map.TryGetValue(channel.ToString(), out var list) && list != null)
                    return list;
            }
            catch { /* ignore */ }
        }
        return [];
    }

    public static LocalVersionInfo ReadLocalVersion(InstallEnvironment env)
    {
        string markerPath = Path.Combine(env.CacheDir, MarkerFileName);
        if (File.Exists(markerPath))
        {
            try
            {
                var parts = File.ReadAllText(markerPath).Trim().Split('|');
                if (parts.Length >= 2 && !string.IsNullOrWhiteSpace(parts[1]))
                    return new LocalVersionInfo(parts[1], parts[0], parts.Length >= 3 ? parts[2] : null, parts.Length >= 4 ? parts[3] : null);
            }
            catch { /* ignore */ }
        }

        string[] versionFiles =
        [
            Path.Combine(env.RuntimeDir, "VERSION"),
            Path.Combine(env.InstallerRoot, "VERSION"),
            Path.Combine(env.InstallerRoot, "packaging", "VERSION")
        ];
        foreach (var path in versionFiles)
        {
            if (File.Exists(path))
            {
                try
                {
                    string v = File.ReadAllText(path).Trim();
                    if (!string.IsNullOrWhiteSpace(v))
                        return new LocalVersionInfo(v, "stable", null);
                }
                catch { /* ignore */ }
            }
        }

        return new LocalVersionInfo(null, null, null);
    }

    public static void SaveLocalVersion(string cacheDir, ReleaseInfo release)
    {
        try
        {
            Directory.CreateDirectory(cacheDir);
            string text = $"{ChannelId(release.Channel)}|{release.Tag}|{release.PublishedAt:yyyy-MM-dd}|{SourceId(release)}";
            File.WriteAllText(Path.Combine(cacheDir, MarkerFileName), text);
        }
        catch { /* non-fatal */ }
    }

    private static string ChannelId(ReleaseChannel channel) => channel switch
    {
        ReleaseChannel.Stable => "stable",
        ReleaseChannel.Nightly => "nightly",
        _ => "custom"
    };

    /// <summary>
    /// Names the place a release comes from. Custom sources get a hash of their address, because a fork can publish
    /// the same tag and file name as the official repository (and an address may hold a token, so it is not stored).
    /// </summary>
    public static string SourceId(ReleaseInfo release) =>
        release.Channel == ReleaseChannel.Custom
            ? "custom-" + Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(release.DownloadUrl)))[..12].ToLowerInvariant()
            : ChannelId(release.Channel);

    /// <summary>The only place that decides where a release is downloaded and extracted.</summary>
    public static string GetWorkDir(string releasesRoot, ReleaseInfo release) =>
        Path.Combine(releasesRoot, SourceId(release), SanitizeFolderName(release.Tag));

    /// <summary>Same version from the same source. A VERSION file or an older marker names only the channel.</summary>
    public static bool IsInstalled(ReleaseInfo release, LocalVersionInfo local) =>
        !string.IsNullOrWhiteSpace(local.Version) &&
        string.Equals(local.Version.Trim().TrimStart('v', 'V'), release.Tag.Trim().TrimStart('v', 'V'), StringComparison.OrdinalIgnoreCase) &&
        string.Equals(local.SourceId ?? local.Channel, SourceId(release), StringComparison.OrdinalIgnoreCase);

    public static bool IsNewerThanLocal(ReleaseInfo latest, LocalVersionInfo local)
    {
        if (latest.Channel == ReleaseChannel.Custom)
            return !string.Equals(local.Version, latest.Tag, StringComparison.OrdinalIgnoreCase);

        if (string.IsNullOrWhiteSpace(local.Version))
            return true;

        string localNorm = local.Version.Trim().TrimStart('v', 'V');
        string latestNorm = latest.Tag.Trim().TrimStart('v', 'V');

        if (string.Equals(localNorm, latestNorm, StringComparison.OrdinalIgnoreCase))
            return false;

        if (latest.Channel == ReleaseChannel.Stable)
        {
            if (TryParseVersion(latestNorm, out var latestVer, out string latestSuffix) &&
                TryParseVersion(localNorm, out var localVer, out string localSuffix))
            {
                int cmp = latestVer.CompareTo(localVer);
                if (cmp != 0) return cmp > 0;
                bool latestPre = IsPreReleaseSuffix(latestSuffix);
                bool localPre = IsPreReleaseSuffix(localSuffix);
                if (latestPre != localPre) return !latestPre;
                return string.Compare(latestSuffix, localSuffix, StringComparison.OrdinalIgnoreCase) > 0;
            }
            return !string.Equals(local.Channel, "stable", StringComparison.OrdinalIgnoreCase) ||
                   !string.Equals(localNorm, latestNorm, StringComparison.OrdinalIgnoreCase);
        }

        if (!string.IsNullOrWhiteSpace(local.PublishedDate) &&
            DateTimeOffset.TryParse(local.PublishedDate, out var localDate))
            return latest.PublishedAt.Date > localDate.Date;

        return true;
    }

    private static bool IsPreReleaseSuffix(string suffix) =>
        !string.IsNullOrEmpty(suffix) &&
        (suffix.StartsWith('-') || suffix.Contains("alpha", StringComparison.OrdinalIgnoreCase) ||
         suffix.Contains("beta", StringComparison.OrdinalIgnoreCase) || suffix.Contains("rc", StringComparison.OrdinalIgnoreCase));

    private static bool TryParseVersion(string text, out Version version, out string suffix)
    {
        version = new Version(0, 0);
        suffix = "";
        var match = SemVerRegex().Match(text);
        if (!match.Success) return false;
        int major = int.Parse(match.Groups[1].Value);
        int minor = int.Parse(match.Groups[2].Value);
        int patch = match.Groups[3].Success ? int.Parse(match.Groups[3].Value) : 0;
        version = new Version(major, minor, patch);
        suffix = match.Groups[4].Value;
        return true;
    }

    public static Task<IReadOnlyList<ReleaseInfo>> FetchWindowsReleasesAsync(ReleaseChannel channel, CancellationToken ct = default) =>
        channel switch
        {
            ReleaseChannel.Stable => FetchGitHubReleasesAsync(channel, StableRepo, token: null, ct),
            ReleaseChannel.Nightly => FetchGitHubReleasesAsync(channel, NightlyRepo, token: null, ct),
            _ => Task.FromResult<IReadOnlyList<ReleaseInfo>>([])
        };

    public static async Task<IReadOnlyList<ReleaseInfo>> ResolveCustomReleasesAsync(string source, string? userToken, CancellationToken ct = default)
    {
        source = source.Trim().Trim('"');
        if (string.IsNullOrWhiteSpace(source))
            return [];

        if (Directory.Exists(source))
        {
            string pkgDir = LocatePackageRoot(source) ?? source;
            string name = Path.GetFileName(pkgDir.TrimEnd('\\', '/'));
            if (string.IsNullOrEmpty(name)) name = pkgDir;
            return [new ReleaseInfo(
                ReleaseChannel.Custom, ReleaseKind.LocalFolder, $"local ({name})", name,
                Directory.GetLastWriteTimeUtc(pkgDir), pkgDir, name, pkgDir, 0, null)];
        }

        if (File.Exists(source) && source.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
        {
            var fi = new FileInfo(source);
            return [new ReleaseInfo(
                ReleaseChannel.Custom, ReleaseKind.LocalZip, Path.GetFileNameWithoutExtension(fi.Name), fi.Name,
                fi.LastWriteTimeUtc, fi.DirectoryName ?? "", fi.Name, fi.FullName, fi.Length, null)];
        }

        if (Uri.TryCreate(source, UriKind.Absolute, out var uri) &&
            (uri.Scheme == Uri.UriSchemeHttps || uri.Scheme == Uri.UriSchemeHttp))
        {
            if (uri.Host.Equals("github.com", StringComparison.OrdinalIgnoreCase))
            {
                var segments = uri.AbsolutePath.Trim('/').Split('/', StringSplitOptions.RemoveEmptyEntries);
                if (segments.Length >= 2 && !source.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
                {
                    string owner = segments[0];
                    string repo = segments[1].Replace(".git", "");
                    string slug = $"{owner}/{repo}";

                    // Branch URL: https://github.com/owner/repo/tree/<branch>
                    if (segments.Length >= 4 && string.Equals(segments[2], "tree", StringComparison.OrdinalIgnoreCase))
                    {
                        string branch = string.Join("/", segments.Skip(3));
                        return [BranchArchiveRelease(slug, branch)];
                    }

                    // Tag URL: https://github.com/owner/repo/releases/tag/<tag>
                    var releases = await FetchGitHubReleasesAsync(ReleaseChannel.Custom, slug, userToken, ct).ConfigureAwait(false);
                    if (segments.Length >= 5 &&
                        string.Equals(segments[2], "releases", StringComparison.OrdinalIgnoreCase) &&
                        string.Equals(segments[3], "tag", StringComparison.OrdinalIgnoreCase))
                    {
                        string targetTag = Uri.UnescapeDataString(segments[4]);
                        var exact = releases.Where(r => string.Equals(r.Tag, targetTag, StringComparison.OrdinalIgnoreCase)).ToList();
                        if (exact.Count > 0) return exact;
                    }
                    return releases;
                }
            }

            string fileName = Path.GetFileName(uri.LocalPath);
            if (string.IsNullOrWhiteSpace(fileName)) fileName = "d4r-custom.zip";
            return [new ReleaseInfo(
                ReleaseChannel.Custom, ReleaseKind.DirectUrl, Path.GetFileNameWithoutExtension(fileName), fileName,
                DateTimeOffset.UtcNow, source, fileName, source, 0, null)];
        }

        // Branch shorthand: owner/repo@branch
        var branchMatch = RepoBranchRegex().Match(source);
        if (branchMatch.Success)
            return [BranchArchiveRelease(branchMatch.Groups[1].Value, branchMatch.Groups[2].Value)];

        if (RepoSlugRegex().IsMatch(source))
            return await FetchGitHubReleasesAsync(ReleaseChannel.Custom, source, userToken, ct).ConfigureAwait(false);

        throw new InvalidDataException("Enter owner/repo, owner/repo@branch, a GitHub URL, a .zip URL, or a local path.");
    }

    private static ReleaseInfo BranchArchiveRelease(string repoSlug, string branch)
    {
        string cleanSlug = repoSlug.Trim().Trim('/');
        if (cleanSlug.EndsWith(".git", StringComparison.OrdinalIgnoreCase))
            cleanSlug = cleanSlug[..^4];

        string decoded = Uri.UnescapeDataString(branch.Trim().Trim('/'));
        string safeBranch = decoded;
        string encodedBranch = string.Join("/", decoded.Split('/', StringSplitOptions.RemoveEmptyEntries)
            .Select(Uri.EscapeDataString));

        string zipUrl = $"https://github.com/{cleanSlug}/archive/refs/heads/{encodedBranch}.zip";
        string repoName = cleanSlug.Split('/').Last();
        string fileName = $"{repoName}-{safeBranch.Replace('/', '-').Replace(' ', '-')}.zip";
        string tag = $"{cleanSlug}@{safeBranch}";
        return new ReleaseInfo(
            ReleaseChannel.Custom, ReleaseKind.DirectUrl, tag, $"{cleanSlug} ({safeBranch})",
            DateTimeOffset.UtcNow, $"https://github.com/{cleanSlug}/tree/{encodedBranch}",
            fileName, zipUrl, 0, null);
    }

    internal sealed record ForkEntry(string FullName, int Stars, string Description);

    public static async Task<IReadOnlyList<ForkEntry>> FetchForksAsync(string repoSlug = StableRepo, CancellationToken ct = default)
    {
        string url = $"https://api.github.com/repos/{repoSlug}/forks?sort=stargazers&per_page=15";
        string? token = ResolveToken(null, allowGhFallback: false);
        HttpResponseMessage resp = await SendGitHubGetAsync(url, token, ct).ConfigureAwait(false);
        if (!string.IsNullOrWhiteSpace(token) && IsRefused(resp))
        {
            resp.Dispose();
            resp = await SendGitHubGetAsync(url, null, ct).ConfigureAwait(false);
        }

        using (resp)
        {
            if (!resp.IsSuccessStatusCode)
                throw new InvalidOperationException($"GitHub forks lookup failed ({(int)resp.StatusCode}).");

            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false));
            if (doc.RootElement.ValueKind != JsonValueKind.Array)
                return [];

            var list = new List<ForkEntry>();
            foreach (var el in doc.RootElement.EnumerateArray())
            {
                string fullName = el.TryGetProperty("full_name", out var fn) ? (fn.GetString() ?? "") : "";
                if (string.IsNullOrWhiteSpace(fullName)) continue;
                int stars = el.TryGetProperty("stargazers_count", out var st) && st.TryGetInt32(out int sv) ? sv : 0;
                string desc = el.TryGetProperty("description", out var ds) && ds.ValueKind == JsonValueKind.String ? (ds.GetString() ?? "") : "";
                list.Add(new ForkEntry(fullName, stars, desc));
            }
            return list;
        }
    }

    private static async Task<IReadOnlyList<ReleaseInfo>> FetchGitHubReleasesAsync(
        ReleaseChannel channel,
        string repoSlug,
        string? token,
        CancellationToken ct)
    {
        string url = $"https://api.github.com/repos/{repoSlug}/releases?per_page=30";
        string? effectiveToken = ResolveToken(token, allowGhFallback: false);
        bool usedAuth = !string.IsNullOrWhiteSpace(effectiveToken);

        HttpResponseMessage resp = await SendGitHubGetAsync(url, effectiveToken, ct).ConfigureAwait(false);

        // An expired GH_TOKEN / GITHUB_TOKEN is refused even for a public repository
        if (usedAuth && string.IsNullOrWhiteSpace(token) && IsRefused(resp))
        {
            resp.Dispose();
            effectiveToken = null;
            usedAuth = false;
            resp = await SendGitHubGetAsync(url, null, ct).ConfigureAwait(false);
        }

        if (IsRefused(resp) && !usedAuth && channel == ReleaseChannel.Custom)
        {
            string? ghToken = ResolveToken(null, allowGhFallback: true);
            if (!string.IsNullOrWhiteSpace(ghToken))
            {
                resp.Dispose();
                effectiveToken = ghToken;
                usedAuth = true;
                resp = await SendGitHubGetAsync(url, effectiveToken, ct).ConfigureAwait(false);
            }
        }

        // Stable and Nightly are public: their files need no token, only the release list may use one (for the rate limit)
        bool downloadWithAuth = usedAuth && channel == ReleaseChannel.Custom;

        using (resp)
        {
            if (resp.StatusCode == HttpStatusCode.NotFound)
                throw new InvalidDataException($"Repository or releases not found: {repoSlug} (for private repos, sign in with gh CLI or provide a token).");
            if (resp.StatusCode is HttpStatusCode.Forbidden or HttpStatusCode.TooManyRequests)
            {
                string remaining = resp.Headers.TryGetValues("X-RateLimit-Remaining", out var vals) ? vals.FirstOrDefault() ?? "" : "";
                if (remaining == "0" || resp.StatusCode == HttpStatusCode.TooManyRequests)
                    throw new InvalidDataException("GitHub API rate limit reached (60/hr). Try again later or add a token.");
                throw new InvalidDataException($"GitHub returned {(int)resp.StatusCode} ({resp.ReasonPhrase}).");
            }
            resp.EnsureSuccessStatusCode();

            await using var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
            using var doc = await JsonDocument.ParseAsync(stream, cancellationToken: ct).ConfigureAwait(false);

            var list = new List<ReleaseInfo>();
            foreach (var rel in doc.RootElement.EnumerateArray())
            {
                if (rel.TryGetProperty("draft", out var draftProp) && draftProp.GetBoolean())
                    continue;

                string tag = rel.TryGetProperty("tag_name", out var tagProp) ? tagProp.GetString() ?? "" : "";
                string title = rel.TryGetProperty("name", out var nameProp) ? nameProp.GetString() ?? tag : tag;
                string htmlUrl = rel.TryGetProperty("html_url", out var htmlProp) ? htmlProp.GetString() ?? "" : "";
                DateTimeOffset published = DateTimeOffset.MinValue;
                if (rel.TryGetProperty("published_at", out var pubProp) &&
                    DateTimeOffset.TryParse(pubProp.GetString(), out var parsedPub))
                    published = parsedPub;

                if (!rel.TryGetProperty("assets", out var assetsProp) || assetsProp.ValueKind != JsonValueKind.Array)
                    continue;

                string? chosenName = null;
                string? chosenUrl = null;
                string? chosenApiUrl = null;
                long chosenSize = 0;
                bool chosenIsAsi = false;
                var shaMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

                foreach (var asset in assetsProp.EnumerateArray())
                {
                    string name = asset.TryGetProperty("name", out var an) ? an.GetString() ?? "" : "";
                    string dlUrl = asset.TryGetProperty("browser_download_url", out var au) ? au.GetString() ?? "" : "";
                    string apiUrl = asset.TryGetProperty("url", out var apiU) ? apiU.GetString() ?? "" : "";
                    long size = asset.TryGetProperty("size", out var asz) ? asz.GetInt64() : 0;

                    if (name.EndsWith(".sha256", StringComparison.OrdinalIgnoreCase))
                    {
                        shaMap[name[..^7]] = downloadWithAuth && !string.IsNullOrEmpty(apiUrl) ? apiUrl : dlUrl;
                        continue;
                    }

                    if (!name.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
                        continue;

                    if (!name.Contains("win", StringComparison.OrdinalIgnoreCase) && channel != ReleaseChannel.Custom)
                        continue;

                    if (channel == ReleaseChannel.Custom &&
                        !name.Contains("win", StringComparison.OrdinalIgnoreCase) &&
                        (name.Contains("linux", StringComparison.OrdinalIgnoreCase) ||
                         name.Contains("macos", StringComparison.OrdinalIgnoreCase) ||
                         name.Contains("darwin", StringComparison.OrdinalIgnoreCase) ||
                         name.Contains("osx", StringComparison.OrdinalIgnoreCase) ||
                         name.Contains("source", StringComparison.OrdinalIgnoreCase)))
                        continue;

                    if (channel == ReleaseChannel.Custom && size < 1024 * 1024)
                        continue;

                    bool isArm64 = name.Contains("arm64", StringComparison.OrdinalIgnoreCase);
                    bool chosenIsArm64 = chosenName?.Contains("arm64", StringComparison.OrdinalIgnoreCase) == true;
                    bool isAsi = name.Contains("-asi", StringComparison.OrdinalIgnoreCase);
                    bool isWin = name.Contains("win", StringComparison.OrdinalIgnoreCase);
                    bool better = chosenName == null ||
                                  (isWin && !chosenName.Contains("win", StringComparison.OrdinalIgnoreCase)) ||
                                  (!isArm64 && chosenIsArm64) ||
                                  (isAsi && !chosenIsAsi && isWin && !isArm64);

                    if (better)
                    {
                        chosenName = name;
                        chosenUrl = dlUrl;
                        chosenApiUrl = apiUrl;
                        chosenSize = size;
                        chosenIsAsi = isAsi;
                    }
                }

                if (chosenName == null || string.IsNullOrEmpty(chosenUrl))
                    continue;

                shaMap.TryGetValue(chosenName, out string? shaUrl);
                list.Add(new ReleaseInfo(
                    channel, ReleaseKind.GitHubAsset, tag, title, published, htmlUrl,
                    chosenName, chosenUrl, chosenSize, shaUrl, chosenApiUrl, downloadWithAuth));
            }

            list.Sort((a, b) => b.PublishedAt.CompareTo(a.PublishedAt));
            return list;
        }
    }

    private static bool IsRefused(HttpResponseMessage resp) =>
        resp.StatusCode is HttpStatusCode.NotFound or HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden;

    private static async Task<HttpResponseMessage> SendGitHubGetAsync(string url, string? token, CancellationToken ct)
    {
        Exception? lastErr = null;
        for (int attempt = 0; attempt < 2; attempt++)
        {
            try
            {
                using var req = new HttpRequestMessage(HttpMethod.Get, url)
                {
                    Version = HttpVersion.Version11,
                    VersionPolicy = HttpVersionPolicy.RequestVersionOrLower
                };
                req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));
                if (!string.IsNullOrWhiteSpace(token))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                return await Http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            }
            catch (TaskCanceledException ex) when (!ct.IsCancellationRequested && attempt == 0)
            {
                lastErr = ex;
                await Task.Delay(350, ct).ConfigureAwait(false);
            }
            catch (TaskCanceledException ex) when (!ct.IsCancellationRequested)
            {
                throw new TimeoutException("The request timed out.", ex);
            }
            catch (HttpRequestException ex) when (attempt == 0)
            {
                lastErr = ex;
                await Task.Delay(350, ct).ConfigureAwait(false);
            }
        }
        throw lastErr ?? new HttpRequestException($"Request failed: {url}");
    }

    private static string? ResolveToken(string? userToken, bool allowGhFallback)
    {
        if (!string.IsNullOrWhiteSpace(userToken)) return userToken.Trim();

        string? envToken = Environment.GetEnvironmentVariable("GH_TOKEN");
        if (string.IsNullOrWhiteSpace(envToken))
            envToken = Environment.GetEnvironmentVariable("GITHUB_TOKEN");
        if (!string.IsNullOrWhiteSpace(envToken)) return envToken.Trim();

        if (!allowGhFallback) return null;
        if (_ghTokenChecked) return _cachedGhToken;
        _ghTokenChecked = true;

        try
        {
            var psi = new ProcessStartInfo("gh", "auth token")
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            if (proc == null) return null;
            var outTask = proc.StandardOutput.ReadToEndAsync();
            var errTask = proc.StandardError.ReadToEndAsync();
            if (!proc.WaitForExit(3000))
            {
                try { proc.Kill(entireProcessTree: true); } catch { /* ignore */ }
                return null;
            }
            Task.WaitAll([outTask, errTask], 1000);
            string token = outTask.IsCompletedSuccessfully ? outTask.Result.Trim() : "";
            if (proc.ExitCode == 0 && !string.IsNullOrWhiteSpace(token))
                _cachedGhToken = token;
        }
        catch { /* gh not installed or not authenticated */ }

        return _cachedGhToken;
    }

    public static string SanitizeFolderName(string tag)
    {
        var invalid = Path.GetInvalidFileNameChars();
        var sb = new StringBuilder(tag.Length);
        foreach (char c in tag)
            sb.Append(invalid.Contains(c) ? '_' : c);
        string result = sb.ToString().Trim(' ', '.');
        return string.IsNullOrEmpty(result) ? "custom" : result;
    }

    public static async Task<string> DownloadAndExtractAsync(
        ReleaseInfo release,
        string workDir,
        string? userToken,
        Action<string, double> reportProgress,
        CancellationToken ct)
    {
        try
        {
            return await DownloadAndExtractCoreAsync(release, workDir, userToken, reportProgress, ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException ex) when (!ct.IsCancellationRequested)
        {
            // HttpClient reports its own timeouts as a cancellation too
            throw new TimeoutException($"The server did not answer in time while downloading {release.AssetName} (request timed out).", ex);
        }
    }

    private static async Task<string> FetchChecksumAsync(ReleaseInfo release, string? token, CancellationToken ct)
    {
        using var req = new HttpRequestMessage(HttpMethod.Get, release.Sha256Url);
        if (release.IsPrivateAuth && !string.IsNullOrEmpty(token))
        {
            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/octet-stream"));
        }
        using var resp = await Http.SendAsync(req, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();
        return (await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false)).Trim();
    }

    private static async Task<string> DownloadAndExtractCoreAsync(
        ReleaseInfo release,
        string workDir,
        string? userToken,
        Action<string, double> reportProgress,
        CancellationToken ct)
    {
        if (release.Kind == ReleaseKind.LocalFolder)
        {
            string root = LocatePackageRoot(release.DownloadUrl) ?? release.DownloadUrl;
            InstallerLogger.Write("NET", $"Using local folder package: {root}");
            reportProgress($"Using local package {release.Tag}...", 16);
            return root;
        }

        Directory.CreateDirectory(workDir);
        string extractDir = Path.Combine(workDir, PackageDirName);

        if (release.Kind == ReleaseKind.LocalZip)
        {
            InstallerLogger.Write("NET", $"Extracting local zip: {release.DownloadUrl} -> {extractDir}");
            reportProgress($"Extracting {release.AssetName}...", 10);
            return ExtractPackage(release.DownloadUrl, workDir, HashFile(release.DownloadUrl), ct);
        }

        string zipPath = Path.Combine(workDir, release.AssetName);
        string partPath = zipPath + ".part";   // allocated at its full size, so its length says nothing
        string downloadVerb = StageTranslator.PickPhrase(["Downloading", "Fetching"]);
        reportProgress($"{downloadVerb} {release.ShortLabel}...", 3);

        string? token = release.IsPrivateAuth ? ResolveToken(userToken, allowGhFallback: true) : null;
        string requestUrl = release.IsPrivateAuth && !string.IsNullOrEmpty(release.ApiAssetUrl)
            ? release.ApiAssetUrl
            : release.DownloadUrl;

        // Reuse an already-downloaded verified archive in its release folder instead of re-downloading
        bool reuseExisting = false;
        if (File.Exists(zipPath) && release.AssetSizeBytes > 0 && new FileInfo(zipPath).Length == release.AssetSizeBytes)
        {
            if (!string.IsNullOrEmpty(release.Sha256Url))
            {
                try
                {
                    reportProgress($"Checking cached archive {release.AssetName}...", 14);
                    string expectedLine = await FetchChecksumAsync(release, token, ct).ConfigureAwait(false);
                    var shaMatch = Sha256Regex().Match(expectedLine);
                    if (shaMatch.Success)
                    {
                        string expectedHash = shaMatch.Value.ToLowerInvariant();
                        await using var fs = File.OpenRead(zipPath);
                        string actualHash = Convert.ToHexString(await SHA256.HashDataAsync(fs, ct).ConfigureAwait(false)).ToLowerInvariant();
                        reuseExisting = string.Equals(expectedHash, actualHash, StringComparison.OrdinalIgnoreCase);
                        if (reuseExisting)
                            InstallerLogger.Write("NET", $"Reusing already-downloaded archive (SHA-256 OK): {zipPath}");
                    }
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested) { throw; }
                catch (Exception ex)
                {
                    InstallerLogger.Write("NET", $"Could not verify cached archive ({ex.Message}); re-downloading.");
                }
            }
            else
            {
                reuseExisting = true;
                InstallerLogger.Write("NET", $"Reusing already-downloaded archive (size match): {zipPath}");
            }
        }

        if (reuseExisting)
        {
            string archiveHash = HashFile(zipPath);
            string? existingRoot = FindExtractedPackage(workDir, archiveHash);
            if (existingRoot != null)
            {
                InstallerLogger.Write("NET", $"Reusing already-extracted package: {existingRoot}");
                reportProgress($"Using downloaded {release.ShortLabel}...", 18);
                return existingRoot;
            }
            ct.ThrowIfCancellationRequested();
            reportProgress(StageTranslator.PickExtractMessage(), 18);
            string cachedRoot = ExtractPackage(zipPath, workDir, archiveHash, ct);
            InstallerLogger.Write("NET", $"Extracted cached {release.AssetName} -> {extractDir}");
            return cachedRoot;
        }

        InstallerLogger.Write("NET", $"Starting download: {release.AssetName} ({release.SizeMb:F1} MB) -> {zipPath}");
        var sw = Stopwatch.StartNew();

        // Try fast 16-stream parallel HTTP Range download writing directly to pre-allocated file via RandomAccess
        bool parallelDone = false;
        if (release.AssetSizeBytes >= 4 * 1024 * 1024)
        {
            try
            {
                parallelDone = await TryParallelRangeDownloadAsync(requestUrl, partPath, release, token, sw, reportProgress, ct).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested) { throw; }
            catch (Exception ex)
            {
                InstallerLogger.Write("NET", $"Parallel range download unavailable ({ex.Message}); falling back to single high-buffer stream.");
            }
        }

        if (!parallelDone)
        {
            try
            {
                await SingleStreamDownloadAsync(requestUrl, partPath, release, token, sw, reportProgress, ct).ConfigureAwait(false);
            }
            catch
            {
                try { File.Delete(partPath); } catch { /* ignore */ }
                throw;
            }
        }

        File.Move(partPath, zipPath, overwrite: true);
        sw.Stop();
        long finalBytes = File.Exists(zipPath) ? new FileInfo(zipPath).Length : 0;
        double avgMbps = sw.Elapsed.TotalSeconds > 0.05 ? (finalBytes / (1024.0 * 1024.0)) / sw.Elapsed.TotalSeconds : 0;
        InstallerLogger.Write("NET", $"Download complete: {finalBytes / (1024.0 * 1024.0):F1} MB in {sw.Elapsed.TotalSeconds:F1}s ({avgMbps:F1} MB/s, mode={(parallelDone ? "16x-range" : "single")})");

        if (!string.IsNullOrEmpty(release.Sha256Url))
        {
            reportProgress($"Checking SHA-256 for {release.ShortLabel}...", 16);
            string expectedLine = await FetchChecksumAsync(release, token, ct).ConfigureAwait(false);

            var shaMatch = Sha256Regex().Match(expectedLine);
            if (!shaMatch.Success)
                throw new InvalidDataException($"Could not parse SHA-256 checksum file for {release.AssetName}.");

            string expectedHash = shaMatch.Value.ToLowerInvariant();
            string actualHash;
            await using (var fs = File.OpenRead(zipPath))
            {
                byte[] hash = await SHA256.HashDataAsync(fs, ct).ConfigureAwait(false);
                actualHash = Convert.ToHexString(hash).ToLowerInvariant();
            }

            if (!string.Equals(expectedHash, actualHash, StringComparison.OrdinalIgnoreCase))
            {
                InstallerLogger.Write("NET", $"SHA-256 mismatch! expected={expectedHash} actual={actualHash}");
                try { File.Delete(zipPath); } catch { /* ignore */ }
                throw new InvalidDataException($"SHA-256 mismatch for {release.AssetName}. Download aborted safely.");
            }
            InstallerLogger.Write("NET", $"SHA-256 verified OK ({actualHash[..12]}...).");
        }

        ct.ThrowIfCancellationRequested();
        reportProgress(StageTranslator.PickExtractMessage(), 18);
        string packageRoot = ExtractPackage(zipPath, workDir, HashFile(zipPath), ct);
        InstallerLogger.Write("NET", $"Extracted {release.AssetName} -> {extractDir}");
        return packageRoot;
    }

    private static async Task<bool> TryParallelRangeDownloadAsync(
        string requestUrl,
        string zipPath,
        ReleaseInfo release,
        string? token,
        Stopwatch sw,
        Action<string, double> reportProgress,
        CancellationToken ct)
    {
        // Probe redirect target and Accept-Ranges support using a tiny 1-byte range request
        Uri finalUri;
        long total;
        using (var probeReq = new HttpRequestMessage(HttpMethod.Get, requestUrl)
        {
            Version = HttpVersion.Version11,
            VersionPolicy = HttpVersionPolicy.RequestVersionExact
        })
        {
            if (release.IsPrivateAuth && !string.IsNullOrEmpty(token))
            {
                probeReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                probeReq.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/octet-stream"));
            }
            probeReq.Headers.Range = new RangeHeaderValue(0, 0);
            probeReq.Headers.AcceptEncoding.Clear();
            using var probeResp = await DownloadHttp.SendAsync(probeReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            if (probeResp.StatusCode != HttpStatusCode.PartialContent || probeResp.Content.Headers.ContentRange?.Length is not long len || len <= 0)
                return false;
            finalUri = probeResp.RequestMessage?.RequestUri ?? new Uri(requestUrl);
            total = len;
        }

        const int parts = 16;
        long chunkSize = (total + parts - 1) / parts;
        long totalRead = 0;
        int lastPct = -1;
        string verb = StageTranslator.PickPhrase(["Downloading", "Fetching"]);
        bool sendAuthToFinal = release.IsPrivateAuth && !string.IsNullOrEmpty(token) &&
                               finalUri.Host.EndsWith("github.com", StringComparison.OrdinalIgnoreCase);

        // Pre-allocate destination file once and write all 16 chunks in parallel via RandomAccess (zero merge copy!)
        bool completed = false;
        using var partCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        try
        {
            using var handle = File.OpenHandle(zipPath, FileMode.Create, FileAccess.Write, FileShare.None, FileOptions.Asynchronous);
            RandomAccess.SetLength(handle, total);

            var tasks = Enumerable.Range(0, parts).Select(async idx =>
            {
                long start = idx * chunkSize;
                if (start >= total) return;
                long end = Math.Min(total - 1, start + chunkSize - 1);
                long fileOffset = start;
                long partDone = 0;
                byte[] buf = new byte[524288];

                for (int attempt = 0; attempt < 3; attempt++)
                {
                    try
                    {
                        using var req = new HttpRequestMessage(HttpMethod.Get, finalUri)
                        {
                            Version = HttpVersion.Version11,
                            VersionPolicy = HttpVersionPolicy.RequestVersionExact
                        };
                        if (sendAuthToFinal)
                        {
                            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                            req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/octet-stream"));
                        }
                        req.Headers.Range = new RangeHeaderValue(start + partDone, end);
                        req.Headers.AcceptEncoding.Clear();

                        using var resp = await DownloadHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, partCts.Token).ConfigureAwait(false);
                        if (resp.StatusCode != HttpStatusCode.PartialContent)
                            throw new IOException($"Expected 206 Partial Content for part {idx}, got {(int)resp.StatusCode}");

                        await using var net = await resp.Content.ReadAsStreamAsync(partCts.Token).ConfigureAwait(false);
                        int n;
                        while ((n = await net.ReadAsync(buf, partCts.Token).ConfigureAwait(false)) > 0)
                        {
                            await RandomAccess.WriteAsync(handle, buf.AsMemory(0, n), fileOffset + partDone, partCts.Token).ConfigureAwait(false);
                            partDone += n;
                            long cur = Interlocked.Add(ref totalRead, n);
                            double frac = Math.Clamp((double)cur / total, 0, 1);
                            int pctInt = (int)(frac * 100);
                            int prev = Volatile.Read(ref lastPct);
                            if (pctInt > prev && Interlocked.CompareExchange(ref lastPct, pctInt, prev) == prev)
                            {
                                double speed = sw.Elapsed.TotalSeconds > 0.20 ? (cur / (1024.0 * 1024.0)) / sw.Elapsed.TotalSeconds : 0;
                                double barPct = 3 + frac * 13;
                                reportProgress($"{verb} {release.ShortLabel} ({cur / (1024.0 * 1024.0):F1} / {total / (1024.0 * 1024.0):F1} MB{(speed > 0 ? $" · {speed:F1} MB/s" : "")})", barPct);
                            }
                        }
                        return;
                    }
                    catch (Exception ex) when (attempt < 2 && !partCts.IsCancellationRequested && (ex is IOException or HttpRequestException or OperationCanceledException))
                    {
                        InstallerLogger.Write("NET", $"Part {idx} transient error ({ex.Message}); retrying ({attempt + 1}/2) from offset +{partDone}");
                        await Task.Delay(250 * (attempt + 1), partCts.Token).ConfigureAwait(false);
                    }
                    catch
                    {
                        partCts.Cancel();
                        throw;
                    }
                }
            }).ToArray();

            await Task.WhenAll(tasks).ConfigureAwait(false);
            completed = true;
            return true;
        }
        finally
        {
            if (!completed)
            {
                try { if (File.Exists(zipPath)) File.Delete(zipPath); } catch { /* ignore */ }
            }
        }
    }

    private static async Task SingleStreamDownloadAsync(
        string requestUrl,
        string zipPath,
        ReleaseInfo release,
        string? token,
        Stopwatch sw,
        Action<string, double> reportProgress,
        CancellationToken ct)
    {
        using var req = new HttpRequestMessage(HttpMethod.Get, requestUrl)
        {
            Version = HttpVersion.Version11,
            VersionPolicy = HttpVersionPolicy.RequestVersionOrLower
        };
        if (release.IsPrivateAuth && !string.IsNullOrEmpty(token))
        {
            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/octet-stream"));
        }
        req.Headers.AcceptEncoding.Clear();

        using var resp = await DownloadHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();
        long total = resp.Content.Headers.ContentLength ?? release.AssetSizeBytes;
        long read = 0;

        await using var netStream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        await using var fileStream = new FileStream(zipPath, FileMode.Create, FileAccess.Write, FileShare.None, 524288, FileOptions.Asynchronous | FileOptions.SequentialScan);

        byte[] buffer = new byte[524288];
        int lastPct = -1;
        string verb = StageTranslator.PickPhrase(["Downloading", "Fetching"]);
        int n;
        while ((n = await netStream.ReadAsync(buffer, ct).ConfigureAwait(false)) > 0)
        {
            await fileStream.WriteAsync(buffer.AsMemory(0, n), ct).ConfigureAwait(false);
            read += n;
            if (total > 0)
            {
                double frac = Math.Clamp((double)read / total, 0, 1);
                int pctInt = (int)(frac * 100);
                if (pctInt != lastPct)
                {
                    lastPct = pctInt;
                    double speed = sw.Elapsed.TotalSeconds > 0.25 ? (read / (1024.0 * 1024.0)) / sw.Elapsed.TotalSeconds : 0;
                    double barPct = 3 + frac * 13;
                    reportProgress($"{verb} {release.ShortLabel} ({read / (1024.0 * 1024.0):F1} / {total / (1024.0 * 1024.0):F1} MB{(speed > 0 ? $" · {speed:F1} MB/s" : "")})", barPct);
                }
            }
        }
    }

    public static void CopyDirectoryContents(string sourceDir, string destDir, CancellationToken ct = default)
    {
        string srcRoot = Path.GetFullPath(sourceDir).TrimEnd(Path.DirectorySeparatorChar);
        Directory.CreateDirectory(destDir);
        foreach (string dir in Directory.GetDirectories(srcRoot, "*", SearchOption.AllDirectories))
        {
            ct.ThrowIfCancellationRequested();
            string rel = Path.GetRelativePath(srcRoot, dir);
            Directory.CreateDirectory(Path.Combine(destDir, rel));
        }
        foreach (string file in Directory.GetFiles(srcRoot, "*", SearchOption.AllDirectories))
        {
            ct.ThrowIfCancellationRequested();
            string rel = Path.GetRelativePath(srcRoot, file);
            string target = Path.Combine(destDir, rel);
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            if (File.Exists(target))
            {
                try
                {
                    var attrs = File.GetAttributes(target);
                    if ((attrs & FileAttributes.ReadOnly) != 0)
                        File.SetAttributes(target, attrs & ~FileAttributes.ReadOnly);
                }
                catch { /* ignore */ }
            }
            File.Copy(file, target, overwrite: true);
        }
    }

    private static void SafeDeleteDirectory(string dir)
    {
        for (int attempt = 0; attempt < 2; attempt++)
        {
            try
            {
                if (!Directory.Exists(dir)) return;
                foreach (string file in Directory.GetFiles(dir, "*", SearchOption.AllDirectories))
                {
                    try
                    {
                        var attrs = File.GetAttributes(file);
                        if ((attrs & FileAttributes.ReadOnly) != 0)
                            File.SetAttributes(file, attrs & ~FileAttributes.ReadOnly);
                    }
                    catch { /* ignore */ }
                }
                Directory.Delete(dir, true);
                return;
            }
            catch when (attempt == 0)
            {
                Thread.Sleep(150);
            }
        }
    }

    private const string PackageDirName = "pkg";
    private const string PackageMarkerName = "pkg.sha256";   // written last: the archive the complete pkg folder came from

    private static string HashFile(string path)
    {
        using var fs = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(fs)).ToLowerInvariant();
    }

    private static string? FindExtractedPackage(string workDir, string archiveHash)
    {
        string marker = Path.Combine(workDir, PackageMarkerName);
        if (!File.Exists(marker) || File.ReadAllText(marker).Trim() != archiveHash) return null;
        return LocatePackageRoot(Path.Combine(workDir, PackageDirName));
    }

    private static string ExtractPackage(string zipPath, string workDir, string archiveHash, CancellationToken ct)
    {
        string extractDir = Path.Combine(workDir, PackageDirName);
        string marker = Path.Combine(workDir, PackageMarkerName);
        File.Delete(marker);
        SafeDeleteDirectory(extractDir);
        Directory.CreateDirectory(extractDir);
        SafeExtractZip(zipPath, extractDir, ct);
        File.WriteAllText(marker, archiveHash);
        return LocatePackageRoot(extractDir) ?? UnwrapSingleFolder(extractDir);
    }

    private static string? LocatePackageRoot(string dir) =>
        InstallerEntrypoint.Discover(dir)?.RootDir;

    private static string UnwrapSingleFolder(string dir)
    {
        try
        {
            if (Directory.GetFiles(dir).Length == 0)
            {
                var subs = Directory.GetDirectories(dir);
                if (subs.Length == 1)
                    return subs[0];
            }
        }
        catch { /* ignore */ }
        return dir;
    }

    private static void SafeExtractZip(string zipPath, string destDir, CancellationToken ct)
    {
        string fullDest = Path.GetFullPath(destDir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
        using var archive = ZipFile.OpenRead(zipPath);
        foreach (var entry in archive.Entries)
        {
            ct.ThrowIfCancellationRequested();
            if (string.IsNullOrEmpty(entry.Name))
                continue;

            string outPath = Path.GetFullPath(Path.Combine(fullDest, entry.FullName));
            if (!outPath.StartsWith(fullDest, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"Refusing unsafe archive entry: {entry.FullName}");

            Directory.CreateDirectory(Path.GetDirectoryName(outPath)!);
            entry.ExtractToFile(outPath, overwrite: true);
        }
    }

    [GeneratedRegex(@"^(\d+)\.(\d+)(?:\.(\d+))?(.*)$")]
    private static partial Regex SemVerRegex();

    [GeneratedRegex(@"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")]
    private static partial Regex RepoSlugRegex();

    [GeneratedRegex(@"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@([A-Za-z0-9_./-]+)$")]
    private static partial Regex RepoBranchRegex();

    [GeneratedRegex(@"\b[0-9a-fA-F]{64}\b")]
    private static partial Regex Sha256Regex();
}
