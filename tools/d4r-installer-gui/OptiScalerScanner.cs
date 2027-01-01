using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.Win32;

namespace D4RInstaller;

internal sealed record DetectedOptiScalerGame(
    string GameDir,
    string DisplayName,
    string Source,         // "Steam", "Epic", "GOG", or drive root e.g. "D:\"
    string OptiDllPath,
    string PluginsDir,
    string? OptiVersion,
    bool HasD4rAsi,
    bool HasD4rIni,
    bool IsD4rUpToDate)
{
    public string DetailTooltip =>
        $"{GameDir}\nOptiScaler: {Path.GetFileName(OptiDllPath)}{(string.IsNullOrEmpty(OptiVersion) ? "" : $" ({OptiVersion})")}\nPlugins: {PluginsDir}";
}

/// <summary>TimedOut: the scan stopped at its time limit, so games may be missing.</summary>
internal sealed record OptiScalerScanResult(IReadOnlyList<DetectedOptiScalerGame> Games, bool TimedOut);

internal sealed record PluginCopyResult(bool Success, string Message, bool KeptExistingIni);

internal static partial class OptiScalerScanner
{
    private static readonly string[] OptiNames =
    [
        "dxgi.dll", "winmm.dll", "version.dll", "dbghelp.dll",
        "d3d12.dll", "wininet.dll", "winhttp.dll", "OptiScaler.asi", "OptiScaler.dll"
    ];

    private static readonly byte[] SigOptiScaler = "OptiScaler"u8.ToArray();
    private static readonly byte[] SigPluginInit = "OptiPluginInit"u8.ToArray();
    private static readonly byte[] SigRegisterProvider = "Registering provider"u8.ToArray();

    private static readonly HashSet<string> SkipDirNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "windows", "users", "programdata", "appdata", "$recycle.bin",
        "system volume information", "recovery", "perflogs", "config.msi",
        "msocache", "intel", "amd", "nvidia", "node_modules", ".git",
        "__pycache__", "redist", "_commonredist", "directx", "vcredist",
        "dotnet", "plugins", "d4r", "streamline", "shadercache", "workshop",
        "downloading", "temp", "logs", "crashreports", "saved", "screenshots"
    };

    private static readonly string[] GeneralSubRoots =
    [
        "Games",
        "Giochi",
        "PC Games",
        "My Games",
        "XboxGames",
        @"Program Files\EA Games",
        @"Program Files (x86)\EA Games",
        @"Program Files (x86)\Ubisoft\Ubisoft Game Launcher\games",
        @"Program Files\Ubisoft\Ubisoft Game Launcher\games",
        @"Ubisoft Game Launcher\games",
        @"Battle.net",
        @"Riot Games",
        @"Amazon Games\Library",
        "Heroic",
        "Modding",
        "OptiScaler"
    ];

    private static readonly TimeSpan MaxScanDuration = TimeSpan.FromMilliseconds(4500);
    private const long MaxDllScanBytes = 40L * 1024 * 1024;
    private const int MaxDepth = 4;

    public static OptiScalerScanResult Scan(string? sourceDropDir, CancellationToken ct = default)
    {
        var clock = new ScanClock(MaxScanDuration);
        var results = new List<DetectedOptiScalerGame>();
        var seenDirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var scannedRoots = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        string? srcAsiHash = null;
        if (!string.IsNullOrEmpty(sourceDropDir))
        {
            string srcAsi = Path.Combine(sourceDropDir, "plugins", "d4r.asi");
            if (File.Exists(srcAsi))
                srcAsiHash = ComputeSha256(srcAsi);
        }

        DriveInfo[] fixedDrives;
        try
        {
            fixedDrives = DriveInfo.GetDrives()
                .Where(d => d.DriveType == DriveType.Fixed && d.IsReady)
                .OrderBy(d => d.Name, StringComparer.OrdinalIgnoreCase)
                .ToArray();
        }
        catch
        {
            fixedDrives = [];
        }

        // Phase 1: Known game stores first (Steam, Epic Games, GOG) across all drives
        var phase1Roots = new List<(string Path, string Source)>();
        CollectSteamRoots(phase1Roots, fixedDrives);
        CollectEpicRoots(phase1Roots, fixedDrives);
        CollectGogRoots(phase1Roots, fixedDrives);

        foreach (var (root, source) in phase1Roots)
        {
            if (ct.IsCancellationRequested || clock.IsOver())
                break;
            string norm = NormalizePath(root);
            if (!scannedRoots.Add(norm))
                continue;
            ScanRootForOptiScaler(norm, source, MaxDepth, clock, ct, seenDirs, results, srcAsiHash);
        }

        // Phase 2: Fast, bounded general check on common game folders across every fixed drive
        var phase2Roots = new List<(string Path, string Source)>();
        foreach (var drive in fixedDrives)
        {
            string root = drive.RootDirectory.FullName;
            string driveLabel = root.TrimEnd('\\');
            foreach (var sub in GeneralSubRoots)
            {
                string candidate = Path.Combine(root, sub);
                if (SafeDirExists(candidate))
                    phase2Roots.Add((candidate, driveLabel));
            }
        }

        foreach (var (root, source) in phase2Roots)
        {
            if (ct.IsCancellationRequested || clock.IsOver())
                break;
            string norm = NormalizePath(root);
            if (!scannedRoots.Add(norm))
                continue;
            ScanRootForOptiScaler(norm, source, MaxDepth, clock, ct, seenDirs, results, srcAsiHash);
        }

        results.Sort((a, b) =>
        {
            int srcRank = SourceRank(a.Source).CompareTo(SourceRank(b.Source));
            if (srcRank != 0) return srcRank;
            return string.Compare(a.DisplayName, b.DisplayName, StringComparison.OrdinalIgnoreCase);
        });

        return new OptiScalerScanResult(results, clock.CutShort);
    }

    internal sealed class ScanClock(TimeSpan limit)
    {
        private readonly Stopwatch _watch = Stopwatch.StartNew();
        public bool CutShort { get; private set; }
        public bool IsOver() => CutShort |= _watch.Elapsed > limit;   // asked only while there is more to scan
    }

    private static int SourceRank(string source) => source switch
    {
        "Steam" => 0,
        "Epic" => 1,
        "GOG" => 2,
        _ => 3
    };

    private static void CollectSteamRoots(List<(string Path, string Source)> roots, DriveInfo[] drives)
    {
        var steamLibraries = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAddSteamBase(string? baseDir)
        {
            if (string.IsNullOrWhiteSpace(baseDir)) return;
            string norm = NormalizePath(baseDir);
            if (!SafeDirExists(norm)) return;
            steamLibraries.Add(norm);

            string vdf = Path.Combine(norm, "steamapps", "libraryfolders.vdf");
            if (!File.Exists(vdf)) return;
            try
            {
                string text = File.ReadAllText(vdf);
                foreach (Match m in SteamLibPathRegex().Matches(text))
                {
                    string lib = m.Groups[1].Value.Replace("\\\\", "\\");
                    if (SafeDirExists(lib))
                        steamLibraries.Add(NormalizePath(lib));
                }
            }
            catch { /* ignore unreadable vdf */ }
        }

        TryAddSteamBase(ReadRegString(Registry.CurrentUser, @"Software\Valve\Steam", "SteamPath"));
        TryAddSteamBase(ReadRegString(Registry.LocalMachine, @"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"));
        TryAddSteamBase(ReadRegString(Registry.LocalMachine, @"SOFTWARE\Valve\Steam", "InstallPath"));

        // Dynamic drive sweep for common Steam library locations not recorded in the registry
        foreach (var drive in drives)
        {
            string r = drive.RootDirectory.FullName;
            TryAddSteamBase(Path.Combine(r, "SteamLibrary"));
            TryAddSteamBase(Path.Combine(r, "Steam"));
            TryAddSteamBase(Path.Combine(r, @"Program Files (x86)\Steam"));
            TryAddSteamBase(Path.Combine(r, @"Program Files\Steam"));
        }

        foreach (var lib in steamLibraries)
        {
            string common = Path.Combine(lib, "steamapps", "common");
            if (!SafeDirExists(common)) continue;
            foreach (var gameDir in SafeGetDirs(common))
                roots.Add((gameDir, "Steam"));
        }
    }

    private static void CollectEpicRoots(List<(string Path, string Source)> roots, DriveInfo[] drives)
    {
        try
        {
            string programData = Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData);
            string manifestsDir = Path.Combine(programData, @"Epic\EpicGamesLauncher\Data\Manifests");
            if (SafeDirExists(manifestsDir))
            {
                foreach (var itemFile in Directory.GetFiles(manifestsDir, "*.item"))
                {
                    try
                    {
                        using var doc = JsonDocument.Parse(File.ReadAllText(itemFile));
                        if (doc.RootElement.TryGetProperty("InstallLocation", out var loc))
                        {
                            string? path = loc.GetString();
                            if (!string.IsNullOrWhiteSpace(path) && SafeDirExists(path))
                                roots.Add((path, "Epic"));
                        }
                    }
                    catch { /* ignore malformed manifest */ }
                }
            }
        }
        catch { /* ignore */ }

        foreach (var drive in drives)
        {
            string r = drive.RootDirectory.FullName;
            foreach (var rel in new[] { "Epic Games", @"Program Files\Epic Games" })
            {
                string container = Path.Combine(r, rel);
                if (!SafeDirExists(container)) continue;
                foreach (var gameDir in SafeGetDirs(container))
                    roots.Add((gameDir, "Epic"));
            }
        }
    }

    private static void CollectGogRoots(List<(string Path, string Source)> roots, DriveInfo[] drives)
    {
        foreach (var subKey in new[] { @"SOFTWARE\WOW6432Node\GOG.com\Games", @"SOFTWARE\GOG.com\Games" })
        {
            try
            {
                using var gamesKey = Registry.LocalMachine.OpenSubKey(subKey);
                if (gamesKey == null) continue;
                foreach (var name in gamesKey.GetSubKeyNames())
                {
                    try
                    {
                        using var k = gamesKey.OpenSubKey(name);
                        string? p = k?.GetValue("path") as string;
                        if (!string.IsNullOrWhiteSpace(p) && SafeDirExists(p))
                            roots.Add((p, "GOG"));
                    }
                    catch { /* ignore */ }
                }
            }
            catch { /* ignore */ }
        }

        foreach (var drive in drives)
        {
            string r = drive.RootDirectory.FullName;
            foreach (var rel in new[] { "GOG Games", @"Program Files (x86)\GOG Galaxy\Games", @"Program Files\GOG Galaxy\Games" })
            {
                string container = Path.Combine(r, rel);
                if (!SafeDirExists(container)) continue;
                foreach (var gameDir in SafeGetDirs(container))
                    roots.Add((gameDir, "GOG"));
            }
        }
    }

    private static void ScanRootForOptiScaler(
        string rootDir,
        string source,
        int maxDepth,
        ScanClock clock,
        CancellationToken ct,
        HashSet<string> seenDirs,
        List<DetectedOptiScalerGame> results,
        string? srcAsiHash)
    {
        var queue = new Queue<(string Dir, int Depth)>();
        queue.Enqueue((rootDir, 0));

        while (queue.Count > 0)
        {
            if (ct.IsCancellationRequested || clock.IsOver())
                return;

            var (dir, depth) = queue.Dequeue();

            string iniPath = Path.Combine(dir, "OptiScaler.ini");
            if (File.Exists(iniPath))
            {
                string norm = NormalizePath(dir);
                if (seenDirs.Add(norm))
                {
                    var opti = FindOptiScalerV10(norm);
                    if (opti != null && !IsD4rProxyInstall(norm, opti.Value.Path))
                    {
                        string pluginsDir = ResolvePluginsDir(norm, iniPath);
                        string targetAsi = Path.Combine(pluginsDir, "d4r.asi");
                        string targetIni = Path.Combine(pluginsDir, "d4r.ini");
                        bool hasAsi = File.Exists(targetAsi);
                        bool hasIni = File.Exists(targetIni);
                        bool upToDate = hasAsi && hasIni &&
                                        !string.IsNullOrEmpty(srcAsiHash) &&
                                        string.Equals(ComputeSha256(targetAsi), srcAsiHash, StringComparison.OrdinalIgnoreCase);

                        string displayName = DeriveGameName(norm, rootDir, source);
                        results.Add(new DetectedOptiScalerGame(
                            norm,
                            displayName,
                            source,
                            opti.Value.Path,
                            pluginsDir,
                            opti.Value.Version,
                            hasAsi,
                            hasIni,
                            upToDate));
                    }
                }
                // Don't recurse deeper inside a matched game executable directory
                continue;
            }

            if (depth >= maxDepth)
                continue;

            foreach (var sub in SafeGetDirs(dir))
            {
                string leaf = Path.GetFileName(sub);
                if (SkipDirNames.Contains(leaf))
                    continue;
                queue.Enqueue((sub, depth + 1));
            }
        }
    }

    private static (string Path, string? Version)? FindOptiScalerV10(string dir)
    {
        foreach (string name in OptiNames)
        {
            string file = Path.Combine(dir, name);
            if (!File.Exists(file)) continue;

            try
            {
                var fi = new FileInfo(file);
                if (fi.Length < 64 * 1024 || fi.Length > MaxDllScanBytes)
                    continue;

                byte[] data;
                using (var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                {
                    data = new byte[fs.Length];
                    int offset = 0;
                    while (offset < data.Length)
                    {
                        int n = fs.Read(data, offset, data.Length - offset);
                        if (n <= 0) break;
                        offset += n;
                    }
                }

                var span = data.AsSpan();
                // Same v10+ (Plugin API v3) signature used by packaging/windows/optiscaler_plugin.ps1
                if (span.IndexOf(SigOptiScaler) < 0)
                    continue;
                if (span.IndexOf(SigPluginInit) < 0 || span.IndexOf(SigRegisterProvider) < 0)
                    continue;

                string? version = ReadOptiVersion(file);
                return (file, version);
            }
            catch
            {
                // Ignore locked/unreadable DLLs safely
            }
        }
        return null;
    }

    private static bool IsD4rProxyInstall(string gameDir, string optiPath)
    {
        string shaList = Path.Combine(gameDir, "d4r", "package-files.sha256");
        if (!File.Exists(shaList)) return false;
        try
        {
            string fileName = Path.GetFileName(optiPath);
            string actual = ComputeSha256(optiPath) ?? "";
            foreach (string line in File.ReadLines(shaList))
            {
                if (line.Length > 66 &&
                    line.AsSpan(66).Trim().Equals(fileName, StringComparison.OrdinalIgnoreCase) &&
                    line.AsSpan(0, 64).Equals(actual, StringComparison.OrdinalIgnoreCase))
                    return true;
            }
        }
        catch { /* ignore */ }
        return false;
    }

    private static string? ReadOptiVersion(string dllPath)
    {
        try
        {
            var vi = FileVersionInfo.GetVersionInfo(dllPath);
            string raw = !string.IsNullOrWhiteSpace(vi.ProductVersion) ? vi.ProductVersion : (vi.FileVersion ?? "");
            return string.IsNullOrWhiteSpace(raw) ? null : raw.Trim();
        }
        catch
        {
            return null;
        }
    }

    private static string ResolvePluginsDir(string gameDir, string iniPath)
    {
        string optiSub = "OptiScaler";
        string? customPlugins = null;
        try
        {
            string section = "";
            foreach (string raw in File.ReadLines(iniPath, Encoding.UTF8))
            {
                string line = raw.Trim();
                if (line.Length == 0 || line[0] == ';' || line[0] == '#') continue;
                if (line[0] == '[')
                {
                    int end = line.IndexOf(']');
                    if (end > 1) section = line[1..end].Trim();
                    continue;
                }
                int eq = line.IndexOf('=');
                if (eq <= 0) continue;
                string key = line[..eq].Trim();
                string val = line[(eq + 1)..].Trim();
                if (section.Equals("Libraries", StringComparison.OrdinalIgnoreCase) &&
                    key.Equals("OptiDllPath", StringComparison.OrdinalIgnoreCase) &&
                    !string.IsNullOrEmpty(val) &&
                    !val.Equals("auto", StringComparison.OrdinalIgnoreCase))
                {
                    optiSub = val;
                }
                else if (section.Equals("Plugins", StringComparison.OrdinalIgnoreCase) &&
                         key.Equals("Path", StringComparison.OrdinalIgnoreCase) &&
                         !string.IsNullOrEmpty(val) &&
                         !val.Equals("auto", StringComparison.OrdinalIgnoreCase))
                {
                    customPlugins = val;
                }
            }
        }
        catch { /* fallback to default OptiScaler\plugins */ }

        if (!string.IsNullOrEmpty(customPlugins))
        {
            try
            {
                string resolved = Path.GetFullPath(Path.Combine(gameDir, customPlugins));
                if (Directory.Exists(resolved))
                    return resolved;
            }
            catch { /* ignore invalid path */ }
        }

        try
        {
            string optiBase = Path.GetFullPath(Path.Combine(gameDir, optiSub));
            return Directory.Exists(optiBase)
                ? Path.Combine(optiBase, "plugins")
                : Path.Combine(gameDir, "OptiScaler", "plugins");
        }
        catch
        {
            return Path.Combine(gameDir, "OptiScaler", "plugins");
        }
    }

    private static string DeriveGameName(string gameDir, string rootDir, string source)
    {
        if (source is "Steam" or "Epic" or "GOG")
            return Path.GetFileName(rootDir.TrimEnd('\\', '/'));

        string rel = Path.GetRelativePath(rootDir, gameDir);
        string first = rel.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
            .FirstOrDefault(s => !string.IsNullOrEmpty(s) && s != ".") ?? "";
        return !string.IsNullOrEmpty(first) ? first : Path.GetFileName(gameDir.TrimEnd('\\', '/'));
    }

    public static PluginCopyResult CopyUniversalPluginFiles(string sourceDropDir, string targetPluginsDir)
    {
        string srcAsi = Path.Combine(sourceDropDir, "plugins", "d4r.asi");
        string srcIni = Path.Combine(sourceDropDir, "plugins", "d4r.ini");
        if (!File.Exists(srcAsi) || !File.Exists(srcIni))
            return new PluginCopyResult(false, "Universal files (d4r.asi / d4r.ini) not found in cache.", false);

        string dstAsi = Path.Combine(targetPluginsDir, "d4r.asi");
        string dstIni = Path.Combine(targetPluginsDir, "d4r.ini");

        try
        {
            Directory.CreateDirectory(targetPluginsDir);

            if (IsFileInUse(dstAsi))
                return new PluginCopyResult(false, "d4r.asi is currently in use — close the game and retry.", false);

            if (File.Exists(dstAsi))
            {
                var attrs = File.GetAttributes(dstAsi);
                if ((attrs & FileAttributes.ReadOnly) != 0)
                    File.SetAttributes(dstAsi, attrs & ~FileAttributes.ReadOnly);
            }
            File.Copy(srcAsi, dstAsi, overwrite: true);

            bool keptIni = false;
            if (!File.Exists(dstIni))
            {
                File.Copy(srcIni, dstIni, overwrite: false);
            }
            else
            {
                keptIni = true;
            }

            string msg = keptIni
                ? "Copied d4r.asi (kept existing d4r.ini)."
                : "Copied d4r.asi and d4r.ini!";
            return new PluginCopyResult(true, msg, keptIni);
        }
        catch (UnauthorizedAccessException)
        {
            return new PluginCopyResult(false, "Permission denied — run as administrator or copy manually.", false);
        }
        catch (Exception ex)
        {
            return new PluginCopyResult(false, $"Copy failed: {ex.Message}", false);
        }
    }

    private static bool IsFileInUse(string path)
    {
        if (!File.Exists(path)) return false;
        try
        {
            using var fs = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete);
            return false;
        }
        catch (IOException)
        {
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static string? ComputeSha256(string path)
    {
        try
        {
            using var fs = File.OpenRead(path);
            return Convert.ToHexString(SHA256.HashData(fs)).ToLowerInvariant();
        }
        catch
        {
            return null;
        }
    }

    private static string? ReadRegString(RegistryKey root, string subKey, string valueName)
    {
        try
        {
            using var k = root.OpenSubKey(subKey);
            return k?.GetValue(valueName) as string;
        }
        catch
        {
            return null;
        }
    }

    private static bool SafeDirExists(string path)
    {
        try { return Directory.Exists(path); }
        catch { return false; }
    }

    private static IEnumerable<string> SafeGetDirs(string dir)
    {
        try
        {
            return Directory.GetDirectories(dir);
        }
        catch
        {
            return [];
        }
    }

    private static string NormalizePath(string path)
    {
        try { return Path.GetFullPath(path).TrimEnd('\\', '/'); }
        catch { return path.TrimEnd('\\', '/'); }
    }

    [GeneratedRegex(@"""path""\s+""([^""]+)""", RegexOptions.IgnoreCase)]
    private static partial Regex SteamLibPathRegex();
}
