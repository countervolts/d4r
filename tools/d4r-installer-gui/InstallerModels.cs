using System.ComponentModel;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;

namespace D4RInstaller;

internal sealed class ModelOption : INotifyPropertyChanged
{
    private bool _isSelected = true;

    public required string Id { get; init; }
    public required string DisplayName { get; init; }
    public required string Group { get; init; } // "Ray Reconstruction" or "Super Resolution"
    public required string Hint { get; init; }

    public bool IsSelected
    {
        get => _isSelected;
        set
        {
            if (_isSelected == value) return;
            _isSelected = value;
            OnPropertyChanged();
        }
    }

    public event PropertyChangedEventHandler? PropertyChanged;
    private void OnPropertyChanged([CallerMemberName] string? name = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

    public static ModelOption FromId(string id)
    {
        var (name, hint) = id switch
        {
            "rr-d" => ("Ray Reconstruction D", "Exact · FP8"),
            "rr-d-gfx11" => ("Ray Reconstruction D", "RDNA3 / 3.5"),
            "rr-e" => ("Ray Reconstruction E", "Transformer"),
            "rr-e-gfx11" => ("Ray Reconstruction E", "RDNA3 / 3.5"),
            "rr-f" => ("Ray Reconstruction F", "DLSS 4.5"),
            "rr-f-gfx11" => ("Ray Reconstruction F", "RDNA3 / 3.5"),
            "rr-f-gfx11-fast" => ("Ray Reconstruction F (Fast)", "RDNA3 / 3.5"),
            "rr-f-gfx10" => ("Ray Reconstruction F", "RDNA2 · Vulkan"),
            "rr-f-gfx10-fast" => ("Ray Reconstruction F (Fast)", "RDNA2 · DP4A"),
            "k" => ("DLSS K", "DLSS 4 · Default"),
            "k-ldr" => ("DLSS K (LDR)", "DLSS 4 · LDR"),
            "m" => ("DLSS M", "DLSS 4.5 · Perf"),
            "m-ldr" => ("DLSS M (LDR)", "Perf · LDR"),
            "l" => ("DLSS L", "DLSS 4.5 · Ultra Perf"),
            "l-ldr" => ("DLSS L (LDR)", "Ultra Perf · LDR"),
            "e" => ("DLSS E", "DLSS 3 · CNN"),
            "f" => ("DLSS F", "DLSS 3 · CNN"),
            _ => (id.ToUpperInvariant(), id.StartsWith("rr-", StringComparison.OrdinalIgnoreCase) ? "Ray Recon" : "Super Res")
        };

        return new ModelOption
        {
            Id = id,
            DisplayName = name,
            Group = id.StartsWith("rr-", StringComparison.OrdinalIgnoreCase) ? "Ray Reconstruction" : "Super Resolution",
            Hint = hint,
            IsSelected = true
        };
    }

    public static IReadOnlyList<string> FallbackIds =>
        ["rr-d", "rr-e", "rr-f", "k", "k-ldr", "m", "m-ldr", "l", "l-ldr"];

    public static IReadOnlyList<string> FallbackIdsFor(RdnaGeneration generation) => generation switch
    {
        RdnaGeneration.Rdna3 or RdnaGeneration.Rdna35 =>
            ["rr-d-gfx11", "rr-e-gfx11", "rr-f-gfx11", "rr-f-gfx11-fast", "k", "k-ldr", "m", "m-ldr", "l", "l-ldr"],
        RdnaGeneration.Rdna2 or RdnaGeneration.Rdna1 or RdnaGeneration.Older => [],
        _ => FallbackIds
    };
}

internal sealed record InstallScriptCapabilities(
    bool SupportsYes,
    bool SupportsFolder,
    bool SupportsUniversal,
    bool SupportsModels,
    bool SupportsGamePath,
    bool SupportsRebuildEngine,
    bool SupportsNoEngine,
    bool SupportsNoFsrRr,
    bool SupportsNoOptiPatcher,
    bool SupportsNoFrameGeneration,
    IReadOnlyList<string> UnknownParameters,
    string YesParamName = "Yes",
    string FolderParamName = "Folder")
{
    public static InstallScriptCapabilities Empty { get; } = new(
        SupportsYes: false, SupportsFolder: false, SupportsUniversal: false, SupportsModels: false,
        SupportsGamePath: false, SupportsRebuildEngine: false, SupportsNoEngine: false,
        SupportsNoFsrRr: false, SupportsNoOptiPatcher: false, SupportsNoFrameGeneration: false,
        UnknownParameters: []);
}

internal enum InstallerScriptKind
{
    None,
    PowerShell,
    Python,
    Batch
}

internal sealed record InstallerEntrypoint(
    InstallerScriptKind Kind,
    string ScriptPath,
    string RootDir,
    string? PythonExe)
{
    private static readonly HashSet<string> SkipSubdirs = new(StringComparer.OrdinalIgnoreCase)
    {
        "OptiScaler", "d4r", "__pycache__", ".git", "plugins", "kernels", "engine", "fg", "fsr", "zluda", "nvidia", "amd"
    };

    public static InstallerEntrypoint? Discover(string startDir, string? cacheDir = null)
    {
        if (string.IsNullOrWhiteSpace(startDir) || !Directory.Exists(startDir))
            return null;

        var candidates = new List<string> { startDir };
        try
        {
            foreach (string sub in Directory.GetDirectories(startDir))
            {
                string name = Path.GetFileName(sub);
                if (!SkipSubdirs.Contains(name))
                    candidates.Add(sub);
            }
        }
        catch { /* ignore */ }

        foreach (string dir in candidates)
        {
            // 1. Canonical install.ps1
            string psCanonical = Path.Combine(dir, "install.ps1");
            if (File.Exists(psCanonical))
                return new InstallerEntrypoint(InstallerScriptKind.PowerShell, psCanonical, dir, null);

            // 2. Any install*.py / setup*.py (e.g. v0.1.5a install-dependencies.py — has live progress & faster urllib)
            string? pyScript = FindMatchingFile(dir, "*.py", ["install", "setup"]);
            if (pyScript != null)
            {
                string? pyExe = FindPythonForPackage(dir, cacheDir);
                if (pyExe != null)
                    return new InstallerEntrypoint(InstallerScriptKind.Python, pyScript, dir, pyExe);
            }

            // 3. Any other install*.ps1 / setup*.ps1 (e.g. install-dlss.ps1)
            string? psOther = FindMatchingFile(dir, "*.ps1", ["install", "setup"]);
            if (psOther != null)
                return new InstallerEntrypoint(InstallerScriptKind.PowerShell, psOther, dir, null);

            // 4. Fallback: install.cmd / install.bat / install*.cmd / install*.bat / setup*.cmd / setup*.bat
            string? batchExact = new[] { "install.cmd", "install.bat" }
                .Select(n => Path.Combine(dir, n))
                .FirstOrDefault(File.Exists);
            string? batch = batchExact
                            ?? FindMatchingFile(dir, "*.cmd", ["install", "setup"])
                            ?? FindMatchingFile(dir, "*.bat", ["install", "setup"]);
            if (batch != null)
                return new InstallerEntrypoint(InstallerScriptKind.Batch, batch, dir, null);
        }

        return null;
    }

    public static string? FindPythonForPackage(string packageDir, string? cacheDir)
    {
        string[] direct =
        [
            Path.Combine(packageDir, "d4r", "model-tools", "python", "python.exe"),
            Path.Combine(packageDir, "d4r", "python", "python.exe"),
            Path.Combine(packageDir, "python", "python.exe")
        ];
        string? found = direct.FirstOrDefault(File.Exists);
        if (found != null) return found;

        foreach (string root in new[] { packageDir, Path.Combine(packageDir, "d4r"), cacheDir ?? "" })
        {
            if (string.IsNullOrEmpty(root) || !Directory.Exists(root)) continue;
            try
            {
                found = Directory.GetDirectories(root, "python*")
                    .OrderByDescending(d => d, StringComparer.OrdinalIgnoreCase)
                    .Select(d => Path.Combine(d, "python.exe"))
                    .FirstOrDefault(File.Exists);
                if (found != null) return found;
            }
            catch { /* ignore */ }
        }

        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrEmpty(pathEnv))
        {
            foreach (string entry in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                try
                {
                    string p = Path.Combine(entry.Trim(), "python.exe");
                    if (File.Exists(p) && !p.Contains("WindowsApps", StringComparison.OrdinalIgnoreCase))
                        return p;
                }
                catch { /* ignore */ }
            }
        }
        return null;
    }

    private static string? FindMatchingFile(string dir, string pattern, string[] prefixes)
    {
        try
        {
            return Directory.GetFiles(dir, pattern)
                .Where(f =>
                {
                    string name = Path.GetFileNameWithoutExtension(f);
                    return prefixes.Any(p => name.StartsWith(p, StringComparison.OrdinalIgnoreCase)) &&
                           !name.Contains("uninstall", StringComparison.OrdinalIgnoreCase);
                })
                .OrderBy(f => f.Length)
                .ThenBy(f => f, StringComparer.OrdinalIgnoreCase)
                .FirstOrDefault();
        }
        catch { return null; }
    }
}

internal sealed record PythonScriptCapabilities(bool SupportsPackageRoot, string PackageRootFlag, bool SupportsYes, string YesFlag)
{
    public static PythonScriptCapabilities Read(string scriptPath)
    {
        try
        {
            if (!File.Exists(scriptPath))
                return new PythonScriptCapabilities(false, "", false, "");
            string text = File.ReadAllText(scriptPath);
            bool hasPkgRoot = Regex.IsMatch(text, @"['""]--package-root['""]");
            bool hasRoot = !hasPkgRoot && Regex.IsMatch(text, @"['""]--root['""]");
            bool hasFolder = !hasPkgRoot && !hasRoot && Regex.IsMatch(text, @"['""]--folder['""]");
            string pkgFlag = hasPkgRoot ? "--package-root" : hasRoot ? "--root" : hasFolder ? "--folder" : "";

            bool hasYes = Regex.IsMatch(text, @"['""]--yes['""]");
            bool hasQuiet = !hasYes && Regex.IsMatch(text, @"['""]--quiet['""]");
            bool hasShortY = !hasYes && !hasQuiet && Regex.IsMatch(text, @"['""]-y['""]");
            string yesFlag = hasYes ? "--yes" : hasQuiet ? "--quiet" : hasShortY ? "-y" : "";

            return new PythonScriptCapabilities(!string.IsNullOrEmpty(pkgFlag), pkgFlag, !string.IsNullOrEmpty(yesFlag), yesFlag);
        }
        catch { return new PythonScriptCapabilities(false, "", false, ""); }
    }
}

internal enum PackageLayoutKind
{
    Unknown,
    Universal,
    ClassicAsi,
    Proxy
}

internal sealed partial class InstallEnvironment
{
    public required string InstallerRoot { get; init; }
    public required string InstallScriptPath { get; init; }
    public required string RuntimeDir { get; init; }
    public required string CacheDir { get; init; }
    public required string OptiScalerDropDir { get; init; }
    public required string GameDir { get; init; }
    public required PackageLayoutKind Layout { get; init; }
    public required bool IsUniversal { get; init; }
    public required bool HasPackage { get; init; }
    public required bool HasOptiScalerIni { get; init; }
    public required bool NvidiaCached { get; init; }
    public required bool FsrRrCached { get; init; }
    public required bool OptiPatcherCached { get; init; }
    public required bool StreamlineCached { get; init; }
    public required string? MissingReason { get; init; }
    public required double FreeDiskGb { get; init; }

    public static readonly string[] NvidiaFiles = ["nvngx_dlss.dll", "nvngx_dlssd.dll", "_nvngx.dll"];
    public static readonly string[] StreamlineFiles =
        ["nvngx_dlssg.dll", "sl.interposer.dll", "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"];

    public static string ResolveCacheDir()
    {
        var home = Environment.GetEnvironmentVariable("D4R_HOME");
        if (!string.IsNullOrWhiteSpace(home)) return home;
        var cache = Environment.GetEnvironmentVariable("D4R_CACHE_DIR");
        if (!string.IsNullOrWhiteSpace(cache)) return cache;
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "d4r");
    }

    public static InstallEnvironment Probe(string startDir)
    {
        string cache = ResolveCacheDir();
        string installerRoot = FindInstallerRoot(startDir, cache);
        string script = Path.Combine(installerRoot, "install.ps1");
        bool hasScript = File.Exists(script);

        string pluginTemplate = Path.Combine(installerRoot, "OptiScaler", "plugins");
        bool hasUniversalLayout =
            File.Exists(Path.Combine(pluginTemplate, "d4r.asi")) &&
            File.Exists(Path.Combine(pluginTemplate, "d4r.ini"));

        string runtime = Path.Combine(installerRoot, "d4r");
        if (!hasUniversalLayout && File.Exists(Path.Combine(installerRoot, "d4r.ini")))
            runtime = installerRoot;

        bool isUniversal = hasUniversalLayout ||
            (PathsEqual(installerRoot, cache) &&
             File.Exists(Path.Combine(cache, "OptiScaler", "plugins", "d4r.asi")) &&
             File.Exists(Path.Combine(cache, "OptiScaler", "plugins", "d4r.ini")));

        bool hasRuntime = hasUniversalLayout
            ? File.Exists(Path.Combine(runtime, "nvngx.dll")) || File.Exists(Path.Combine(installerRoot, "nvngx.dll"))
            : (File.Exists(Path.Combine(runtime, "nvngx.dll")) && File.Exists(Path.Combine(runtime, "d4r.ini")));

        PackageLayoutKind layout = hasScript ? DetectPackageLayout(installerRoot) : PackageLayoutKind.Unknown;
        if (isUniversal && layout != PackageLayoutKind.Universal &&
            File.Exists(Path.Combine(cache, "OptiScaler", "plugins", "d4r.asi")) &&
            File.Exists(Path.Combine(cache, "OptiScaler", "plugins", "d4r.ini")))
        {
            layout = PackageLayoutKind.Universal;
        }

        bool hasPackage = hasScript && (hasRuntime || isUniversal);
        string? missingReason = null;
        if (!hasScript)
            missingReason = $"install.ps1 was not found next to the installer ({installerRoot}). Extract a D4R release zip here, or tick the latest release box below to download one.";
        else if (!hasPackage)
            missingReason = $"The installer files next to install.ps1 look custom or incomplete ({runtime}). You can still run install.ps1 directly or download a release below.";

        bool canRunScript = hasScript;

        string gameDir = !isUniversal && layout == PackageLayoutKind.ClassicAsi
            ? (FindGameDirAbove(installerRoot) ?? installerRoot)
            : installerRoot;
        bool hasOptiIni = !isUniversal && File.Exists(Path.Combine(gameDir, "OptiScaler.ini"));

        bool nvidiaCached = NvidiaFiles.All(f => FindNvidiaCachedFile(cache, f) != null);

        bool fsrRrCached = FindFsrRrCachedFile(cache) != null;
        bool optiPatcherCached = FindOptiPatcherCachedFile(cache) != null;
        string dlssgDir = ResolveSubCacheDir(cache, "nvidia", "dlssg");
        bool streamlineCached = StreamlineFiles.All(f => IsNonEmpty(Path.Combine(dlssgDir, f)));

        double freeGb = 999;
        try
        {
            var root = Path.GetPathRoot(Path.GetFullPath(cache));
            if (!string.IsNullOrEmpty(root))
                freeGb = new DriveInfo(root).AvailableFreeSpace / (1024.0 * 1024.0 * 1024.0);
        }
        catch { /* ignore */ }

        return new InstallEnvironment
        {
            InstallerRoot = installerRoot,
            InstallScriptPath = script,
            RuntimeDir = Directory.Exists(runtime) ? runtime : cache,
            CacheDir = cache,
            OptiScalerDropDir = isUniversal ? Path.Combine(cache, "OptiScaler") : (hasOptiIni ? gameDir : Path.Combine(gameDir, "OptiScaler")),
            GameDir = gameDir,
            Layout = layout,
            IsUniversal = isUniversal,
            HasPackage = hasPackage || canRunScript,
            HasOptiScalerIni = hasOptiIni,
            NvidiaCached = nvidiaCached,
            FsrRrCached = fsrRrCached,
            OptiPatcherCached = optiPatcherCached,
            StreamlineCached = streamlineCached,
            MissingReason = missingReason,
            FreeDiskGb = freeGb
        };
    }

    public static string ResolveSubCacheDir(string cacheDir, params string[] relativeParts)
    {
        string direct = Path.Combine([cacheDir, .. relativeParts]);
        try
        {
            if (Directory.Exists(direct) && Directory.EnumerateFileSystemEntries(direct).Any())
                return direct;
        }
        catch { /* ignore */ }
        string nested = Path.Combine([cacheDir, "cache", .. relativeParts]);
        try
        {
            if (Directory.Exists(nested) && Directory.EnumerateFileSystemEntries(nested).Any())
                return nested;
        }
        catch { /* ignore */ }
        return Directory.Exists(nested) ? nested : direct;
    }

    public static IEnumerable<string> CandidateNvidiaPaths(string cacheDir, string fileName)
    {
        yield return fileName.Equals("_nvngx.dll", StringComparison.OrdinalIgnoreCase)
            ? Path.Combine(cacheDir, "ngx", fileName)
            : Path.Combine(cacheDir, fileName);
        yield return Path.Combine(cacheDir, "nvidia", fileName);
        yield return Path.Combine(cacheDir, "cache", "nvidia", fileName);
    }

    public static string? FindNvidiaCachedFile(string cacheDir, string fileName) =>
        CandidateNvidiaPaths(cacheDir, fileName).FirstOrDefault(IsNonEmpty);

    public static IReadOnlyList<string> FindAllNvidiaFiles(string cacheDir)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var result = new List<string>();
        foreach (string fileName in NvidiaFiles)
        {
            foreach (string path in CandidateNvidiaPaths(cacheDir, fileName))
            {
                if (!IsNonEmpty(path)) continue;
                string full = Path.GetFullPath(path);
                if (seen.Add(full)) result.Add(full);
            }
        }
        return result;
    }

    public static string? FindFsrRrCachedFile(string cacheDir)
    {
        string runtime = Path.Combine(cacheDir, "amd_fidelityfx_denoiser_dx12.dll");
        if (IsNonEmpty(runtime)) return runtime;
        foreach (string amdDir in new[] { Path.Combine(cacheDir, "amd"), Path.Combine(cacheDir, "cache", "amd") })
        {
            try
            {
                if (!Directory.Exists(amdDir)) continue;
                string? hit = Directory.GetFiles(amdDir, "amd_fidelityfx_denoiser_dx12*.dll")
                    .Where(IsNonEmpty)
                    .OrderByDescending(File.GetLastWriteTimeUtc)
                    .FirstOrDefault();
                if (hit != null) return hit;
            }
            catch { /* ignore */ }
        }
        return null;
    }

    public static IReadOnlyList<string> FindAllFsrRrFiles(string cacheDir)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var result = new List<string>();
        void AddIfPresent(string path)
        {
            if (!IsNonEmpty(path)) return;
            string full = Path.GetFullPath(path);
            if (seen.Add(full)) result.Add(full);
        }
        AddIfPresent(Path.Combine(cacheDir, "amd_fidelityfx_denoiser_dx12.dll"));
        foreach (string amdDir in new[] { Path.Combine(cacheDir, "amd"), Path.Combine(cacheDir, "cache", "amd") })
        {
            try
            {
                if (!Directory.Exists(amdDir)) continue;
                foreach (string f in Directory.GetFiles(amdDir, "amd_fidelityfx_denoiser_dx12*.dll"))
                    AddIfPresent(f);
            }
            catch { /* ignore */ }
        }
        return result;
    }

    public static string? FindOptiPatcherCachedFile(string cacheDir)
    {
        foreach (string dir in new[] { Path.Combine(cacheDir, "optipatcher"), Path.Combine(cacheDir, "cache", "optipatcher") })
        {
            try
            {
                if (!Directory.Exists(dir)) continue;
                string? hit = Directory.GetFiles(dir, "OptiPatcher*.asi")
                    .Where(IsNonEmpty)
                    .OrderByDescending(File.GetLastWriteTimeUtc)
                    .FirstOrDefault();
                if (hit != null) return hit;
            }
            catch { /* ignore */ }
        }
        return null;
    }

    private static string FindInstallerRoot(string startDir, string cache)
    {
        string? firstScriptOnly = null;
        var dir = new DirectoryInfo(startDir);
        for (int i = 0; i < 6 && dir != null; i++)
        {
            string script = Path.Combine(dir.FullName, "install.ps1");
            if (File.Exists(script))
            {
                if (HasPackagedLayout(dir.FullName))
                    return dir.FullName.TrimEnd('\\', '/');
                firstScriptOnly ??= dir.FullName.TrimEnd('\\', '/');
            }
            dir = dir.Parent;
        }

        // When launched from the source repo (no d4r\ runtime beside install.ps1), prefer a valid universal cache
        if (File.Exists(Path.Combine(cache, "install.ps1")) && HasPackagedLayout(cache))
            return cache;

        return (firstScriptOnly ?? startDir).TrimEnd('\\', '/');
    }

    private static bool HasPackagedLayout(string root)
    {
        string asi = Path.Combine(root, "OptiScaler", "plugins", "d4r.asi");
        string ini = Path.Combine(root, "OptiScaler", "plugins", "d4r.ini");
        if (File.Exists(asi) && File.Exists(ini) &&
            (File.Exists(Path.Combine(root, "nvngx.dll")) || File.Exists(Path.Combine(root, "d4r", "nvngx.dll"))))
            return true;

        if (File.Exists(Path.Combine(root, "d4r", "nvngx.dll")) && File.Exists(Path.Combine(root, "d4r", "d4r.ini")))
            return true;

        if (File.Exists(Path.Combine(root, "nvngx.dll")) && File.Exists(Path.Combine(root, "d4r.ini")))
            return true;

        return false;
    }

    private static bool IsNonEmpty(string path)
    {
        try { return File.Exists(path) && new FileInfo(path).Length > 1024; }
        catch { return false; }
    }

    private static bool PathsEqual(string a, string b)
    {
        try
        {
            return string.Equals(
                Path.GetFullPath(a).TrimEnd('\\'),
                Path.GetFullPath(b).TrimEnd('\\'),
                StringComparison.OrdinalIgnoreCase);
        }
        catch { return false; }
    }

    public static string? FindGameDirAbove(string startDir)
    {
        var dir = new DirectoryInfo(startDir);
        for (int i = 0; i < 6 && dir != null; i++)
        {
            if (File.Exists(Path.Combine(dir.FullName, "OptiScaler.ini")))
                return dir.FullName;
            dir = dir.Parent;
        }
        return null;
    }

    private static readonly HashSet<string> KnownScriptParams = new(StringComparer.OrdinalIgnoreCase)
    {
        "Yes", "NonInteractive", "Quiet", "NoEngine", "EngineOnly", "RebuildEngine", "NoFrameGeneration",
        "NoFsrRr", "NoOptiPatcher", "Folder", "PackageRoot", "Root", "Source", "GamePath", "Game", "Models", "Universal", "FramePacing"
    };

    public static InstallScriptCapabilities ReadScriptCapabilities(string scriptPath)
    {
        try
        {
            if (!File.Exists(scriptPath))
                return InstallScriptCapabilities.Empty;

            string text = File.ReadAllText(scriptPath);
            string paramBlock = ExtractParamBlock(text);
            string scan = string.IsNullOrEmpty(paramBlock) ? text : paramBlock;

            string yesParam = HasParam(scan, "Yes") ? "Yes"
                : HasParam(scan, "NonInteractive") ? "NonInteractive"
                : HasParam(scan, "Quiet") ? "Quiet"
                : "";
            bool hasYes = !string.IsNullOrEmpty(yesParam);

            string folderParam = HasParam(scan, "Folder") ? "Folder"
                : HasParam(scan, "PackageRoot") ? "PackageRoot"
                : HasParam(scan, "Root") ? "Root"
                : HasParam(scan, "Source") ? "Source"
                : "";
            bool hasFolder = !string.IsNullOrEmpty(folderParam);

            bool hasUniversal = HasParam(scan, "Universal");
            bool hasModels = HasParam(scan, "Models");
            bool hasGamePath = HasParam(scan, "GamePath") || HasAlias(scan, "Game");
            bool hasRebuild = HasParam(scan, "RebuildEngine");
            bool hasNoEngine = HasParam(scan, "NoEngine");
            bool hasNoFsrRr = HasParam(scan, "NoFsrRr");
            bool hasNoOptiPatcher = HasParam(scan, "NoOptiPatcher");
            bool hasNoFg = HasParam(scan, "NoFrameGeneration");

            var unknown = new List<string>();
            if (!string.IsNullOrEmpty(paramBlock))
            {
                foreach (string pName in ParseDeclaredParamNames(paramBlock))
                {
                    if (!KnownScriptParams.Contains(pName) && !unknown.Contains(pName, StringComparer.OrdinalIgnoreCase))
                        unknown.Add(pName);
                }
            }

            return new InstallScriptCapabilities(
                hasYes, hasFolder, hasUniversal, hasModels, hasGamePath,
                hasRebuild, hasNoEngine, hasNoFsrRr, hasNoOptiPatcher, hasNoFg,
                unknown,
                YesParamName: string.IsNullOrEmpty(yesParam) ? "Yes" : yesParam,
                FolderParamName: string.IsNullOrEmpty(folderParam) ? "Folder" : folderParam);
        }
        catch
        {
            return InstallScriptCapabilities.Empty;
        }
    }

    private static string ExtractParamBlock(string script)
    {
        // Walk script outside PowerShell comments (# ... / <# ... #>) and strings ('...' / "..."),
        // find the real top-level param(...) block, and return it stripped of comments.
        int n = script.Length;
        bool inLineComment = false, inBlockComment = false, inSingle = false, inDouble = false;
        int paramOpen = -1;
        int depth = 0;
        var stripped = new System.Text.StringBuilder();

        for (int i = 0; i < n; i++)
        {
            char c = script[i];
            char next = i + 1 < n ? script[i + 1] : '\0';

            if (inLineComment)
            {
                if (c == '\n' || c == '\r')
                {
                    inLineComment = false;
                    if (paramOpen >= 0) stripped.Append(c);
                }
                continue;
            }
            if (inBlockComment)
            {
                if (c == '#' && next == '>') { inBlockComment = false; i++; }
                continue;
            }
            if (inSingle)
            {
                if (paramOpen >= 0) stripped.Append(c);
                if (c == '\'')
                {
                    if (next == '\'') { if (paramOpen >= 0) stripped.Append(next); i++; }
                    else inSingle = false;
                }
                continue;
            }
            if (inDouble)
            {
                if (paramOpen >= 0) stripped.Append(c);
                if (c == '`' && next != '\0') { if (paramOpen >= 0) stripped.Append(next); i++; continue; }
                if (c == '"') inDouble = false;
                continue;
            }

            if (c == '<' && next == '#') { inBlockComment = true; i++; continue; }
            if (c == '#') { inLineComment = true; continue; }
            if (c == '\'') { inSingle = true; if (paramOpen >= 0) stripped.Append(c); continue; }
            if (c == '"') { inDouble = true; if (paramOpen >= 0) stripped.Append(c); continue; }

            if (paramOpen < 0)
            {
                if ((c == 'p' || c == 'P') && i + 5 <= n &&
                    string.Compare(script, i, "param", 0, 5, StringComparison.OrdinalIgnoreCase) == 0)
                {
                    bool wordStart = i == 0 || !(char.IsLetterOrDigit(script[i - 1]) || script[i - 1] == '_' || script[i - 1] == '-' || script[i - 1] == '$');
                    if (wordStart)
                    {
                        int j = i + 5;
                        while (j < n && char.IsWhiteSpace(script[j])) j++;
                        if (j < n && script[j] == '(' && (j == i + 5 || !char.IsLetterOrDigit(script[i + 5])))
                        {
                            paramOpen = j;
                            depth = 1;
                            stripped.Append('(');
                            i = j;
                        }
                    }
                }
                continue;
            }

            stripped.Append(c);
            if (c == '(') depth++;
            else if (c == ')')
            {
                depth--;
                if (depth == 0)
                    return stripped.ToString();
            }
        }
        return "";
    }

    private static IEnumerable<string> ParseDeclaredParamNames(string paramBlock)
    {
        // Split top-level comma-separated entries inside (...) and extract the declared $Name before any '=' default value.
        if (paramBlock.Length < 2) yield break;
        int depthParen = 0, depthBracket = 0, depthBrace = 0;
        int start = 1;
        for (int i = 1; i < paramBlock.Length; i++)
        {
            char c = paramBlock[i];
            bool atEnd = i == paramBlock.Length - 1;
            if (!atEnd)
            {
                if (c == '(') depthParen++;
                else if (c == ')') depthParen--;
                else if (c == '[') depthBracket++;
                else if (c == ']') depthBracket--;
                else if (c == '{') depthBrace++;
                else if (c == '}') depthBrace--;
            }

            if ((c == ',' && depthParen == 0 && depthBracket == 0 && depthBrace == 0) || atEnd)
            {
                string decl = paramBlock[start..i];
                int eq = decl.IndexOf('=');
                if (eq >= 0) decl = decl[..eq];
                var m = ParamNameRegex().Match(decl);
                if (m.Success)
                    yield return m.Groups[1].Value;
                start = i + 1;
            }
        }
    }

    private static bool HasParam(string paramBlock, string name) =>
        Regex.IsMatch(paramBlock, $@"\${Regex.Escape(name)}\b", RegexOptions.IgnoreCase);

    private static bool HasAlias(string paramBlock, string alias) =>
        Regex.IsMatch(paramBlock, $@"\[Alias\([^)]*['""]{Regex.Escape(alias)}['""][^)]*\)\]", RegexOptions.IgnoreCase);

    /// <summary>Whether a package carries the DLSS Frame Generation host that install.ps1's frame generation step needs.</summary>
    public static bool HasFrameGenHost(string root) =>
        File.Exists(Path.Combine(root, "d4r", "fg", "dlssg", "nvngx.dll_dlssg_host.dll")) ||
        File.Exists(Path.Combine(root, "fg", "dlssg", "nvngx.dll_dlssg_host.dll"));

    public static PackageLayoutKind DetectPackageLayout(string root)
    {
        if (File.Exists(Path.Combine(root, "OptiScaler", "plugins", "d4r.asi")) &&
            File.Exists(Path.Combine(root, "OptiScaler", "plugins", "d4r.ini")))
            return PackageLayoutKind.Universal;
        string trimmed = root.TrimEnd('\\', '/');
        string? parent = Directory.GetParent(trimmed)?.FullName;
        if (File.Exists(Path.Combine(trimmed, "d4r.asi")) ||
            File.Exists(Path.Combine(trimmed, "d4r", "d4r.asi")) ||
            (parent != null &&
             string.Equals(Path.GetFileName(trimmed), "d4r", StringComparison.OrdinalIgnoreCase) &&
             File.Exists(Path.Combine(parent, "d4r.asi"))))
            return PackageLayoutKind.ClassicAsi;
        if (File.Exists(Path.Combine(root, "d4r", "nvngx.dll")) ||
            File.Exists(Path.Combine(root, "nvngx.dll")) ||
            File.Exists(Path.Combine(root, "dxgi.dll")) ||
            File.Exists(Path.Combine(root, "winmm.dll")) ||
            File.Exists(Path.Combine(root, "version.dll")))
            return PackageLayoutKind.Proxy;
        return PackageLayoutKind.Unknown;
    }

    public string? FindBundledPython()
    {
        string[] candidates =
        [
            Path.Combine(CacheDir, "python-3.14.8", "python.exe"),
            Path.Combine(RuntimeDir, "python-3.14.8", "python.exe")
        ];
        string? exact = candidates.FirstOrDefault(File.Exists);
        if (exact != null) return exact;

        foreach (string baseDir in new[] { CacheDir, RuntimeDir })
        {
            try
            {
                if (!Directory.Exists(baseDir)) continue;
                string? fallback = Directory.GetDirectories(baseDir, "python-*")
                    .OrderByDescending(d => d, StringComparer.OrdinalIgnoreCase)
                    .Select(d => Path.Combine(d, "python.exe"))
                    .FirstOrDefault(File.Exists);
                if (fallback != null) return fallback;
            }
            catch { /* ignore */ }
        }
        return null;
    }

    [GeneratedRegex(@"(?:^|[,\(\s])(?:\[[^\]]+\]\s*)*\$([A-Za-z_][A-Za-z0-9_]*)\b")]
    private static partial Regex ParamNameRegex();

    public string? FindModelBuilder()
    {
        string[] candidates =
        [
            Path.Combine(RuntimeDir, "tools", "build-engine-models.py"),
            Path.Combine(CacheDir, "tools", "build-engine-models.py"),
            Path.Combine(InstallerRoot, "packaging", "build_engine_models.py"),
            Path.Combine(InstallerRoot, "build-engine-models.py")
        ];
        return candidates.FirstOrDefault(File.Exists);
    }
}

internal static partial class StageTranslator
{
    public sealed record StageUpdate(string Message, double? ProgressFloor = null, double? ProgressCap = null, string? ActiveModel = null);

    private const double ModelsStart = 20.0;
    private const double ModelsEnd = 94.0;
    private const double ModelsSpan = ModelsEnd - ModelsStart; // 20% -> 94%
    private const double RrModelWeight = 1.2; // RR models take ~20% longer than SR on average
    private const double SrModelWeight = 1.0;

    private static readonly string[] DlssLines =
    [
        "Downloading nvngx_dlss.dll...",
        "Downloading nvngx_dlss.dll...",
        "Grabbing DLSS from NVIDIA (to run it on Radeon)."
    ];
    private static readonly string[] DlssdLines =
    [
        "Downloading nvngx_dlssd.dll...",
        "Downloading nvngx_dlssd.dll...",
        "Pulling Ray Reconstruction weights for conversion..."
    ];
    private static readonly string[] DriverLines =
    [
        "Downloading NVIDIA driver archive (extract only, won't install)...",
        "Downloading driver bundle just to borrow _nvngx.dll..."
    ];
    private static readonly string[] SevenZipLines =
    [
        "Fetching 7-Zip extractor..."
    ];
    private static readonly string[] FsrRrLines =
    [
        "Downloading AMD FSR Ray Regeneration...",
        "Grabbing the FidelityFX denoiser DLL..."
    ];
    private static readonly string[] ExtractLines =
    [
        "Extracting package...",
        "Unpacking files..."
    ];
    private static readonly string[] DoneLines =
    [
        "Installed and ready to play.",
        "Installed and ready to go.",
        "All done. DLSS now runs on your Radeon."
    ];

    internal static string PickPhrase(string[] pool, string? previous = null)
    {
        if (pool.Length == 0) return "";
        if (pool.Length == 1) return pool[0];
        for (int i = 0; i < 4; i++)
        {
            string candidate = pool[Random.Shared.Next(pool.Length)];
            if (!string.Equals(candidate, previous, StringComparison.Ordinal))
                return candidate;
        }
        return pool[0];
    }

    internal static string PickDoneMessage() => PickPhrase(DoneLines);
    internal static string PickExtractMessage() => PickPhrase(ExtractLines);

    /// <summary>
    /// Tracks progress across separate Ray Reconstruction and Super Resolution build batches
    /// so the percentage reflects all models together instead of jumping toward 90% during RR.
    /// </summary>
    internal sealed class CompileProgressTracker
    {
        private enum Batch { None, Rr, Sr }

        private int _expectedRr;
        private int _expectedSr;
        private int _rrTotal;
        private int _srTotal;
        private int _rrDone;
        private int _srDone;
        private bool _rrBatchFinished;
        private Batch _activeBatch = Batch.None;
        private readonly HashSet<string> _placed = new(StringComparer.OrdinalIgnoreCase);
        private string? _lastModelKey;
        private double _activeSubFrac;
        private string? _lastMessage;

        public int CompletedCount => _placed.Count;

        public void Reset(int expectedRr, int expectedSr)
        {
            _expectedRr = Math.Max(0, expectedRr);
            _expectedSr = Math.Max(0, expectedSr);
            _rrTotal = 0;
            _srTotal = 0;
            _rrDone = 0;
            _srDone = 0;
            _rrBatchFinished = false;
            _activeBatch = Batch.None;
            _placed.Clear();
            _lastModelKey = null;
            _activeSubFrac = 0;
            _lastMessage = null;
        }

        public StageUpdate? Parse(string line)
        {
            if (string.IsNullOrWhiteSpace(line))
                return null;

            string t = line.Trim();

            // Batch headers with exact model list, e.g. "Building the Ray Reconstruction models (rr-d, rr-e, rr-f)..."
            var batchHeader = BatchHeaderRegex().Match(t);
            if (batchHeader.Success)
            {
                bool isRr = batchHeader.Groups[1].Value.Contains("Ray Reconstruction", StringComparison.OrdinalIgnoreCase);
                int count = CountModelsInList(batchHeader.Groups[2].Value);
                if (isRr)
                {
                    _activeBatch = Batch.Rr;
                    if (count > 0) _rrTotal = count;
                    _activeSubFrac = 0;
                    _lastModelKey = null;
                    var (floor, cap) = ComputeBounds();
                    return Emit(PickPhrase(
                    [
                        "Building Ray Reconstruction models...",
                        "Building Ray Reconstruction models...",
                        "Teaching RR weights to run on Radeon..."
                    ]), floor, cap);
                }
                else
                {
                    if (_rrTotal > 0 || _rrDone > 0) _rrBatchFinished = true;
                    _activeBatch = Batch.Sr;
                    if (count > 0) _srTotal = count;
                    _activeSubFrac = 0;
                    _lastModelKey = null;
                    var (floor, cap) = ComputeBounds();
                    return Emit(PickPhrase(
                    [
                        "Building Super Resolution models...",
                        "Building Super Resolution models...",
                        "Translating SR models to native AMD shaders..."
                    ]), floor, cap);
                }
            }

            // Completed model output line: e.g. "  C:\...\engine-models\abc\rr-f (42 files)"
            var placed = PlacedModelRegex().Match(t);
            if (placed.Success)
            {
                string model = placed.Groups[1].Value;
                if (_placed.Add(model))
                {
                    if (model.StartsWith("rr-", StringComparison.OrdinalIgnoreCase))
                        _rrDone = Math.Max(_rrDone, _placed.Count(m => m.StartsWith("rr-", StringComparison.OrdinalIgnoreCase)));
                    else
                        _srDone = Math.Max(_srDone, _placed.Count(m => !m.StartsWith("rr-", StringComparison.OrdinalIgnoreCase)));
                }
                _activeSubFrac = 0;
                _lastModelKey = null;
                var (floor, cap) = ComputeBounds(includeActive: false);
                return Emit(PickPhrase(
                [
                    $"Finished {model}.",
                    $"{model} is ready."
                ]), floor, cap, model);
            }

            // Builder's explicit batch progress fraction: "[###---] 2/6  m: compiling  2m 00s"
            var barMatch = ProgressBarRegex().Match(t);
            if (barMatch.Success && int.TryParse(barMatch.Groups[1].Value, out int done) && int.TryParse(barMatch.Groups[2].Value, out int tot) && tot > 0)
            {
                string stepPart = barMatch.Groups[3].Value.Trim();
                bool stepIsRr = stepPart.Contains("rr-", StringComparison.OrdinalIgnoreCase);
                bool stepIsSr = ModelStepRegex().IsMatch(stepPart) && !stepIsRr;

                if (_activeBatch == Batch.Rr || (stepIsRr && _activeBatch == Batch.None))
                {
                    _activeBatch = Batch.Rr;
                    _rrTotal = Math.Max(_rrTotal, tot);
                    _rrDone = Math.Max(_rrDone, Math.Min(_rrTotal, done));
                }
                else if (_activeBatch == Batch.Sr || stepIsSr)
                {
                    if (_rrTotal > 0 || _rrDone > 0) _rrBatchFinished = true;
                    _activeBatch = Batch.Sr;
                    _srTotal = Math.Max(_srTotal, tot);
                    _srDone = Math.Max(_srDone, Math.Min(_srTotal, done));
                }

                var friendly = TranslateStepText(stepPart, out double subFrac, out string? modelKey);
                if (subFrac > 0)
                    UpdateSubFrac(modelKey, subFrac);

                var (floor, cap) = ComputeBounds();
                return Emit(friendly ?? $"Building models ({done}/{tot})...", floor, cap);
            }

            if (t.Contains("Unpacking the installer's Python", StringComparison.OrdinalIgnoreCase))
                return Emit("Unpacking bundled Python...", 4, 8);

            if (t.Contains("Downloading DLSS 310.9.16", StringComparison.OrdinalIgnoreCase) ||
                t.Contains("DOWNLOAD nvngx_dlss.dll", StringComparison.OrdinalIgnoreCase) ||
                t.Contains("Downloading nvngx_dlss.dll", StringComparison.OrdinalIgnoreCase))
                return Emit(PickPhrase(DlssLines, _lastMessage), 8, 14);

            if (t.Contains("Downloading DLSS Ray Reconstruction", StringComparison.OrdinalIgnoreCase) ||
                t.Contains("DOWNLOAD nvngx_dlssd.dll", StringComparison.OrdinalIgnoreCase) ||
                t.Contains("Downloading nvngx_dlssd.dll", StringComparison.OrdinalIgnoreCase))
                return Emit(PickPhrase(DlssdLines, _lastMessage), 11, 18);

            if (t.Contains("DOWNLOAD nvidia-driver", StringComparison.OrdinalIgnoreCase))
                return Emit(PickPhrase(DriverLines, _lastMessage), 18, 76);

            if (t.Contains("DOWNLOAD 7zr", StringComparison.OrdinalIgnoreCase))
                return Emit(PickPhrase(SevenZipLines, _lastMessage), 76, 80);

            if (t.Contains("DOWNLOAD amd_fidelityfx_denoiser", StringComparison.OrdinalIgnoreCase))
                return Emit(PickPhrase(FsrRrLines, _lastMessage), 84, 90);

            if (t.Contains("DLL installation verified", StringComparison.OrdinalIgnoreCase))
                return Emit("NVIDIA files look good.", 92, 95);

            var legacyPct = LegacyDownloadPctRegex().Match(t);
            if (legacyPct.Success && int.TryParse(legacyPct.Groups[2].Value, out int lp))
            {
                string fName = legacyPct.Groups[1].Value;
                double bar = 20.0 + Math.Clamp(lp / 100.0, 0, 1) * 65.0;
                return Emit($"Downloading {fName} ({lp}%)...", bar, Math.Min(88, bar + 2));
            }

            if (t.Contains("Downloading NVIDIA driver", StringComparison.OrdinalIgnoreCase))
                return Emit(PickPhrase(DriverLines, _lastMessage), 13, 18);

            if (t.Contains("Could not extract", StringComparison.OrdinalIgnoreCase))
                return null;

            if (t.Contains("extracting NGX", StringComparison.OrdinalIgnoreCase))
                return Emit("Pulling _nvngx.dll out of the archive...", 18, 20);

            if (t.Contains("NVIDIA DLLs installed and verified", StringComparison.OrdinalIgnoreCase) ||
                t.Contains("NVIDIA DLLs are already installed and verified", StringComparison.OrdinalIgnoreCase))
                return Emit("NVIDIA files ready and verified.", ModelsStart, ModelsStart + 2);

            if (t.Contains("Using the engine models built earlier", StringComparison.OrdinalIgnoreCase) ||
                t.Contains("are up to date", StringComparison.OrdinalIgnoreCase))
                return Emit("Models are already built, skipping compile.", ModelsEnd - 2, ModelsEnd);

            if (t.Contains("DLSS: extracting kernels", StringComparison.OrdinalIgnoreCase))
            {
                UpdateSubFrac(_lastModelKey, 0.08);
                var (floor, cap) = ComputeBounds();
                return Emit("Unpacking DLSS kernels...", floor, cap);
            }

            if (t.Contains("emptying the network kernels", StringComparison.OrdinalIgnoreCase))
            {
                UpdateSubFrac(_lastModelKey, 0.14);
                var (floor, cap) = ComputeBounds();
                return Emit("Preparing network kernels...", floor, cap);
            }

            if (t.Contains("Installed:", StringComparison.OrdinalIgnoreCase) &&
                t.Contains("amd_fidelityfx_denoiser_dx12.dll", StringComparison.OrdinalIgnoreCase))
                return Emit("AMD FSR Ray Regeneration added.", 95, 96);

            if (t.Contains("Universal engine models are in ", StringComparison.OrdinalIgnoreCase) ||
                t.Contains("Engine models are in ", StringComparison.OrdinalIgnoreCase))
                return Emit("All models verified and ready.", ModelsEnd, ModelsEnd + 1);

            if (t.Contains("FSR Ray Regeneration", StringComparison.OrdinalIgnoreCase) && t.Contains("Installed", StringComparison.OrdinalIgnoreCase))
                return Emit("AMD FSR Ray Regeneration added.", 95, 96);

            if (t.Contains("FSR Ray Regeneration", StringComparison.OrdinalIgnoreCase))
                return Emit(PickPhrase(FsrRrLines, _lastMessage), 94, 96);

            if (t.Contains("OptiPatcher", StringComparison.OrdinalIgnoreCase))
                return Emit("Installing OptiPatcher...", 96, 97);

            if (t.Contains("Streamline", StringComparison.OrdinalIgnoreCase) || t.Contains("Frame Generation", StringComparison.OrdinalIgnoreCase))
                return Emit("Setting up DLSS Frame Generation...", 97, 99);

            if (t.Equals("Done.", StringComparison.OrdinalIgnoreCase) || t.Contains("D4R Universal is ready!", StringComparison.OrdinalIgnoreCase))
                return Emit(PickDoneMessage(), 100, 100);

            var stepMsg = TranslateStepText(t, out double fracInModel, out string? stepModel);
            if (stepMsg != null)
            {
                if (stepModel != null)
                {
                    if (stepModel.StartsWith("rr-", StringComparison.OrdinalIgnoreCase))
                        _activeBatch = Batch.Rr;
                    else
                        _activeBatch = Batch.Sr;
                }
                UpdateSubFrac(stepModel, fracInModel);
                var (floor, cap) = ComputeBounds();
                return Emit(stepMsg, floor, cap);
            }

            return null;
        }

        private void UpdateSubFrac(string? modelKey, double subFrac)
        {
            if (modelKey != null && !string.Equals(modelKey, _lastModelKey, StringComparison.OrdinalIgnoreCase))
            {
                _lastModelKey = modelKey;
                _activeSubFrac = subFrac;
            }
            else
            {
                _activeSubFrac = Math.Max(_activeSubFrac, subFrac);
            }
        }

        private (double Floor, double Cap) ComputeBounds(bool includeActive = true)
        {
            int effRrTotal = _rrTotal > 0 ? _rrTotal : (_rrBatchFinished ? _rrDone : _expectedRr);
            int effSrTotal = _srTotal > 0 ? _srTotal : _expectedSr;
            int effRrDone = _rrBatchFinished ? effRrTotal : Math.Min(effRrTotal, _rrDone);
            int effSrDone = Math.Min(effSrTotal, _srDone);

            double totalW = effRrTotal * RrModelWeight + effSrTotal * SrModelWeight;
            if (totalW <= 0)
                return (ModelsStart, ModelsStart + 6);

            double doneW = effRrDone * RrModelWeight + effSrDone * SrModelWeight;
            double activeW = _activeBatch == Batch.Rr ? RrModelWeight : SrModelWeight;

            // Keep the bar strictly inside the current model's slice so it never jumps ahead of remaining models
            double activeFloorW = includeActive ? Math.Min(activeW * 0.85, _activeSubFrac * activeW * 0.85) : 0;
            double activeCapW = includeActive ? Math.Min(activeW * 0.72, Math.Max(_activeSubFrac, 0.25) * activeW * 0.90) : 0;

            double floor = ModelsStart + Math.Clamp((doneW + activeFloorW) / totalW, 0, 1) * ModelsSpan;
            double cap = ModelsStart + Math.Clamp((doneW + activeCapW) / totalW, 0, 1) * ModelsSpan;

            floor = Math.Min(ModelsEnd, floor);
            cap = Math.Clamp(Math.Max(floor, cap), ModelsStart, ModelsEnd);
            return (floor, cap);
        }

        private StageUpdate Emit(string message, double? floor = null, double? cap = null, string? activeModel = null)
        {
            _lastMessage = message;
            return new StageUpdate(message, floor, cap, activeModel);
        }

        private static int CountModelsInList(string listText)
        {
            if (string.IsNullOrWhiteSpace(listText)) return 0;
            return listText.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                           .Count(s => ModelIdRegex().IsMatch(s));
        }
    }

    public static StageUpdate? Parse(string line, int completedModels, int totalModels)
    {
        var tracker = new CompileProgressTracker();
        tracker.Reset(0, Math.Max(1, totalModels));
        for (int i = 0; i < completedModels; i++)
            tracker.Parse($@"\engine-models\x\m{i} (1 files)");
        return tracker.Parse(line);
    }

    private static string? TranslateStepText(string text, out double subFrac, out string? modelKey)
    {
        var model = ModelStepRegex().Match(text);
        modelKey = model.Success ? model.Groups[1].Value : null;
        string m = modelKey ?? "model";

        if (text.Contains("test frame", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.14; return $"Running a test frame for {m}..."; }
        if (text.Contains("reading weights", StringComparison.OrdinalIgnoreCase) || text.Contains("tables", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.28; return $"Reading weights for {m}..."; }
        if (text.Contains("compiling", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.48; return PickPhrase([$"Compiling {m}...", $"Rebuilding {m} for your Radeon..."]); }
        if (text.Contains("D3D12 shaders", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.68; return PickPhrase([$"Building D3D12 shaders for {m}...", $"Turning {m} kernels into D3D12 shaders..."]); }
        if (text.Contains("HIP network", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.80; return $"Tuning HIP kernels for {m}..."; }
        if (text.Contains("checking", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.90; return PickPhrase([$"Checking {m} output...", $"Verifying {m} matches bit for bit..."]); }
        subFrac = 0;
        return null;
    }

    [GeneratedRegex(@"Building the (Ray Reconstruction|Super Resolution) models\s*\(([^)]+)\)", RegexOptions.IgnoreCase)]
    private static partial Regex BatchHeaderRegex();

    [GeneratedRegex(@"^(rr-[a-z0-9-]+|[klmef](?:-ldr)?)$", RegexOptions.IgnoreCase)]
    private static partial Regex ModelIdRegex();

    [GeneratedRegex(@"\\(rr-[a-z0-9-]+|[klmef](?:-ldr)?)\s+\(\d+\s+files\)", RegexOptions.IgnoreCase)]
    private static partial Regex PlacedModelRegex();

    [GeneratedRegex(@"\[[#-]+\]\s+(\d+)/(\d+)\s+(.+)$")]
    private static partial Regex ProgressBarRegex();

    [GeneratedRegex(@"\b(rr-[a-z0-9-]+|[klmef](?:-ldr)?)\s*:", RegexOptions.IgnoreCase)]
    private static partial Regex ModelStepRegex();

    [GeneratedRegex(@"^([A-Za-z0-9_.-]+\.(?:dll|exe))\s+[\d.]+\s+MiB\s+/\s+[\d.]+\s+MiB\s+\((\d+)%\)", RegexOptions.IgnoreCase)]
    private static partial Regex LegacyDownloadPctRegex();
}

internal sealed partial record DependencyManifest(
    string? DlssVersion,
    string DlssLicenseUrl,
    string? DriverVersion,
    string DriverLicenseUrl,
    string? FsrRrVersion,
    string? FsrRrSdkTag,
    string FsrRrLicenseUrl,
    string? OptiPatcherVersion,
    string? StreamlineVersion,
    string StreamlineLicenseUrl,
    string? CachedDlssVersion,
    string? CachedFsrRrVersion)
{
    public const string DefaultDlssLicenseUrl = "https://github.com/NVIDIA/DLSS/blob/main/LICENSE.txt";
    public const string DefaultDriverLicenseUrl = "https://www.nvidia.com/en-us/drivers/nvidia-license/";
    public const string DefaultFsrRrLicenseUrl = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK";
    public const string DefaultStreamlineLicenseUrl = "https://github.com/NVIDIA-RTX/Streamline/blob/main/license.txt";

    public static readonly DependencyManifest Empty = new(
        null, DefaultDlssLicenseUrl,
        null, DefaultDriverLicenseUrl,
        null, null, DefaultFsrRrLicenseUrl,
        null,
        null, DefaultStreamlineLicenseUrl,
        null, null);

    public string NvidiaGuardrailKey => $"{DlssVersion ?? "unknown"}|{DriverVersion ?? "unknown"}";
    public string FsrRrGuardrailKey => $"{FsrRrSdkTag ?? "unknown"}|{FsrRrVersion ?? "unknown"}";

    /// <summary>
    /// True when the selected release declares a different DLSS binary version than the cached nvngx_dlss.dll.
    /// Does not falsely flag compatible cached NGX driver cores that the installer script reuses.
    /// </summary>
    public bool HasUpdatedDlssVersion =>
        !string.IsNullOrWhiteSpace(DlssVersion) &&
        !string.IsNullOrWhiteSpace(CachedDlssVersion) &&
        !string.Equals(NormalizeVer(DlssVersion), NormalizeVer(CachedDlssVersion), StringComparison.OrdinalIgnoreCase);

    public string FormatNvidiaDetails()
    {
        var parts = new List<string>(2);
        string? dlss = DlssVersion ?? CachedDlssVersion;
        if (!string.IsNullOrWhiteSpace(dlss)) parts.Add($"DLSS {dlss}");
        if (!string.IsNullOrWhiteSpace(DriverVersion)) parts.Add($"driver {DriverVersion} NGX");
        return parts.Count > 0 ? $" ({string.Join(" · ", parts)})" : "";
    }

    public string FormatFsrRrDetails()
    {
        string? ver = FsrRrVersion ?? CachedFsrRrVersion;
        if (!string.IsNullOrWhiteSpace(ver)) return $" ({ver})";
        if (!string.IsNullOrWhiteSpace(FsrRrSdkTag)) return $" (FidelityFX {FsrRrSdkTag.TrimStart('v', 'V')})";
        return "";
    }

    public static DependencyManifest Resolve(InstallEnvironment env, string? selectedReleaseDir = null)
    {
        // Inspect candidate scripts in priority order: selected cached release first, then local package script.
        var candidateScripts = new List<string>();
        if (!string.IsNullOrWhiteSpace(selectedReleaseDir) && Directory.Exists(selectedReleaseDir))
        {
            var ep = InstallerEntrypoint.Discover(selectedReleaseDir, env.CacheDir);
            if (ep != null && File.Exists(ep.ScriptPath))
                candidateScripts.Add(ep.ScriptPath);
        }
        if (!string.IsNullOrWhiteSpace(env.InstallScriptPath) && File.Exists(env.InstallScriptPath))
            candidateScripts.Add(env.InstallScriptPath);
        return FromScripts(env, candidateScripts);
    }

    /// <summary>What SCRIPTS name, the first one that names a dependency wins.</summary>
    public static DependencyManifest FromScripts(InstallEnvironment env, IReadOnlyList<string> scripts)
    {
        string? dlssVer = null;
        string? dlssLic = null;
        string? driverVer = null;
        string? driverLic = null;
        string? fsrVer = null;
        string? fsrSdk = null;
        string? fsrLic = null;
        string? optiVer = null;
        string? slVer = null;
        string? slLic = null;

        foreach (string path in scripts)
        {
            string text;
            try { text = File.ReadAllText(path); }
            catch { continue; }

            if (driverVer == null)
            {
                var m = DriverUrlVerRegex().Match(text);
                if (m.Success)
                    driverVer = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
            }
            if (driverLic == null)
            {
                var m = DriverLicVarRegex().Match(text);
                if (m.Success) driverLic = m.Groups[1].Value;
            }
            if (dlssVer == null)
            {
                var m = DlssUrlVerRegex().Match(text);
                if (m.Success) dlssVer = m.Groups[1].Value;
                else
                {
                    var mc = DlssCommentVerRegex().Match(text);
                    if (mc.Success) dlssVer = mc.Groups[1].Value;
                }
            }
            if (dlssLic == null)
            {
                var m = DlssLicVarRegex().Match(text);
                if (m.Success) dlssLic = m.Groups[1].Value;
            }
            if (fsrSdk == null)
            {
                var m = FsrSdkVerRegex().Match(text);
                if (m.Success) fsrSdk = m.Groups[1].Value;
            }
            if (fsrVer == null)
            {
                var m = FsrVerCommentRegex().Match(text);
                if (m.Success) fsrVer = m.Groups[1].Value;
            }
            if (fsrLic == null)
            {
                var m = FsrLicVarRegex().Match(text);
                if (m.Success) fsrLic = m.Groups[1].Value;
            }
            if (optiVer == null)
            {
                var m = OptiPatcherVerVarRegex().Match(text);
                if (m.Success) optiVer = m.Groups[1].Value;
                else
                {
                    var mu = OptiPatcherUrlVerRegex().Match(text);
                    if (mu.Success) optiVer = mu.Groups[1].Value;
                }
            }
            if (slVer == null)
            {
                var m = StreamlineUrlVerRegex().Match(text);
                if (m.Success) slVer = m.Groups[1].Value;
            }
            if (slLic == null)
            {
                var m = StreamlineLicVarRegex().Match(text);
                if (m.Success) slLic = m.Groups[1].Value;
            }
        }

        string runtimeDlss = Path.Combine(env.RuntimeDir, "nvngx_dlss.dll");
        string cachedNvidiaDir = InstallEnvironment.ResolveSubCacheDir(env.CacheDir, "nvidia");
        string? cachedDlssVer = ReadDllVersion(runtimeDlss) ?? ReadDllVersion(Path.Combine(cachedNvidiaDir, "nvngx_dlss.dll"));
        string? cachedFsrFile = InstallEnvironment.FindFsrRrCachedFile(env.CacheDir);
        string? cachedFsrVer = null;
        if (cachedFsrFile != null)
        {
            var fm = FsrFileNameVerRegex().Match(Path.GetFileName(cachedFsrFile));
            cachedFsrVer = fm.Success ? fm.Groups[1].Value : ReadDllVersion(cachedFsrFile);
        }
        if (optiVer == null)
        {
            string? cachedOp = InstallEnvironment.FindOptiPatcherCachedFile(env.CacheDir);
            if (cachedOp != null)
            {
                var om = OptiPatcherFileNameVerRegex().Match(Path.GetFileName(cachedOp));
                if (om.Success) optiVer = om.Groups[1].Value;
            }
        }

        // If script did not spell out DLSS version (e.g. pinned commit SHA URL), fall back to cached DLL version.
        dlssVer ??= cachedDlssVer;
        string finalDlssLic = dlssLic
            ?? (!string.IsNullOrWhiteSpace(dlssVer)
                ? $"https://github.com/NVIDIA/DLSS/blob/v{dlssVer.TrimStart('v', 'V')}/LICENSE.txt"
                : DefaultDlssLicenseUrl);
        string finalFsrLic = fsrLic
            ?? (!string.IsNullOrWhiteSpace(fsrSdk)
                ? $"https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/{fsrSdk}/Kits/FidelityFX/docs/license.md"
                : DefaultFsrRrLicenseUrl);

        return new DependencyManifest(
            DlssVersion: dlssVer,
            DlssLicenseUrl: finalDlssLic,
            DriverVersion: driverVer,
            DriverLicenseUrl: driverLic ?? DefaultDriverLicenseUrl,
            FsrRrVersion: fsrVer ?? cachedFsrVer,
            FsrRrSdkTag: fsrSdk,
            FsrRrLicenseUrl: finalFsrLic,
            OptiPatcherVersion: optiVer,
            StreamlineVersion: slVer,
            StreamlineLicenseUrl: slLic ?? DefaultStreamlineLicenseUrl,
            CachedDlssVersion: cachedDlssVer,
            CachedFsrRrVersion: cachedFsrVer);
    }

    private static string? ReadDllVersion(string path)
    {
        try
        {
            if (!File.Exists(path)) return null;
            var vi = System.Diagnostics.FileVersionInfo.GetVersionInfo(path);
            string raw = !string.IsNullOrWhiteSpace(vi.ProductVersion) ? vi.ProductVersion : (vi.FileVersion ?? "");
            if (string.IsNullOrWhiteSpace(raw)) return null;
            // Convert Windows comma-separated versions ("310,9,16,0") into clean dotted versions ("310.9.16").
            string normalized = raw.Replace(',', '.').Trim();
            var parts = normalized.Split('.', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            if (parts.Length >= 4 && parts[3] == "0") return string.Join(".", parts.Take(3));
            if (parts.Length >= 3) return string.Join(".", parts.Take(Math.Min(parts.Length, 4)));
            return normalized;
        }
        catch { return null; }
    }

    private static string NormalizeVer(string v) => v.Trim().TrimStart('v', 'V').Replace(',', '.');

    [GeneratedRegex(@"download\.nvidia\.com/[^'""\s]*/Windows/(\d+\.\d+(?:\.\d+)?)/|(\d{3}\.\d{2}(?:\.\d+)?)-desktop-win", RegexOptions.IgnoreCase)]
    private static partial Regex DriverUrlVerRegex();

    [GeneratedRegex(@"(?:\$DriverLicense|DRIVER_LICENSE)\s*=\s*['""](https?://[^'""]+)['""]", RegexOptions.IgnoreCase)]
    private static partial Regex DriverLicVarRegex();

    [GeneratedRegex(@"github\.com/NVIDIA/DLSS/(?:blob/)?v(\d+\.\d+\.\d+(?:\.\d+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex DlssUrlVerRegex();

    [GeneratedRegex(@"\bDLSS\s+(\d+\.\d+\.\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex DlssCommentVerRegex();

    [GeneratedRegex(@"(?:\$DlssLicense|DLSS_LICENSE)\s*=\s*['""](https?://[^'""]+)['""]", RegexOptions.IgnoreCase)]
    private static partial Regex DlssLicVarRegex();

    [GeneratedRegex(@"FidelityFX-SDK/(?:blob/)?(v?\d+\.\d+\.\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex FsrSdkVerRegex();

    [GeneratedRegex(@"signed binary\s+(\d+\.\d+\.\d+(?:\.\d+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex FsrVerCommentRegex();

    [GeneratedRegex(@"(?:\$FsrRrLicense|FSR_RR_LICENSE)\s*=\s*['""](https?://[^'""]+)['""]", RegexOptions.IgnoreCase)]
    private static partial Regex FsrLicVarRegex();

    [GeneratedRegex(@"(?:\$OptiPatcherVersion|OPTIPATCHER_VERSION)\s*=\s*['""]([0-9.]+)['""]", RegexOptions.IgnoreCase)]
    private static partial Regex OptiPatcherVerVarRegex();

    [GeneratedRegex(@"OptiPatcher/releases/download/v([0-9.]+)", RegexOptions.IgnoreCase)]
    private static partial Regex OptiPatcherUrlVerRegex();

    [GeneratedRegex(@"Streamline/releases/download/v([0-9.]+)", RegexOptions.IgnoreCase)]
    private static partial Regex StreamlineUrlVerRegex();

    [GeneratedRegex(@"(?:\$StreamlineLicense|STREAMLINE_LICENSE)\s*=\s*['""](https?://[^'""]+)['""]", RegexOptions.IgnoreCase)]
    private static partial Regex StreamlineLicVarRegex();

    [GeneratedRegex(@"denoiser_dx12-(\d+\.\d+\.\d+(?:\.\d+)?)\.dll", RegexOptions.IgnoreCase)]
    private static partial Regex FsrFileNameVerRegex();

    [GeneratedRegex(@"OptiPatcher_v?([0-9.]+)\.asi", RegexOptions.IgnoreCase)]
    private static partial Regex OptiPatcherFileNameVerRegex();
}
