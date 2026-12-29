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
    public required bool HasFrameGenSupport { get; init; }
    public required bool NvidiaCached { get; init; }
    public required bool FsrRrCached { get; init; }
    public required bool OptiPatcherCached { get; init; }
    public required bool StreamlineCached { get; init; }
    public required string? MissingReason { get; init; }
    public required double FreeDiskGb { get; init; }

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
        bool hasFg = hasOptiIni && File.Exists(Path.Combine(runtime, "fg", "dlssg", "nvngx.dll_dlssg_host.dll"));

        string nvidiaDir = Path.Combine(cache, "nvidia");
        bool nvidiaCached =
            IsNonEmpty(Path.Combine(nvidiaDir, "nvngx_dlss.dll")) &&
            IsNonEmpty(Path.Combine(nvidiaDir, "nvngx_dlssd.dll")) &&
            IsNonEmpty(Path.Combine(nvidiaDir, "_nvngx.dll"));

        bool fsrRrCached = IsNonEmpty(Path.Combine(cache, "amd", "amd_fidelityfx_denoiser_dx12-1.2.1.4555.dll"));
        bool optiPatcherCached = IsNonEmpty(Path.Combine(cache, "optipatcher", "OptiPatcher_v0.42.asi"));
        string dlssgDir = Path.Combine(nvidiaDir, "dlssg");
        bool streamlineCached =
            IsNonEmpty(Path.Combine(dlssgDir, "nvngx_dlssg.dll")) &&
            IsNonEmpty(Path.Combine(dlssgDir, "sl.interposer.dll")) &&
            IsNonEmpty(Path.Combine(dlssgDir, "sl.common.dll")) &&
            IsNonEmpty(Path.Combine(dlssgDir, "sl.dlss_g.dll")) &&
            IsNonEmpty(Path.Combine(dlssgDir, "sl.reflex.dll")) &&
            IsNonEmpty(Path.Combine(dlssgDir, "sl.pcl.dll"));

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
            HasFrameGenSupport = hasFg,
            NvidiaCached = nvidiaCached,
            FsrRrCached = fsrRrCached,
            OptiPatcherCached = optiPatcherCached,
            StreamlineCached = streamlineCached,
            MissingReason = missingReason,
            FreeDiskGb = freeGb
        };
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
        "NoFsrRr", "NoOptiPatcher", "Folder", "PackageRoot", "Root", "Source", "GamePath", "Game", "Models", "Universal"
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
    private const double ModelsSpan = 70.0; // 20% -> 90%

    public static StageUpdate? Parse(string line, int completedModels, int totalModels)
    {
        if (string.IsNullOrWhiteSpace(line))
            return null;

        string t = line.Trim();
        int safeTotal = Math.Max(1, totalModels);
        double slice = ModelsSpan / safeTotal;
        double doneBase = ModelsStart + Math.Clamp((double)completedModels / safeTotal, 0, 1) * ModelsSpan;

        // Completed model output line: e.g. "  C:\...\engine-models\abc\rr-f (42 files)"
        var placed = PlacedModelRegex().Match(t);
        if (placed.Success)
        {
            string model = placed.Groups[1].Value;
            double nextBase = ModelsStart + Math.Clamp((double)(completedModels + 1) / safeTotal, 0, 1) * ModelsSpan;
            return new StageUpdate($"Finished {model} — verified and packed.", nextBase, Math.Min(90, nextBase + slice * 0.85), model);
        }

        // Builder's explicit progress fraction: "[###---] 3/9  ..."
        var barMatch = ProgressBarRegex().Match(t);
        if (barMatch.Success && int.TryParse(barMatch.Groups[1].Value, out int done) && int.TryParse(barMatch.Groups[2].Value, out int tot) && tot > 0)
        {
            string stepPart = barMatch.Groups[3].Value.Trim();
            double frac = Math.Clamp((double)done / tot, 0, 1);
            double pct = ModelsStart + frac * ModelsSpan;
            double cap = Math.Min(90, pct + (ModelsSpan / Math.Max(1, tot)) * 0.80);
            var friendly = TranslateStepText(stepPart, out double subFrac);
            if (subFrac > 0)
                pct = Math.Min(cap, pct + (ModelsSpan / Math.Max(1, tot)) * subFrac * 0.75);
            return new StageUpdate(friendly ?? $"Compiling models ({done}/{tot})...", pct, cap);
        }

        if (t.Contains("Unpacking the installer's Python", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Unpacking a pocket-sized Python...", 4, 8);

        if (t.Contains("Downloading DLSS 310.9.16", StringComparison.OrdinalIgnoreCase) ||
            t.Contains("DOWNLOAD nvngx_dlss.dll", StringComparison.OrdinalIgnoreCase) ||
            t.Contains("Downloading nvngx_dlss.dll", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Fetching NVIDIA's DLSS files...", 8, 15);

        if (t.Contains("Downloading DLSS Ray Reconstruction", StringComparison.OrdinalIgnoreCase) ||
            t.Contains("DOWNLOAD nvngx_dlssd.dll", StringComparison.OrdinalIgnoreCase) ||
            t.Contains("Downloading nvngx_dlssd.dll", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Grabbing Ray Reconstruction weights...", 11, 20);

        if (t.Contains("DOWNLOAD nvidia-driver", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Downloading driver archive (just peeking inside, no installs)...", 18, 78);

        if (t.Contains("DOWNLOAD 7zr", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Fetching 7-Zip extractor...", 78, 82);

        if (t.Contains("DOWNLOAD amd_fidelityfx_denoiser", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Fetching AMD FSR Ray Regeneration denoiser...", 84, 90);

        if (t.Contains("DLL installation verified", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("NVIDIA DLLs installed and verified.", 92, 95);

        var legacyPct = LegacyDownloadPctRegex().Match(t);
        if (legacyPct.Success && int.TryParse(legacyPct.Groups[2].Value, out int lp))
        {
            string fName = legacyPct.Groups[1].Value;
            double bar = 20.0 + Math.Clamp(lp / 100.0, 0, 1) * 65.0;
            return new StageUpdate($"Downloading {fName} ({lp}%)...", bar, Math.Min(88, bar + 2));
        }

        if (t.Contains("Downloading NVIDIA driver", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Downloading driver archive (just peeking inside, no installs)...", 13, 18);

        if (t.Contains("Could not extract", StringComparison.OrdinalIgnoreCase))
            return null;

        if (t.Contains("extracting NGX", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Extracting _nvngx.dll without touching your drivers...", 18, 20);

        if (t.Contains("NVIDIA DLLs installed and verified", StringComparison.OrdinalIgnoreCase) ||
            t.Contains("NVIDIA DLLs are already installed and verified", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("NVIDIA files verified — SHA-256 checks out.", ModelsStart, Math.Min(90, ModelsStart + slice * 0.75));

        if (t.Contains("Using the engine models built earlier", StringComparison.OrdinalIgnoreCase) ||
            t.Contains("are up to date", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Cache hit! Reusing already-built models.", 90, 91);

        if (t.Contains("Building the Ray Reconstruction models", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Turning Ray Reconstruction green → red...", ModelsStart + 1, Math.Min(90, doneBase + slice * 0.80));

        if (t.Contains("Building the Super Resolution models", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Translating Super Resolution math into Radeon silicon...", doneBase, Math.Min(90, doneBase + slice * 0.80));

        if (t.Contains("DLSS: extracting kernels", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Unpacking DLSS kernels for surgery...", doneBase + slice * 0.08, Math.Min(90, doneBase + slice * 0.80));

        if (t.Contains("emptying the network kernels", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Trimming fat for faster test frames...", doneBase + slice * 0.12, Math.Min(90, doneBase + slice * 0.80));

        if (t.Contains("Installed:", StringComparison.OrdinalIgnoreCase) &&
            t.Contains("amd_fidelityfx_denoiser_dx12.dll", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Added AMD's FSR Ray Regeneration option.", 94, 95);

        if (t.Contains("Universal engine models are in ", StringComparison.OrdinalIgnoreCase) ||
            t.Contains("Engine models are in ", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Engine models verified and ready.", 90, 92);

        if (t.Contains("FSR Ray Regeneration", StringComparison.OrdinalIgnoreCase) && t.Contains("Installed", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Added AMD's FSR Ray Regeneration option.", 94, 95);

        if (t.Contains("FSR Ray Regeneration", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Adding AMD's FSR Ray Regeneration option...", 91, 94);

        if (t.Contains("OptiPatcher", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Adding OptiPatcher plugin...", 94, 97);

        if (t.Contains("Streamline", StringComparison.OrdinalIgnoreCase) || t.Contains("Frame Generation", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("Setting up DLSS Frame Generation...", 97, 99);

        if (t.Equals("Done.", StringComparison.OrdinalIgnoreCase) || t.Contains("D4R Universal is ready!", StringComparison.OrdinalIgnoreCase))
            return new StageUpdate("All done — green math is now speaking Radeon!", 100, 100);

        var stepMsg = TranslateStepText(t, out double fracInModel);
        if (stepMsg != null)
        {
            double pct = doneBase + slice * fracInModel;
            return new StageUpdate(stepMsg, pct, Math.Min(90, doneBase + slice * 0.85));
        }

        return null;
    }

    private static string? TranslateStepText(string text, out double subFrac)
    {
        var model = ModelStepRegex().Match(text);
        string m = model.Success ? model.Groups[1].Value : "model";

        if (text.Contains("test frame", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.15; return $"Running a quick sanity test frame on your GPU ({m})..."; }
        if (text.Contains("reading weights", StringComparison.OrdinalIgnoreCase) || text.Contains("tables", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.28; return $"Reading neural weights & lookup tables ({m})..."; }
        if (text.Contains("compiling", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.48; return $"Compiling {m} for Radeon silicon..."; }
        if (text.Contains("D3D12 shaders", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.65; return $"Forging native D3D12 shaders ({m})..."; }
        if (text.Contains("HIP network", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.78; return $"Tuning the HIP fast lane ({m})..."; }
        if (text.Contains("checking", StringComparison.OrdinalIgnoreCase))
        { subFrac = 0.90; return $"Double-checking every bit ({m})..."; }
        subFrac = 0;
        return null;
    }

    [GeneratedRegex(@"\\(rr-[a-z0-9-]+|[klmef](?:-ldr)?)\s+\(\d+\s+files\)", RegexOptions.IgnoreCase)]
    private static partial Regex PlacedModelRegex();

    [GeneratedRegex(@"\[[#-]+\]\s+(\d+)/(\d+)\s+(.+)$")]
    private static partial Regex ProgressBarRegex();

    [GeneratedRegex(@"\b(rr-[a-z0-9-]+|[klmef](?:-ldr)?)\s*:", RegexOptions.IgnoreCase)]
    private static partial Regex ModelStepRegex();

    [GeneratedRegex(@"^([A-Za-z0-9_.-]+\.(?:dll|exe))\s+[\d.]+\s+MiB\s+/\s+[\d.]+\s+MiB\s+\((\d+)%\)", RegexOptions.IgnoreCase)]
    private static partial Regex LegacyDownloadPctRegex();
}
