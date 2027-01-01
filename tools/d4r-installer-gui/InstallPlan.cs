using System.Collections.Concurrent;
using System.IO;
using System.Security.Cryptography;
using System.Text.RegularExpressions;

namespace D4RInstaller;

/// <summary>The third-party files the user ticked.</summary>
internal sealed record InstallChoices(bool Nvidia, bool FsrRr, bool OptiPatcher, bool FrameGeneration);

/// <summary>A download the user has to agree to before the script runs.</summary>
internal sealed record ThirdPartyDownload(string Name, string LicenseUrl);

/// <summary>What a release's installer is told and may download: decided here, without the window, so it can be tested.</summary>
internal static partial class InstallPlan
{
    /// <summary>
    /// The -Command text that runs a script and exits as it did. $? is false only when the script itself failed
    /// (exit 1; an uncaught error ends PowerShell with 1 by itself). $LASTEXITCODE alone is not enough: it also keeps the
    /// code of the last program a successful script ran, such as a check that answers "no" with 3.
    /// $ProgressPreference: Invoke-WebRequest in older scripts is many times slower with its progress bar.
    /// </summary>
    public static string PowerShellCommand(string scriptPath, IEnumerable<string> args)
    {
        static string Quote(string s) => "'" + s.Replace("'", "''") + "'";
        string invokedArgs = string.Join(" ", args.Select(a => a.StartsWith('-') ? a : Quote(a)));
        return $"$ProgressPreference='SilentlyContinue'; & {Quote(scriptPath)} {invokedArgs}; " +
               "if (-not $?) { if ($LASTEXITCODE) { exit $LASTEXITCODE }; exit 1 }; exit 0";
    }

    /// <summary>
    /// The switches that leave out what was not ticked. With -Yes the script takes a missing switch as a yes, so they do
    /// not depend on what the window shows.
    /// </summary>
    public static IEnumerable<string> SkipSwitches(InstallScriptCapabilities caps, InstallChoices choices)
    {
        if (!choices.FsrRr && caps.SupportsNoFsrRr) yield return "-NoFsrRr";
        if (!choices.OptiPatcher && caps.SupportsNoOptiPatcher) yield return "-NoOptiPatcher";
        if (!choices.FrameGeneration && caps.SupportsNoFrameGeneration) yield return "-NoFrameGeneration";
    }

    /// <summary>
    /// What this script builds for a selection: single models only with -Models, none only with -NoEngine, else all.
    /// CAPS null: the release is not extracted yet, so only all or none can be promised.
    /// </summary>
    public static IReadOnlyList<string> ModelsBuilt(InstallScriptCapabilities? caps, IReadOnlyList<string> selected, IReadOnlyList<string> all) =>
        selected.Count == 0
            ? (caps?.SupportsNoEngine != false ? selected : all)
            : (caps?.SupportsModels == true ? selected : all);

    /// <summary>
    /// What this script will download without the user having agreed to it: it was not ticked and the script cannot leave
    /// it out, or it was ticked for other versions (AGREED: what the window showed; ACTUAL: what the script names).
    /// Files already in the cache with a SHA-256 the script names are not downloaded again and need no consent.
    /// </summary>
    public static IReadOnlyList<ThirdPartyDownload> MissingConsent(
        InstallerEntrypoint entrypoint, InstallScriptCapabilities caps, InstallChoices choices, bool universal,
        string cacheDir, DependencyManifest agreed, DependencyManifest actual)
    {
        var missing = new List<ThirdPartyDownload>();
        if (entrypoint.Kind == InstallerScriptKind.Batch)
            missing.Add(new($"whatever {Path.GetFileName(entrypoint.ScriptPath)} downloads (this tool cannot tell, and answers its questions with yes)", ""));

        string text = "";   // unreadable: nothing in the cache can be matched, so everything needs a tick
        try { text = File.ReadAllText(entrypoint.ScriptPath); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        var hashes = PinnedHashes(text);

        bool nvidiaAgreed = choices.Nvidia && Same(agreed.DlssVersion, actual.DlssVersion) && Same(agreed.DriverVersion, actual.DriverVersion);
        if (!nvidiaAgreed && !NvidiaCacheMatches(hashes, cacheDir))
        {
            missing.Add(new(Describe("NVIDIA DLSS", actual.DlssVersion), actual.DlssLicenseUrl));
            missing.Add(new(Describe("NVIDIA NGX, from the driver", actual.DriverVersion), actual.DriverLicenseUrl));
        }

        void Optional(bool inScript, bool ticked, bool sameVersion, bool canSkip, Func<bool> cached, string name, string? version, string license)
        {
            bool runs = inScript && (ticked || !canSkip);
            if (runs && !(ticked && sameVersion) && !cached()) missing.Add(new(Describe(name, version), license));
        }

        Optional(text.Contains("FidelityFX-SDK", StringComparison.OrdinalIgnoreCase), choices.FsrRr,
            Same(agreed.FsrRrVersion, actual.FsrRrVersion) && Same(agreed.FsrRrSdkTag, actual.FsrRrSdkTag), caps.SupportsNoFsrRr,
            () => Matches(hashes, InstallEnvironment.FindFsrRrCachedFile(cacheDir)),
            "AMD FSR Ray Regeneration", actual.FsrRrVersion ?? actual.FsrRrSdkTag, actual.FsrRrLicenseUrl);
        if (universal) return missing;   // a Universal install has no game to put these into
        Optional(text.Contains("OptiPatcher/releases/download", StringComparison.OrdinalIgnoreCase), choices.OptiPatcher,
            Same(agreed.OptiPatcherVersion, actual.OptiPatcherVersion), caps.SupportsNoOptiPatcher,
            () => Matches(hashes, InstallEnvironment.FindOptiPatcherCachedFile(cacheDir)),
            "OptiPatcher", actual.OptiPatcherVersion, "https://github.com/optiscaler/OptiPatcher");
        Optional(text.Contains("Streamline/releases/download", StringComparison.OrdinalIgnoreCase), choices.FrameGeneration,
            Same(agreed.StreamlineVersion, actual.StreamlineVersion), caps.SupportsNoFrameGeneration,
            () => InstallEnvironment.StreamlineFiles.All(f => Matches(hashes, Path.Combine(cacheDir, "nvidia", "dlssg", f))),
            "NVIDIA Streamline (DLSS Frame Generation)", actual.StreamlineVersion, actual.StreamlineLicenseUrl);
        return missing;
    }

    /// <summary>Whether the cached NVIDIA files are the ones this script installs; null when it names no SHA-256.</summary>
    public static bool? NvidiaCacheMatches(string scriptPath, string cacheDir)
    {
        try
        {
            var hashes = PinnedHashes(File.ReadAllText(scriptPath));
            return hashes.Count == 0 ? null : NvidiaCacheMatches(hashes, cacheDir);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return null; }
    }

    private static bool NvidiaCacheMatches(HashSet<string> hashes, string cacheDir) =>
        NvidiaFileMatches(hashes, cacheDir, "nvngx_dlss.dll") &&
        NvidiaFileMatches(hashes, cacheDir, "nvngx_dlssd.dll") &&
        NvidiaFileMatches(hashes, cacheDir, "_nvngx.dll");

    /// <summary>
    /// install.ps1 keeps verified NVIDIA binaries in %LOCALAPPDATA%\d4r (and ngx\_nvngx.dll)
    /// as well as cache\nvidia\ or nvidia\. Checking all real locations avoids false "update" warnings
    /// when the exact pinned SHA-256 files are already installed while an older copy sits in cache\nvidia\.
    /// </summary>
    private static bool NvidiaFileMatches(HashSet<string> hashes, string cacheDir, string fileName) =>
        hashes.Count > 0 && InstallEnvironment.CandidateNvidiaPaths(cacheDir, fileName).Any(p => Matches(hashes, p));

    private static HashSet<string> PinnedHashes(string script) =>
        Sha256Regex().Matches(script).Select(m => m.Value.ToLowerInvariant()).ToHashSet();

    private static bool Matches(HashSet<string> hashes, string? path)
    {
        try { return hashes.Count > 0 && path != null && File.Exists(path) && hashes.Contains(HashOf(path)); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return false; }
    }

    private static readonly ConcurrentDictionary<(string Path, long Size, DateTime Written), string> Hashes = new();

    private static string HashOf(string path)
    {
        var info = new FileInfo(path);
        return Hashes.GetOrAdd((info.FullName, info.Length, info.LastWriteTimeUtc), _ =>
        {
            using var fs = File.OpenRead(path);
            return Convert.ToHexString(SHA256.HashData(fs)).ToLowerInvariant();
        });
    }

    // Nothing was shown when no version was known: the user then agreed to whichever version the release uses
    private static bool Same(string? agreed, string? actual) =>
        string.IsNullOrWhiteSpace(agreed) ||
        string.Equals(agreed.Trim().TrimStart('v', 'V'), actual?.Trim().TrimStart('v', 'V'), StringComparison.OrdinalIgnoreCase);

    private static string Describe(string name, string? version) => string.IsNullOrWhiteSpace(version) ? name : $"{name} {version}";

    [GeneratedRegex(@"\b[0-9a-fA-F]{64}\b")]
    private static partial Regex Sha256Regex();
}
