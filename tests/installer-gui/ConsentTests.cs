using System.Runtime.CompilerServices;

namespace D4RInstaller.Tests;

public sealed class ConsentTests : IDisposable
{
    private static readonly InstallChoices Nothing = new(false, false, false, false);
    private static readonly InstallChoices OnlyNvidia = Nothing with { Nvidia = true };
    private const string SkipSwitches = "[switch]$NoFsrRr, [switch]$NoOptiPatcher, [switch]$NoFrameGeneration";

    private readonly TempDir _dir = new();
    public void Dispose() => _dir.Dispose();

    /// <summary>The repository's own install.ps1.</summary>
    internal static string RepoScript([CallerFilePath] string here = "") =>
        Path.GetFullPath(Path.Combine(Path.GetDirectoryName(here)!, "..", "..", "install.ps1"));

    /// <summary>A script that pins these NVIDIA files, as install.ps1 does.</summary>
    private string Script(string name, string content, string driver = "621.47", string parameters = SkipSwitches) => _dir.Write($@"{name}\install.ps1", $"""
        param([switch]$Yes, {parameters})
        $Hashes = {string.Join(", ", InstallEnvironment.NvidiaFiles.Select(f => $"'{FakeWeb.Sha256(FakeWeb.Text(content + f))}'"))}
        $DriverUrl = 'https://us.download.nvidia.com/Windows/{driver}/{driver}-desktop-win10.exe'
        $SlUrl = 'https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip'
        $OptiPatcherVersion = '0.42'
        $OptiPatcherUrl = "https://github.com/optiscaler/OptiPatcher/releases/download/v$OptiPatcherVersion/OptiPatcher.asi"
        $FsrRrUrl = 'https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/v2.4.0/x.dll'
        """);

    private void FillCache(string content)
    {
        foreach (string file in InstallEnvironment.NvidiaFiles) _dir.Write($@"cache\nvidia\{file}", content + file);
    }

    private DependencyManifest Versions(string script) => DependencyManifest.FromScripts(InstallEnvironment.Probe(_dir.Path), [script]);

    private string[] Missing(string script, InstallChoices choices, bool universal = false, string? agreedScript = null) =>
        InstallPlan.MissingConsent(new InstallerEntrypoint(InstallerScriptKind.PowerShell, script, Path.GetDirectoryName(script)!, null),
            InstallEnvironment.ReadScriptCapabilities(script), choices, universal, _dir["cache"],
            Versions(agreedScript ?? script), Versions(script)).Select(m => m.Name).ToArray();

    [Fact]
    public void What_is_not_ticked_is_always_switched_off()
    {
        var caps = InstallEnvironment.ReadScriptCapabilities(RepoScript());
        Assert.Equal(["-NoFsrRr", "-NoOptiPatcher", "-NoFrameGeneration"], InstallPlan.SkipSwitches(caps, OnlyNvidia));
        Assert.Equal(["-NoOptiPatcher"], InstallPlan.SkipSwitches(caps, new InstallChoices(true, true, false, true)));
    }

    [Fact]
    public void The_real_script_needs_no_more_than_nvidias_files_when_nothing_else_is_ticked()
    {
        Assert.Empty(Missing(RepoScript(), OnlyNvidia));
        Assert.Equal(2, Missing(RepoScript(), Nothing).Length);
    }

    [Fact]
    public void Cached_files_need_consent_again_when_the_release_uses_others()
    {
        string old = Script("old", "a"), changed = Script("new", "b");
        FillCache("a");
        Assert.Empty(Missing(old, Nothing));
        Assert.Equal(2, Missing(changed, Nothing).Length);   // the same version numbers, but other files
        Assert.True(InstallPlan.NvidiaCacheMatches(old, _dir["cache"]));
        Assert.False(InstallPlan.NvidiaCacheMatches(changed, _dir["cache"]));
    }

    [Fact]
    public void A_tick_for_one_version_is_not_consent_for_another()
    {
        string shown = Script("shown", "a"), run = Script("run", "b", driver: "630.10");
        Assert.Empty(Missing(run, OnlyNvidia));
        Assert.Contains("NVIDIA NGX, from the driver 630.10", Missing(run, OnlyNvidia, agreedScript: shown));
    }

    [Fact]
    public void A_script_that_cannot_leave_a_download_out_needs_consent_for_it()
    {
        string script = Script("plain", "a", parameters: "[string]$Folder");
        Assert.Equal(["AMD FSR Ray Regeneration v2.4.0", "OptiPatcher 0.42", "NVIDIA Streamline (DLSS Frame Generation) 2.14.16"], Missing(script, OnlyNvidia));
        Assert.Empty(Missing(script, new InstallChoices(true, true, true, true)));
        Assert.Equal(["AMD FSR Ray Regeneration v2.4.0"], Missing(script, OnlyNvidia, universal: true));
    }

    [Fact]
    public void A_batch_file_always_asks()
    {
        string script = _dir.Write(@"bat\install.cmd", "@echo off");
        var missing = InstallPlan.MissingConsent(new InstallerEntrypoint(InstallerScriptKind.Batch, script, _dir["bat"], null),
            InstallScriptCapabilities.Empty, OnlyNvidia, false, _dir["cache"], DependencyManifest.Empty, DependencyManifest.Empty);
        Assert.Contains("install.cmd", Assert.Single(missing).Name);
    }
}
