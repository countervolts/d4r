using System.Diagnostics;

namespace D4RInstaller.Tests;

public sealed class InstallPlanTests : IDisposable
{
    private readonly TempDir _dir = new();
    public void Dispose() => _dir.Dispose();

    [Fact]
    public async Task A_run_ends_as_the_script_did()
    {
        (string Script, int Exit)[] cases =
        [
            ("cmd.exe /c exit 3; Write-Host 'Done.'", 0),   // fg_install.py --check, a model build that is only a warning
            ("try { cmd.exe /c exit 3 } finally { Write-Host 'Done.' }", 0),
            ("cmd.exe /c exit 3", 0),
            ("cmd.exe /c exit 3; exit 0", 0),
            ("exit 1", 1),
            ("try { exit 5 } finally { Write-Host 'cleaned up' }", 5),
            ("$ErrorActionPreference = 'Stop'; throw 'failed'", 1),
            ("$ErrorActionPreference = 'Stop'; Get-Item 'Z:\\no\\such file'; Write-Host 'Done.'", 1),
        ];
        var results = await Task.WhenAll(cases.Select(async (c, i) => (c.Script, Exit: await Run(i, c.Script))));
        Assert.Equal(cases, results);
    }

    private async Task<int> Run(int index, string script)
    {
        string path = _dir.Write($@"it's here\install{index}.ps1", "param([switch]$Yes, [string]$Folder)\nif ($Folder -ne 'a b') { exit 9 }\n" + script);
        var start = new ProcessStartInfo("powershell.exe") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (string arg in new[] { "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", InstallPlan.PowerShellCommand(path, ["-Yes", "-Folder", "a b"]) })
            start.ArgumentList.Add(arg);
        using var process = Process.Start(start)!;
        await Task.WhenAll(process.StandardOutput.ReadToEndAsync(), process.StandardError.ReadToEndAsync(), process.WaitForExitAsync());
        return process.ExitCode;
    }
}
