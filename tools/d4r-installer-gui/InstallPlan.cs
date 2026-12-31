namespace D4RInstaller;

/// <summary>How a release's install.ps1 is started: decided here, without the window, so it can be tested.</summary>
internal static class InstallPlan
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
}
