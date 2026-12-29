using System.IO;
using System.Text;

namespace D4RInstaller;

/// <summary>
/// Dedicated persistent diagnostic log for the GUI wrapper itself (separate from install.ps1 output),
/// making it immediately clear whether any issue came from the GUI, networking, or install.ps1/cmd.
/// Writes beside D4RInstaller.exe when writable, otherwise under %LOCALAPPDATA%\d4r.
/// </summary>
internal static class InstallerLogger
{
    private static readonly object Sync = new();
    public static string LogFilePath { get; } = ResolveLogPath();

    private static string ResolveLogPath()
    {
        string besideExe = Path.Combine(AppContext.BaseDirectory, "d4r-installer-gui.log");
        if (CanWriteToDir(AppContext.BaseDirectory))
            return besideExe;

        string fallbackDir = InstallEnvironment.ResolveCacheDir();
        try { Directory.CreateDirectory(fallbackDir); } catch { /* ignore */ }
        return Path.Combine(fallbackDir, "d4r-installer-gui.log");
    }

    public static bool CanWriteToDir(string dir)
    {
        try
        {
            Directory.CreateDirectory(dir);
            string probe = Path.Combine(dir, $".d4r-write-test-{Environment.ProcessId}.tmp");
            File.WriteAllText(probe, "");
            File.Delete(probe);
            return true;
        }
        catch
        {
            return false;
        }
    }

    public static void ResetSessionHeader()
    {
        Write("GUI", $"=== D4RInstaller session start (pid={Environment.ProcessId}, baseDir={AppContext.BaseDirectory}, os={Environment.OSVersion}, dotnet={Environment.Version}) ===", truncateIfLarge: true);
    }

    public static void Write(string source, string message, bool truncateIfLarge = false)
    {
        string line = $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss.fff}] [{source}] {message}";
        lock (Sync)
        {
            try
            {
                if (truncateIfLarge && File.Exists(LogFilePath) && new FileInfo(LogFilePath).Length > 2 * 1024 * 1024)
                    File.WriteAllText(LogFilePath, string.Empty, Encoding.UTF8);
                File.AppendAllText(LogFilePath, line + Environment.NewLine, Encoding.UTF8);
            }
            catch { /* never crash UI on log I/O */ }
        }
    }
}
