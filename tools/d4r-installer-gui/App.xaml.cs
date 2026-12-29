using System.Windows;

namespace D4RInstaller;

public partial class App : Application
{
    private void Application_Startup(object sender, StartupEventArgs e)
    {
        string? demoMode = null;
        string? capturePath = null;

        for (int i = 0; i < e.Args.Length; i++)
        {
            string arg = e.Args[i];
            if (arg.Equals("--demo-running", StringComparison.OrdinalIgnoreCase))
                demoMode = "running";
            else if (arg.Equals("--demo-done", StringComparison.OrdinalIgnoreCase))
                demoMode = "done";
            else if (arg.Equals("--demo-dropdown", StringComparison.OrdinalIgnoreCase))
                demoMode = "dropdown";
            else if (arg.Equals("--demo-glitch", StringComparison.OrdinalIgnoreCase))
                demoMode = "glitch";
            else if (arg.Equals("--demo-dforr", StringComparison.OrdinalIgnoreCase))
                demoMode = "dforr";
            else if (arg.Equals("--demo-colorswap", StringComparison.OrdinalIgnoreCase))
                demoMode = "colorswap";
            else if (arg.Equals("--demo-pacradeon", StringComparison.OrdinalIgnoreCase))
                demoMode = "pacradeon";
            else if (arg.Equals("--demo-pacradeon-hold", StringComparison.OrdinalIgnoreCase))
                demoMode = "pacradeon-hold";
            else if (arg.Equals("--demo-pacradeon-eject", StringComparison.OrdinalIgnoreCase))
                demoMode = "pacradeon-eject";
            else if (arg.Equals("--demo-warn", StringComparison.OrdinalIgnoreCase))
                demoMode = "warn";
            else if (arg.Equals("--demo-update", StringComparison.OrdinalIgnoreCase))
                demoMode = "update";
            else if (arg.Equals("--demo-custom", StringComparison.OrdinalIgnoreCase))
                demoMode = "custom";
            else if (arg.Equals("--demo-firsttime", StringComparison.OrdinalIgnoreCase))
                demoMode = "firsttime";
            else if (arg.Equals("--capture", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
                capturePath = e.Args[++i];
        }

        var window = new MainWindow(demoMode, capturePath);
        window.Show();
    }
}
