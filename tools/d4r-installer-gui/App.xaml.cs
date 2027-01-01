using System.Windows;

namespace D4RInstaller;

public partial class App : Application
{
    private void Application_Startup(object sender, StartupEventArgs e) => new MainWindow().Show();
}
