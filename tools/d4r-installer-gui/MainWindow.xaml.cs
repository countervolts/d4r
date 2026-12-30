using System.Collections.ObjectModel;
using System.Collections.Specialized;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace D4RInstaller;

public partial class MainWindow : Window
{
    private readonly string? _demoMode;
    private readonly string? _capturePath;
    private readonly ProcessJob _job = new();
    private InstallEnvironment _env;
    private readonly ObservableCollection<ModelOption> _allModels = [];
    private readonly ObservableCollection<ModelOption> _rrModels = [];
    private readonly ObservableCollection<ModelOption> _srModels = [];
    private readonly ObservableCollection<DetectedOptiGameVm> _detectedOptiGames = [];
    private readonly StringBuilder _logBuffer = new();
    private CancellationTokenSource? _optiScanCts;
    private int _optiScanGen;

    private sealed class DetectedOptiGameVm(DetectedOptiScalerGame game)
    {
        public DetectedOptiScalerGame Game { get; } = game;
        public string DisplayName => Game.DisplayName;
        public string Source => Game.Source;
        public string PluginsDir => Game.PluginsDir;
        public string DetailTooltip => Game.DetailTooltip;
        public Visibility InstalledBadgeVisibility => Game.IsD4rUpToDate ? Visibility.Visible : Visibility.Collapsed;
        public Visibility ActionButtonVisibility => Game.IsD4rUpToDate ? Visibility.Collapsed : Visibility.Visible;
        public string ActionLabel => Game.HasD4rAsi ? "Update d4r.asi" : "Copy d4r.asi + ini";
    }
    private readonly DispatcherTimer _tickTimer;
    private readonly DispatcherTimer _copyResetTimer;

    private Process? _installerProcess;
    private CancellationTokenSource? _updateCts;
    private string? _activeTempUpdateDir;
    private ReleaseInfo? _activeDownloadedRelease;
    private bool _activeRunIsUniversal;
    private DependencyManifest _deps = DependencyManifest.Empty;
    private string? _lastNvidiaGuardrailKey;
    private string? _lastFsrGuardrailKey;
    private sealed record VersionListItem(ReleaseInfo Release, bool IsLatest, string Label)
    {
        public override string ToString() => Label;
    }

    private ReleaseChannel _selectedChannel = ReleaseChannel.Stable;
    private readonly Dictionary<ReleaseChannel, IReadOnlyList<ReleaseInfo>> _releaseCache = new();
    private readonly Dictionary<ReleaseChannel, ReleaseInfo?> _selectedRelease = new();
    private readonly Dictionary<ReleaseChannel, string?> _releaseErrors = new();
    private readonly HashSet<ReleaseChannel> _fromDiskCache = [];
    private CancellationTokenSource? _releaseCheckCts;
    private int _releaseCheckGen;
    private bool _releaseCheckInProgress;
    private bool _updatingVersionCombo;
    private LocalVersionInfo _localVersion;
    private readonly GuiSettings _settings;
    private string? _customError;
    private DateTime _runStarted;
    private double _targetProgress;
    private double _displayProgress;
    private double _stepCap = 20;
    private int _completedModels;
    private int _totalSelectedModels;
    private bool _isRunning;
    private bool _isFinished;
    private bool _isCancelling;
    private bool _allowClose;
    private bool _isRdna2;
    private bool _isUnsupportedGpu;
    private GpuInfo? _detectedGpu;
    private bool _reducedMotion;
    private bool _dpiReclamping;
    private bool _lastRunUniversal;
    private PackageLayoutKind _lastRunLayout = PackageLayoutKind.Unknown;
    private string _lastRunGameDir = "";
    private string _lastRunDropDir = "";
    private string _lastStatusMessage = "";
    private readonly List<string> _defaultIds = [];

    private enum RunState { Idle, Running, Done, Warning, Error, Cancelled }
    private RunState _state = RunState.Idle;
    private string _activeTheme = "warm";
    private InstallMode _selectedInstallMode = InstallMode.Universal;
    private bool _updatingInstallMode;

    public MainWindow(string? demoMode = null, string? capturePath = null)
    {
        _demoMode = demoMode;
        _capturePath = capturePath;
        _env = InstallEnvironment.Probe(AppContext.BaseDirectory);
        _localVersion = ReleaseChecker.ReadLocalVersion(_env);
        _settings = GuiSettings.Load(_env.CacheDir);
        InstallerLogger.ResetSessionHeader();
        InstallerLogger.Write("GUI", $"Probe: root={_env.InstallerRoot} layout={_env.Layout} universal={_env.IsUniversal} cache={_env.CacheDir} hasPkg={_env.HasPackage} log={InstallerLogger.LogFilePath}");

        InitializeComponent();

        if (!string.IsNullOrWhiteSpace(_settings.CustomSource))
            CustomSourceBox.Text = _settings.CustomSource;
        _activeTheme = (_settings.Theme ?? "warm").ToLowerInvariant() switch
        {
            "pitch" => "pitch",
            "slate" => "slate",
            _ => "warm"
        };
        _selectedInstallMode = string.Equals(_settings.InstallMode, "classic", StringComparison.OrdinalIgnoreCase)
            ? InstallMode.Classic
            : InstallMode.Universal;
        ApplyTheme(_activeTheme);

        _reducedMotion = !SystemParameters.ClientAreaAnimation;
        HeroLogoControl.ReducedMotion = _reducedMotion;
        LiquidBar.ReducedMotion = _reducedMotion;

        RrModelsControl.ItemsSource = _rrModels;
        SrModelsControl.ItemsSource = _srModels;
        DetectedOptiListControl.ItemsSource = _detectedOptiGames;

        _tickTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(120) };
        _tickTimer.Tick += OnProgressTick;

        _copyResetTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(2.5) };
        _copyResetTimer.Tick += (_, _) =>
        {
            _copyResetTimer.Stop();
            CopyFolderButton.Content = "Copy OptiScaler folder";
        };

        ApplyEnvironmentState();
        SyncInstallModeRadios();
        UpdateInstallModeUi();
        _lastRunUniversal = _env.IsUniversal;
        _lastRunLayout = _env.Layout;
        _lastRunGameDir = _env.GameDir;
        _lastRunDropDir = _env.OptiScalerDropDir;
        _detectedGpu = _demoMode == null ? GpuDetector.DetectPrimaryAmd() : null;
        if (_detectedGpu != null)
        {
            InstallerLogger.Write("GPU", $"Detected: {_detectedGpu.Label} · {_detectedGpu.Name} ({_detectedGpu.PciIdText}, vram={_detectedGpu.DedicatedVramBytes / (1024 * 1024)} MiB, arch={_detectedGpu.ArchHint ?? "unknown"}, amdCount={_detectedGpu.AmdAdapterCount})");
            PopulateModels(ModelOption.FallbackIdsFor(_detectedGpu.Generation));
            ApplyDetectedGpuUi(_detectedGpu);
        }
        else
        {
            PopulateModels(ModelOption.FallbackIds);
        }
        UpdateResponsiveMetrics();
    }

    private void Window_SourceInitialized(object? sender, EventArgs e)
    {
        IntPtr hwnd = new WindowInteropHelper(this).Handle;
        int dark = 1;
        NativeMethods.DwmSetWindowAttribute(hwnd, NativeMethods.DWMWA_USE_IMMUTABLE_DARK_MODE, ref dark, sizeof(int));

        int cornerPref = NativeMethods.DWMWCP_ROUND;
        NativeMethods.DwmSetWindowAttribute(hwnd, NativeMethods.DWMWA_WINDOW_CORNER_PREFERENCE, ref cornerPref, sizeof(int));

        // Subtle warm gray-red border tint (#382C2C in COLORREF 0x00BBGGRR)
        int borderColor = 0x002C2C38;
        NativeMethods.DwmSetWindowAttribute(hwnd, NativeMethods.DWMWA_BORDER_COLOR, ref borderColor, sizeof(int));

        // Subclass outermost WndProc so WM_NCHITTEST -> HTMAXBUTTON and WM_GETMINMAXINFO
        // run BEFORE WindowChromeWorker (enables Windows 11 Snap Layouts flyout reliably).
        _wndProcDelegate = SubclassWndProc;
        IntPtr newProc = System.Runtime.InteropServices.Marshal.GetFunctionPointerForDelegate(_wndProcDelegate);
        _prevWndProc = NativeMethods.SetWindowLongPtr(hwnd, NativeMethods.GWLP_WNDPROC, newProc);

        SizeAndCenterOnActiveMonitor();
        UpdateWindowStateChrome();
    }

    private NativeMethods.WndProcDelegate? _wndProcDelegate;
    private IntPtr _prevWndProc;
    private bool _maxButtonDown;
    private bool _maxButtonHover;

    private IntPtr SubclassWndProc(IntPtr hwnd, uint msg, IntPtr wParam, IntPtr lParam)
    {
        switch ((int)msg)
        {
            case NativeMethods.WM_GETMINMAXINFO:
                WmGetMinMaxInfo(hwnd, lParam);
                return IntPtr.Zero;

            case NativeMethods.WM_NCHITTEST:
                if (IsOverMaximizeButton(lParam))
                    return new IntPtr(NativeMethods.HTMAXBUTTON);
                break;

            case NativeMethods.WM_NCMOUSEMOVE:
                if (wParam.ToInt32() == NativeMethods.HTMAXBUTTON)
                {
                    SetMaximizeHover(true);
                    return IntPtr.Zero;
                }
                SetMaximizeHover(false);
                break;

            case NativeMethods.WM_MOUSEMOVE:
            case NativeMethods.WM_NCMOUSELEAVE:
                _maxButtonDown = false;
                SetMaximizeHover(false);
                break;

            case NativeMethods.WM_NCLBUTTONDOWN:
                if (wParam.ToInt32() == NativeMethods.HTMAXBUTTON)
                {
                    _maxButtonDown = true;
                    if (MaximizeButton != null)
                        MaximizeButton.Background = (Brush)Application.Current.Resources["BorderControl"];
                    return IntPtr.Zero;
                }
                break;

            case NativeMethods.WM_NCLBUTTONUP:
                if (wParam.ToInt32() == NativeMethods.HTMAXBUTTON)
                {
                    bool wasDown = _maxButtonDown;
                    _maxButtonDown = false;
                    SetMaximizeHover(false);
                    if (wasDown)
                        Dispatcher.BeginInvoke(ToggleMaximize);
                    return IntPtr.Zero;
                }
                break;
        }

        return NativeMethods.CallWindowProc(_prevWndProc, hwnd, msg, wParam, lParam);
    }

    private bool IsOverMaximizeButton(IntPtr lParam)
    {
        if (MaximizeButton == null || !MaximizeButton.IsVisible)
            return false;
        try
        {
            int x = unchecked((short)(lParam.ToInt64() & 0xFFFF));
            int y = unchecked((short)((lParam.ToInt64() >> 16) & 0xFFFF));
            var clientPt = MaximizeButton.PointFromScreen(new Point(x, y));
            return clientPt.X >= 0 && clientPt.Y >= 0 &&
                   clientPt.X <= MaximizeButton.ActualWidth &&
                   clientPt.Y <= MaximizeButton.ActualHeight;
        }
        catch
        {
            return false;
        }
    }

    private void SetMaximizeHover(bool hover)
    {
        if (_maxButtonHover == hover || MaximizeButton == null) return;
        _maxButtonHover = hover;
        if (hover)
        {
            MaximizeButton.Background = (Brush)Application.Current.Resources["BgControlHover"];
            MaximizeButton.Foreground = (Brush)Application.Current.Resources["TextPrimary"];
        }
        else
        {
            MaximizeButton.ClearValue(BackgroundProperty);
            MaximizeButton.ClearValue(ForegroundProperty);
        }
    }

    private static void WmGetMinMaxInfo(IntPtr hwnd, IntPtr lParam)
    {
        var mmi = System.Runtime.InteropServices.Marshal.PtrToStructure<NativeMethods.MINMAXINFO>(lParam);
        IntPtr monitor = NativeMethods.MonitorFromWindow(hwnd, NativeMethods.MONITOR_DEFAULTTONEAREST);
        if (monitor != IntPtr.Zero)
        {
            var mi = new NativeMethods.MONITORINFO { cbSize = (uint)System.Runtime.InteropServices.Marshal.SizeOf<NativeMethods.MONITORINFO>() };
            if (NativeMethods.GetMonitorInfo(monitor, ref mi))
            {
                mmi.ptMaxPosition.X = mi.rcWork.Left - mi.rcMonitor.Left;
                mmi.ptMaxPosition.Y = mi.rcWork.Top - mi.rcMonitor.Top;
                mmi.ptMaxSize.X = mi.rcWork.Right - mi.rcWork.Left;
                mmi.ptMaxSize.Y = mi.rcWork.Bottom - mi.rcWork.Top;
            }
        }
        System.Runtime.InteropServices.Marshal.StructureToPtr(mmi, lParam, true);
    }

    private void Window_StateChanged(object? sender, EventArgs e) => UpdateWindowStateChrome();

    private void UpdateWindowStateChrome()
    {
        bool maximized = WindowState == WindowState.Maximized;
        if (RootBorder != null)
        {
            RootBorder.BorderThickness = new Thickness(maximized ? 0 : 1);
            RootBorder.Margin = maximized ? ComputeMaximizedInset() : new Thickness(0);
        }
        if (MaximizeIcon != null && RestoreIcon != null && MaximizeButton != null)
        {
            MaximizeIcon.Visibility = maximized ? Visibility.Collapsed : Visibility.Visible;
            RestoreIcon.Visibility = maximized ? Visibility.Visible : Visibility.Collapsed;
            MaximizeButton.ToolTip = maximized ? "Restore Down" : "Maximize";
        }
        IntPtr hwnd = new WindowInteropHelper(this).Handle;
        if (hwnd != IntPtr.Zero)
        {
            int cornerPref = maximized ? NativeMethods.DWMWCP_DONOTROUND : NativeMethods.DWMWCP_ROUND;
            NativeMethods.DwmSetWindowAttribute(hwnd, NativeMethods.DWMWA_WINDOW_CORNER_PREFERENCE, ref cornerPref, sizeof(int));
        }
        UpdateResponsiveMetrics();
    }

    private Thickness ComputeMaximizedInset()
    {
        IntPtr hwnd = new WindowInteropHelper(this).Handle;
        if (hwnd == IntPtr.Zero)
            return new Thickness(0);

        IntPtr monitor = NativeMethods.MonitorFromWindow(hwnd, NativeMethods.MONITOR_DEFAULTTONEAREST);
        uint dpiX = 96, dpiY = 96;
        try
        {
            if (monitor != IntPtr.Zero)
                NativeMethods.GetDpiForMonitor(monitor, NativeMethods.MDT_EFFECTIVE_DPI, out dpiX, out dpiY);
        }
        catch { /* fallback 96 dpi */ }

        double scaleX = Math.Max(1.0, dpiX / 96.0);
        double scaleY = Math.Max(1.0, dpiY / 96.0);

        // Prefer exact overhang between GetWindowRect and the monitor's rcWork.
        if (monitor != IntPtr.Zero)
        {
            var mi = new NativeMethods.MONITORINFO { cbSize = (uint)System.Runtime.InteropServices.Marshal.SizeOf<NativeMethods.MONITORINFO>() };
            if (NativeMethods.GetMonitorInfo(monitor, ref mi) &&
                NativeMethods.GetWindowRect(hwnd, out var wr))
            {
                int l = Math.Max(0, mi.rcWork.Left - wr.Left);
                int t = Math.Max(0, mi.rcWork.Top - wr.Top);
                int r = Math.Max(0, wr.Right - mi.rcWork.Right);
                int b = Math.Max(0, wr.Bottom - mi.rcWork.Bottom);
                if (l > 0 || t > 0 || r > 0 || b > 0)
                    return new Thickness(l / scaleX, t / scaleY, r / scaleX, b / scaleY);
            }
        }

        // Fallback: system resize frame + padded border for this monitor's DPI.
        try
        {
            int pad = NativeMethods.GetSystemMetricsForDpi(NativeMethods.SM_CXPADDEDBORDER, dpiX);
            int fx = NativeMethods.GetSystemMetricsForDpi(NativeMethods.SM_CXSIZEFRAME, dpiX) + pad;
            int fy = NativeMethods.GetSystemMetricsForDpi(NativeMethods.SM_CYSIZEFRAME, dpiY) + pad;
            return new Thickness(fx / scaleX, fy / scaleY, fx / scaleX, fy / scaleY);
        }
        catch
        {
            int pad = NativeMethods.GetSystemMetrics(NativeMethods.SM_CXPADDEDBORDER);
            int fx = NativeMethods.GetSystemMetrics(NativeMethods.SM_CXSIZEFRAME) + pad;
            int fy = NativeMethods.GetSystemMetrics(NativeMethods.SM_CYSIZEFRAME) + pad;
            return new Thickness(fx / scaleX, fy / scaleY, fx / scaleX, fy / scaleY);
        }
    }

    private void ToggleMaximize() =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;

    private void SizeAndCenterOnActiveMonitor()
    {
        var hwnd = new WindowInteropHelper(this).Handle;
        NativeMethods.GetCursorPos(out var pt);
        IntPtr monitor = NativeMethods.MonitorFromPoint(pt, NativeMethods.MONITOR_DEFAULTTONEAREST);
        if (monitor == IntPtr.Zero)
            monitor = NativeMethods.MonitorFromWindow(hwnd, NativeMethods.MONITOR_DEFAULTTONEAREST);

        var mi = new NativeMethods.MONITORINFO { cbSize = (uint)System.Runtime.InteropServices.Marshal.SizeOf<NativeMethods.MONITORINFO>() };
        if (!NativeMethods.GetMonitorInfo(monitor, ref mi))
            return;

        uint dpiX = 96, dpiY = 96;
        try { NativeMethods.GetDpiForMonitor(monitor, NativeMethods.MDT_EFFECTIVE_DPI, out dpiX, out dpiY); }
        catch { /* fallback 96 dpi */ }

        double scaleX = dpiX / 96.0;
        double scaleY = dpiY / 96.0;

        double workW = mi.rcWork.Width / scaleX;
        double workH = mi.rcWork.Height / scaleY;

        double targetH = Math.Clamp(workH * 0.75, 680, 1020);
        double targetW = Math.Clamp(Math.Min(workW * 0.60, targetH * 1.44), 940, 1480);

        Width = targetW;
        Height = targetH;

        int physW = (int)Math.Round(targetW * scaleX);
        int physH = (int)Math.Round(targetH * scaleY);
        int physX = mi.rcWork.Left + (mi.rcWork.Width - physW) / 2;
        int physY = mi.rcWork.Top + (mi.rcWork.Height - physH) / 2;

        NativeMethods.SetWindowPos(hwnd, IntPtr.Zero, physX, physY, physW, physH, NativeMethods.SWP_NOZORDER);
        UpdateResponsiveMetrics();
    }

    private void Window_DpiChanged(object sender, DpiChangedEventArgs e)
    {
        if (_dpiReclamping) return;
        _dpiReclamping = true;
        try
        {
            var hwnd = new WindowInteropHelper(this).Handle;
            IntPtr monitor = NativeMethods.MonitorFromWindow(hwnd, NativeMethods.MONITOR_DEFAULTTONEAREST);
            var mi = new NativeMethods.MONITORINFO { cbSize = (uint)System.Runtime.InteropServices.Marshal.SizeOf<NativeMethods.MONITORINFO>() };
            if (NativeMethods.GetMonitorInfo(monitor, ref mi))
            {
                double maxW = mi.rcWork.Width / e.NewDpi.DpiScaleX - 16;
                double maxH = mi.rcWork.Height / e.NewDpi.DpiScaleY - 16;
                if (Width > maxW) Width = Math.Max(MinWidth, maxW);
                if (Height > maxH) Height = Math.Max(MinHeight, maxH);
            }
            UpdateResponsiveMetrics();
        }
        finally
        {
            _dpiReclamping = false;
        }
    }

    private void Window_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (WindowState == WindowState.Maximized && RootBorder != null)
            RootBorder.Margin = ComputeMaximizedInset();
        UpdateResponsiveMetrics();
    }

    private void UpdateResponsiveMetrics()
    {
        double w = ActualWidth > 0 ? ActualWidth : Width;
        if (w <= 0) return;

        // Account for the root 1.10x proportional LayoutTransform so column margins stay exact
        double logicalW = w / 1.10;
        double colW = Math.Clamp(logicalW * 0.84, 620, 1080);
        ContentHost.Width = colW;
        HeroLogoControl.SetWindowWidth(logicalW);
    }

    private async void Window_Loaded(object sender, RoutedEventArgs e)
    {
        UpdateResponsiveMetrics();

        if (!string.IsNullOrEmpty(_demoMode))
        {
            ApplyDemoMode(_demoMode);
            if (!string.IsNullOrEmpty(_capturePath))
                await CaptureAfterDelayAsync(_capturePath);
            return;
        }

        // Probe real GPU-supported models & check GitHub for D4R updates on launch
        InstallerLogger.Write("NET", "Checking D4R updates on launch...");
        var modelTask = ProbeGpuModelsAsync();
        var releaseTask = RefreshReleasesAsync(force: true);
        await Task.WhenAll(modelTask, releaseTask);

        if (!string.IsNullOrEmpty(_capturePath))
            await CaptureAfterDelayAsync(_capturePath);
    }

    private void ApplyEnvironmentState()
    {
        if (!_env.HasPackage && string.IsNullOrEmpty(_demoMode))
        {
            ErrorBanner.Visibility = Visibility.Visible;
            ErrorBannerText.Text = _env.MissingReason ?? "Installer files are missing.";
            HeroLogoControl.SuppressGlitch = true;
            PrimaryActionButton.IsEnabled = false;
        }

        RefreshCacheVisuals();

        if (!_env.NvidiaCached && _env.FreeDiskGb < 3.0)
        {
            DiskBanner.Visibility = Visibility.Visible;
            DiskBannerText.Text = $"Low disk space on cache drive ({_env.FreeDiskGb:F1} GB free). About 2–3 GB is recommended for downloading and compiling models.";
        }

        UpdateConsentGate();
    }

    private void RefreshDependencyManifest()
    {
        string? selectedDir = null;
        var sel = GetSelectedRelease();
        if (sel != null)
        {
            if (sel.Kind == ReleaseKind.LocalFolder && Directory.Exists(sel.DownloadUrl))
            {
                selectedDir = sel.DownloadUrl;
            }
            else if (sel.Kind != ReleaseKind.LocalZip)
            {
                string workDir = GetReleaseWorkDir(sel);
                string pkgDir = Path.Combine(workDir, "pkg");
                if (Directory.Exists(pkgDir)) selectedDir = pkgDir;
                else if (Directory.Exists(workDir)) selectedDir = workDir;
            }
        }

        _deps = DependencyManifest.Resolve(_env, selectedDir);

        // Update-proof consent guardrail: if a different release changes driver/DLSS/AMD versions,
        // reset any previously ticked acceptance so the user explicitly confirms the updated files.
        if (_lastNvidiaGuardrailKey != null &&
            !string.Equals(_lastNvidiaGuardrailKey, _deps.NvidiaGuardrailKey, StringComparison.OrdinalIgnoreCase) &&
            NvidiaCheck.IsChecked == true)
        {
            NvidiaCheck.IsChecked = false;
            InstallerLogger.Write("GUI", $"NVIDIA dependency version changed ({_lastNvidiaGuardrailKey} -> {_deps.NvidiaGuardrailKey}); reset consent.");
        }
        if (_lastFsrGuardrailKey != null &&
            !string.Equals(_lastFsrGuardrailKey, _deps.FsrRrGuardrailKey, StringComparison.OrdinalIgnoreCase) &&
            FsrRrCheck.IsChecked == true)
        {
            FsrRrCheck.IsChecked = false;
            InstallerLogger.Write("GUI", $"AMD FSR RR dependency version changed ({_lastFsrGuardrailKey} -> {_deps.FsrRrGuardrailKey}); reset consent.");
        }

        _lastNvidiaGuardrailKey = _deps.NvidiaGuardrailKey;
        _lastFsrGuardrailKey = _deps.FsrRrGuardrailKey;

        DlssLicenseLink.Tag = _deps.DlssLicenseUrl;
        DriverLicenseLink.Tag = _deps.DriverLicenseUrl;
        FsrRrLicenseLink.Tag = _deps.FsrRrLicenseUrl;
        StreamlineLicenseLink.Tag = _deps.StreamlineLicenseUrl;
    }

    private void RefreshCacheVisuals()
    {
        RefreshDependencyManifest();
        string nvDetails = _deps.FormatNvidiaDetails();
        string fsrDetails = _deps.FormatFsrRrDetails();
        bool needNvidiaConsent = !_env.NvidiaCached || _deps.HasUpdatedDlssVersion;

        if (!needNvidiaConsent)
        {
            long nvBytes = GetNvidiaCachedBytes();
            NvidiaLabel.Text = $"NVIDIA licensed files{nvDetails}";
            NvidiaSizeText.Text = nvBytes > 0 ? $" ({FormatBytes(nvBytes)} on disk)" : " (on disk)";
            NvidiaSubText.Text = "Already downloaded & verified — no re-acceptance needed.  ";
            NvidiaCachedBadge.Visibility = Visibility.Visible;
            OpenNvidiaFolderButton.Visibility = Visibility.Visible;
            DeleteNvidiaCacheButton.Visibility = Visibility.Visible;
        }
        else if (_deps.HasUpdatedDlssVersion)
        {
            NvidiaLabel.Text = $"I agree to download updated licensed NVIDIA files{nvDetails}";
            NvidiaSizeText.Text = " (update)";
            NvidiaSubText.Text = $"Cached DLSS {_deps.CachedDlssVersion} differs from selected release ({_deps.DlssVersion}) — confirm to update.  ";
            NvidiaCachedBadge.Visibility = Visibility.Collapsed;
            OpenNvidiaFolderButton.Visibility = Visibility.Collapsed;
            DeleteNvidiaCacheButton.Visibility = Visibility.Collapsed;
        }
        else
        {
            NvidiaLabel.Text = $"I agree to download licensed NVIDIA files{nvDetails}";
            NvidiaSizeText.Text = " (~1.1 GB)";
            NvidiaSubText.Text = "Required on first download — driver archive is extracted only, never installed.  ";
            NvidiaCachedBadge.Visibility = Visibility.Collapsed;
            OpenNvidiaFolderButton.Visibility = Visibility.Collapsed;
            DeleteNvidiaCacheButton.Visibility = Visibility.Collapsed;
        }

        string? fsrCachedFile = InstallEnvironment.FindFsrRrCachedFile(_env.CacheDir);
        if (_env.FsrRrCached && fsrCachedFile != null)
        {
            long fsrBytes = GetPathSizeBytes(fsrCachedFile);
            FsrRrLabel.Text = $"AMD FSR Ray Regeneration denoiser{fsrDetails}";
            FsrRrSizeText.Text = fsrBytes > 0 ? $" ({FormatBytes(fsrBytes)} on disk)  " : " (on disk)  ";
            FsrRrCachedBadge.Visibility = Visibility.Visible;
            OpenFsrRrFolderButton.Visibility = Visibility.Visible;
            DeleteFsrRrCacheButton.Visibility = Visibility.Visible;
            FsrRrOptionalBadge.Visibility = Visibility.Collapsed;
        }
        else
        {
            FsrRrLabel.Text = $"I agree to download licensed AMD files — FSR Ray Regeneration{fsrDetails}";
            FsrRrSizeText.Text = " (~9 MB)  ";
            FsrRrCachedBadge.Visibility = Visibility.Collapsed;
            OpenFsrRrFolderButton.Visibility = Visibility.Collapsed;
            DeleteFsrRrCacheButton.Visibility = Visibility.Collapsed;
            FsrRrOptionalBadge.Visibility = Visibility.Visible;
        }

        OptiPatcherLabel.Text = !string.IsNullOrWhiteSpace(_deps.OptiPatcherVersion)
            ? $"OptiPatcher v{_deps.OptiPatcherVersion}"
            : "OptiPatcher";
        if (_env.HasOptiScalerIni)
        {
            OptiPatcherRow.Visibility = Visibility.Visible;
            OptiPatcherCachedBadge.Visibility = _env.OptiPatcherCached ? Visibility.Visible : Visibility.Collapsed;
            OpenOptiPatcherFolderButton.Visibility = _env.OptiPatcherCached ? Visibility.Visible : Visibility.Collapsed;
            DeleteOptiPatcherCacheButton.Visibility = _env.OptiPatcherCached ? Visibility.Visible : Visibility.Collapsed;
            long opBytes = _env.OptiPatcherCached ? GetPathSizeBytes(InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "optipatcher")) : 0;
            OptiPatcherSizeText.Text = _env.OptiPatcherCached ? (opBytes > 0 ? $" ({FormatBytes(opBytes)} on disk)  " : " (on disk)  ") : " (~105 KB)  ";
        }

        StreamlineLabel.Text = !string.IsNullOrWhiteSpace(_deps.StreamlineVersion)
            ? $"DLSS Frame Generation / Streamline {_deps.StreamlineVersion}"
            : "DLSS Frame Generation / Streamline";
        if (_env.HasFrameGenSupport)
        {
            FrameGenRow.Visibility = Visibility.Visible;
            FrameGenCachedBadge.Visibility = _env.StreamlineCached ? Visibility.Visible : Visibility.Collapsed;
            OpenFrameGenFolderButton.Visibility = _env.StreamlineCached ? Visibility.Visible : Visibility.Collapsed;
            DeleteFrameGenCacheButton.Visibility = _env.StreamlineCached ? Visibility.Visible : Visibility.Collapsed;
            long fgBytes = _env.StreamlineCached ? GetPathSizeBytes(InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "nvidia", "dlssg")) : 0;
            FrameGenSizeText.Text = _env.StreamlineCached ? (fgBytes > 0 ? $" ({FormatBytes(fgBytes)} on disk)  " : " (on disk)  ") : " (~263 MB)  ";
        }
    }

    private long GetNvidiaCachedBytes()
    {
        string nvidiaDir = InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "nvidia");
        try
        {
            if (!Directory.Exists(nvidiaDir)) return 0;
            // Count top-level NVIDIA DLLs (excluding dlssg/ Streamline subfolder so sizes stay separate).
            return Directory.GetFiles(nvidiaDir, "*.dll", SearchOption.TopDirectoryOnly)
                .Sum(f => { try { return new FileInfo(f).Length; } catch { return 0L; } });
        }
        catch { return 0; }
    }

    private void ReloadEnvironmentAndRefresh()
    {
        _env = InstallEnvironment.Probe(AppContext.BaseDirectory);
        _localVersion = ReleaseChecker.ReadLocalVersion(_env);
        RefreshCacheVisuals();
        ApplyReleaseChannelUi();
    }

    private static long GetPathSizeBytes(string path)
    {
        try
        {
            if (File.Exists(path)) return new FileInfo(path).Length;
            if (!Directory.Exists(path)) return 0;
            return Directory.GetFiles(path, "*", SearchOption.AllDirectories)
                .Sum(f => { try { return new FileInfo(f).Length; } catch { return 0L; } });
        }
        catch { return 0; }
    }

    private static string FormatBytes(long bytes)
    {
        if (bytes >= 1024L * 1024 * 1024) return $"{bytes / (1024.0 * 1024 * 1024):F2} GB";
        if (bytes >= 1024L * 1024) return $"{bytes / (1024.0 * 1024):F1} MB";
        if (bytes >= 1024) return $"{bytes / 1024.0:F0} KB";
        return $"{bytes} B";
    }

    private void OpenDirectoryInExplorer(string dir)
    {
        try
        {
            if (Directory.Exists(dir))
                Process.Start(new ProcessStartInfo("explorer.exe", $"\"{dir}\"") { UseShellExecute = true });
            else
                MessageBox.Show(this, $"Folder not found:\n{dir}", "Open folder", MessageBoxButton.OK, MessageBoxImage.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"Could not open folder:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void OpenReleaseFolder_Click(object sender, RoutedEventArgs e)
    {
        var info = GetSelectedRelease();
        if (info == null) return;
        string dir = info.Kind == ReleaseKind.LocalFolder
            ? info.DownloadUrl
            : info.Kind == ReleaseKind.LocalZip
                ? (Path.GetDirectoryName(info.DownloadUrl) ?? info.DownloadUrl)
                : GetReleaseWorkDir(info);
        OpenDirectoryInExplorer(dir);
    }

    private void OpenNvidiaFolder_Click(object sender, RoutedEventArgs e) =>
        OpenDirectoryInExplorer(InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "nvidia"));

    private void OpenFsrRrFolder_Click(object sender, RoutedEventArgs e) =>
        OpenDirectoryInExplorer(InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "amd"));

    private void OpenOptiPatcherFolder_Click(object sender, RoutedEventArgs e) =>
        OpenDirectoryInExplorer(InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "optipatcher"));

    private void OpenFrameGenFolder_Click(object sender, RoutedEventArgs e) =>
        OpenDirectoryInExplorer(InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "nvidia", "dlssg"));

    private void DeleteReleaseCache_Click(object sender, RoutedEventArgs e)
    {
        if (_isRunning) return;
        var info = GetSelectedRelease();
        if (info == null || info.Kind is ReleaseKind.LocalFolder or ReleaseKind.LocalZip) return;

        string workDir = GetReleaseWorkDir(info);
        if (!Directory.Exists(workDir)) return;
        long size = GetPathSizeBytes(workDir);
        var confirm = MessageBox.Show(
            this,
            $"Delete cached files for {info.ShortLabel} ({FormatBytes(size)})?\n\n{workDir}\n\nYou can re-download it anytime.",
            "Delete cached release",
            MessageBoxButton.YesNo,
            MessageBoxImage.Question,
            MessageBoxResult.No);
        if (confirm != MessageBoxResult.Yes) return;

        try
        {
            DeletePathReadOnlySafe(workDir);
            InstallerLogger.Write("CACHE", $"Deleted release cache: {workDir} ({FormatBytes(size)})");
            ApplyReleaseChannelUi();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"Could not delete cached files:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void DeleteNvidiaCache_Click(object sender, RoutedEventArgs e)
    {
        if (_isRunning) return;
        string nvidiaDir = InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "nvidia");
        string[] files = Directory.Exists(nvidiaDir)
            ? Directory.GetFiles(nvidiaDir, "*.dll", SearchOption.TopDirectoryOnly)
            : [];
        if (files.Length == 0) return;
        long size = files.Sum(GetPathSizeBytes);
        var confirm = MessageBox.Show(
            this,
            $"Delete cached NVIDIA licensed files ({FormatBytes(size)})?\n\nNext install will ask you to agree to download licensed NVIDIA files again (~1.1 GB).",
            "Delete NVIDIA cache",
            MessageBoxButton.YesNo,
            MessageBoxImage.Question,
            MessageBoxResult.No);
        if (confirm != MessageBoxResult.Yes) return;

        try
        {
            foreach (var f in files)
                if (File.Exists(f)) DeletePathReadOnlySafe(f);
            NvidiaCheck.IsChecked = false;
            InstallerLogger.Write("CACHE", $"Deleted NVIDIA DLL cache ({FormatBytes(size)})");
            ReloadEnvironmentAndRefresh();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"Could not delete NVIDIA cache:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void DeleteFsrRrCache_Click(object sender, RoutedEventArgs e)
    {
        if (_isRunning) return;
        string? path = InstallEnvironment.FindFsrRrCachedFile(_env.CacheDir);
        if (string.IsNullOrEmpty(path) || !File.Exists(path)) return;
        long size = GetPathSizeBytes(path);
        var confirm = MessageBox.Show(
            this,
            $"Delete cached AMD FSR Ray Regeneration denoiser ({FormatBytes(size)})?",
            "Delete AMD FSR RR cache",
            MessageBoxButton.YesNo,
            MessageBoxImage.Question,
            MessageBoxResult.No);
        if (confirm != MessageBoxResult.Yes) return;

        try
        {
            DeletePathReadOnlySafe(path);
            FsrRrCheck.IsChecked = false;
            InstallerLogger.Write("CACHE", $"Deleted AMD FSR RR cache ({FormatBytes(size)})");
            ReloadEnvironmentAndRefresh();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"Could not delete AMD FSR RR cache:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void DeleteOptiPatcherCache_Click(object sender, RoutedEventArgs e)
    {
        if (_isRunning) return;
        string dir = InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "optipatcher");
        if (!Directory.Exists(dir)) return;
        long size = GetPathSizeBytes(dir);
        if (MessageBox.Show(this, $"Delete cached OptiPatcher ({FormatBytes(size)})?", "Delete OptiPatcher cache",
                MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes)
            return;
        try
        {
            DeletePathReadOnlySafe(dir);
            OptiPatcherCheck.IsChecked = false;
            InstallerLogger.Write("CACHE", $"Deleted OptiPatcher cache ({FormatBytes(size)})");
            ReloadEnvironmentAndRefresh();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"Could not delete OptiPatcher cache:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void DeleteFrameGenCache_Click(object sender, RoutedEventArgs e)
    {
        if (_isRunning) return;
        string dir = InstallEnvironment.ResolveSubCacheDir(_env.CacheDir, "nvidia", "dlssg");
        if (!Directory.Exists(dir)) return;
        long size = GetPathSizeBytes(dir);
        if (MessageBox.Show(this, $"Delete cached Streamline / Frame Generation files ({FormatBytes(size)})?", "Delete Streamline cache",
                MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes)
            return;
        try
        {
            DeletePathReadOnlySafe(dir);
            FrameGenCheck.IsChecked = false;
            InstallerLogger.Write("CACHE", $"Deleted Streamline cache ({FormatBytes(size)})");
            ReloadEnvironmentAndRefresh();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"Could not delete Streamline cache:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private static void DeletePathReadOnlySafe(string path)
    {
        if (File.Exists(path))
        {
            var attrs = File.GetAttributes(path);
            if ((attrs & FileAttributes.ReadOnly) != 0) File.SetAttributes(path, attrs & ~FileAttributes.ReadOnly);
            File.Delete(path);
            return;
        }
        if (Directory.Exists(path))
        {
            foreach (var f in Directory.GetFiles(path, "*", SearchOption.AllDirectories))
            {
                try
                {
                    var attrs = File.GetAttributes(f);
                    if ((attrs & FileAttributes.ReadOnly) != 0) File.SetAttributes(f, attrs & ~FileAttributes.ReadOnly);
                }
                catch { /* ignore */ }
            }
            Directory.Delete(path, true);
        }
    }

    private void SetGpuBadge(string arch, string? modelName = null, string? tooltip = null)
    {
        GpuPill.Visibility = Visibility.Visible;
        GpuArchText.Text = arch;
        bool hasModel = !string.IsNullOrWhiteSpace(modelName);
        GpuModelText.Visibility = hasModel ? Visibility.Visible : Visibility.Collapsed;
        GpuArchText.Margin = hasModel ? new Thickness(0, 0.5, 8, 0) : new Thickness(0);
        if (hasModel)
        {
            string trimmed = modelName!.Trim();
            int sp = trimmed.IndexOf(' ');
            if (sp > 0)
            {
                GpuModelPrefixRun.Text = trimmed[..sp] + " ";
                GpuModelMainRun.Text = trimmed[(sp + 1)..];
            }
            else
            {
                GpuModelPrefixRun.Text = "";
                GpuModelMainRun.Text = trimmed;
            }
        }
        else
        {
            GpuModelPrefixRun.Text = "";
            GpuModelMainRun.Text = "";
        }
        if (tooltip != null)
            GpuPill.ToolTip = tooltip;
    }

    private void SyncInstallModeRadios()
    {
        if (ModeUniversalRadio == null || ModeClassicRadio == null) return;
        _updatingInstallMode = true;
        try
        {
            ModeUniversalRadio.IsChecked = _selectedInstallMode == InstallMode.Universal;
            ModeClassicRadio.IsChecked = _selectedInstallMode == InstallMode.Classic;
        }
        finally
        {
            _updatingInstallMode = false;
        }
    }

    private void InstallMode_Changed(object sender, RoutedEventArgs e)
    {
        if (_updatingInstallMode || ModeUniversalRadio == null || ModeClassicRadio == null) return;
        _selectedInstallMode = ModeClassicRadio.IsChecked == true ? InstallMode.Classic : InstallMode.Universal;
        if (string.IsNullOrEmpty(_demoMode))
        {
            _settings.InstallMode = _selectedInstallMode == InstallMode.Classic ? "classic" : "universal";
            _settings.Save(_env.CacheDir);
        }
        UpdateInstallModeUi();
    }

    private (bool UniversalAllowed, bool ClassicAllowed, string? LockReason) EvaluateModeSupport()
    {
        if (!string.IsNullOrEmpty(_demoMode))
            return (true, true, null);

        var sel = GetSelectedRelease();
        string? scriptPath = null;
        string? rootDir = null;

        if (sel != null)
        {
            if (sel.Kind == ReleaseKind.LocalFolder && Directory.Exists(sel.DownloadUrl))
            {
                rootDir = sel.DownloadUrl;
            }
            else if (sel.Kind != ReleaseKind.LocalZip)
            {
                string workDir = GetReleaseWorkDir(sel);
                string pkgDir = Path.Combine(workDir, "pkg");
                if (Directory.Exists(pkgDir)) rootDir = pkgDir;
                else if (Directory.Exists(workDir)) rootDir = workDir;
            }
            if (rootDir != null)
            {
                var ep = InstallerEntrypoint.Discover(rootDir, _env.CacheDir);
                scriptPath = ep?.ScriptPath;
                rootDir = ep?.RootDir ?? rootDir;
            }
        }
        else if (_env.HasPackage)
        {
            scriptPath = _env.InstallScriptPath;
            rootDir = _env.InstallerRoot;
        }

        // Release not downloaded yet: keep both choices enabled until extracted.
        if (scriptPath == null || rootDir == null)
            return (true, true, null);

        var layout = InstallEnvironment.DetectPackageLayout(rootDir);
        if (layout == PackageLayoutKind.Proxy)
            return (false, true, "Proxy release — installs directly into the game folder.");

        var caps = InstallEnvironment.ReadScriptCapabilities(scriptPath);
        if (!caps.SupportsUniversal)
            return (false, true, "This version's install.ps1 supports Classic mode only.");

        if (layout == PackageLayoutKind.Universal)
            return (true, false, "This package uses the Universal 2-file layout.");

        return (true, true, null);
    }

    private void UpdateInstallModeUi()
    {
        if (InstallModeRow == null || ModeUniversalRadio == null || ModeClassicRadio == null || InstallModeHintText == null)
            return;

        var (univOk, classicOk, lockReason) = EvaluateModeSupport();
        ModeUniversalRadio.IsEnabled = univOk && !_isRunning;
        ModeClassicRadio.IsEnabled = classicOk && !_isRunning;

        if (!string.IsNullOrEmpty(lockReason))
        {
            InstallModeHintText.Text = lockReason;
            return;
        }

        InstallModeHintText.Text = _selectedInstallMode == InstallMode.Universal
            ? "Universal: 2 files (d4r.asi + d4r.ini) with shared cache in %LOCALAPPDATA%\\d4r."
            : "Classic: installs per game folder (OptiScaler.ini) — supports OptiPatcher & Frame Gen.";
    }

    private void ApplyDetectedGpuUi(GpuInfo gpu)
    {
        SetGpuBadge(gpu.Label, gpu.ShortModelName, gpu.TooltipText);

        if (gpu.IsZLUDAOnly)
        {
            _isRdna2 = true;
            _isUnsupportedGpu = false;
            ModelsDropdownToggle.IsEnabled = false;
            ModelsDropdownToggle.Content = "ZLUDA mode (no D3D12 engine models needed)";
            Rdna2Hint.Foreground = (Brush)FindResource("TextMuted");
            Rdna2Hint.Text = "Your RDNA2 GPU uses the ZLUDA path, so no native D3D12 engine models need to be compiled.";
            Rdna2Hint.Visibility = Visibility.Visible;
            FsrRrRow.Visibility = Visibility.Collapsed;
        }
        else if (gpu.IsUnsupported)
        {
            _isRdna2 = true;
            _isUnsupportedGpu = true;
            ModelsDropdownToggle.IsEnabled = false;
            ModelsDropdownToggle.Content = $"{gpu.Label} (unsupported — no WMMA)";
            Rdna2Hint.Foreground = new SolidColorBrush(Color.FromRgb(0xF5, 0xD3, 0x94));
            Rdna2Hint.Text = $"{gpu.Label} and older GPUs are not officially supported by D4R (no WMMA). Install may fall back or fail to run.";
            Rdna2Hint.Visibility = Visibility.Visible;
            FsrRrRow.Visibility = Visibility.Collapsed;
        }
        else
        {
            _isRdna2 = false;
            _isUnsupportedGpu = false;
            Rdna2Hint.Visibility = Visibility.Collapsed;
            FsrRrRow.Visibility = Visibility.Visible;
            ModelsDropdownToggle.IsEnabled = true;
        }
    }

    private async Task ProbeGpuModelsAsync()
    {
        string? python = _env.FindBundledPython();
        string? builder = _env.FindModelBuilder();
        if (python == null || builder == null)
            return;

        try
        {
            var (exitCode, output) = await Task.Run(() =>
            {
                var psi = new ProcessStartInfo
                {
                    FileName = python,
                    Arguments = $"\"{builder}\" --list-models \"{(_env.RuntimeDir)}\"",
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    StandardOutputEncoding = Encoding.UTF8
                };
                psi.Environment["PYTHONNOUSERSITE"] = "1";
                psi.Environment.Remove("PYTHONHOME");
                psi.Environment.Remove("PYTHONPATH");
                psi.Environment.Remove("PYTHONSTARTUP");

                using var proc = Process.Start(psi);
                if (proc == null) return (-1, "");
                var outTask = proc.StandardOutput.ReadToEndAsync();
                var errTask = proc.StandardError.ReadToEndAsync();
                if (!proc.WaitForExit(15000))
                {
                    try { proc.Kill(entireProcessTree: true); } catch { /* ignore */ }
                    return (-1, "");
                }
                Task.WaitAll([outTask, errTask], 2000);
                string stdout = outTask.IsCompletedSuccessfully ? outTask.Result.Trim() : "";
                return (proc.ExitCode, stdout);
            });

            if (exitCode != 0 || string.IsNullOrWhiteSpace(output))
                return;

            InstallerLogger.Write("GPU", $"list-models returned: {output}");

            if (output.Equals("none", StringComparison.OrdinalIgnoreCase))
            {
                _isRdna2 = true;
                ModelsDropdownToggle.IsEnabled = false;
                Rdna2Hint.Visibility = Visibility.Visible;
                FsrRrRow.Visibility = Visibility.Collapsed;
                GpuPill.Visibility = Visibility.Visible;

                if (_isUnsupportedGpu && _detectedGpu != null)
                {
                    ModelsDropdownToggle.Content = $"{_detectedGpu.Label} (unsupported — no WMMA)";
                    SetGpuBadge(_detectedGpu.Label, _detectedGpu.ShortModelName, _detectedGpu.TooltipText);
                }
                else
                {
                    ModelsDropdownToggle.Content = "ZLUDA mode (no engine models needed)";
                    Rdna2Hint.Foreground = (Brush)FindResource("TextMuted");
                    Rdna2Hint.Text = "Your RDNA2 GPU uses the ZLUDA path, so no native D3D12 engine models need to be compiled.";
                    SetGpuBadge(_detectedGpu?.Label ?? "RDNA2", _detectedGpu?.ShortModelName, _detectedGpu?.TooltipText);
                }
                return;
            }

            if (Regex.IsMatch(output, @"^[a-z0-9-]+(,[a-z0-9-]+)*$"))
            {
                var ids = output.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
                // Guard against older upstream build_engine_models.py returning RDNA4 models on RDNA1 (gfx101x)
                if (_isUnsupportedGpu && !ids.Any(i => i.Contains("gfx101", StringComparison.OrdinalIgnoreCase)))
                {
                    InstallerLogger.Write("GPU", $"Ignoring non-RDNA1 model list on {_detectedGpu?.Label ?? "unsupported GPU"}: {output}");
                    return;
                }
                _isRdna2 = false;
                _isUnsupportedGpu = false;
                ModelsDropdownToggle.IsEnabled = true;
                Rdna2Hint.Visibility = Visibility.Collapsed;
                FsrRrRow.Visibility = Visibility.Visible;
                PopulateModels(ids);

                // Prefer DXGI-classified exact label + model name (distinguishes RDNA3 vs RDNA3.5, RDNA2, RDNA4).
                if (_detectedGpu is { Generation: RdnaGeneration.Rdna4 or RdnaGeneration.Rdna35 or RdnaGeneration.Rdna3 or RdnaGeneration.Rdna2 })
                {
                    SetGpuBadge(_detectedGpu.Label, _detectedGpu.ShortModelName, _detectedGpu.TooltipText);
                }
                else
                {
                    string arch = ids.Any(i => i.Contains("gfx10")) ? "RDNA2"
                        : ids.Any(i => i.Contains("gfx11")) ? "RDNA3"
                        : "RDNA4";
                    SetGpuBadge(arch);
                }
            }
        }
        catch { /* keep DXGI / fallback list quietly */ }
    }

    private void PopulateModels(IReadOnlyList<string> ids)
    {
        _defaultIds.Clear();
        _defaultIds.AddRange(ids);
        _allModels.Clear();
        _rrModels.Clear();
        _srModels.Clear();

        foreach (var id in ids)
        {
            var opt = ModelOption.FromId(id);
            _allModels.Add(opt);
            if (opt.Group == "Ray Reconstruction") _rrModels.Add(opt);
            else _srModels.Add(opt);
        }

        RrGroupHeader.Visibility = _rrModels.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        SrGroupHeader.Visibility = _srModels.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        UpdateModelsLabel();
    }

    private void UpdateModelsLabel()
    {
        if (_isRdna2 || ModelsDropdownToggle == null) return;
        var selected = _allModels.Where(m => m.IsSelected).Select(m => m.Id).ToList();
        if (selected.Count == _allModels.Count && _allModels.Count > 0)
        {
            ModelsDropdownToggle.Content = $"Models: All supported ({selected.Count}/{_allModels.Count})";
            ModelsDropdownToggle.ToolTip = string.Join(", ", selected);
        }
        else if (selected.Count == 0)
        {
            ModelsDropdownToggle.Content = "Models: None (DLLs only)";
            ModelsDropdownToggle.ToolTip = "Passes -NoEngine to install DLLs only.";
        }
        else
        {
            ModelsDropdownToggle.Content = $"Models: {selected.Count} selected";
            ModelsDropdownToggle.ToolTip = string.Join(", ", selected);
        }
    }

    private bool IsReleaseInstalled(ReleaseInfo info) =>
        !string.IsNullOrWhiteSpace(_localVersion.Version) &&
        string.Equals(_localVersion.Version.Trim().TrimStart('v', 'V'),
                      info.Tag.Trim().TrimStart('v', 'V'),
                      StringComparison.OrdinalIgnoreCase);

    private string GetReleaseWorkDir(ReleaseInfo info)
    {
        string baseReleasesRoot = InstallerLogger.CanWriteToDir(AppContext.BaseDirectory)
            ? Path.Combine(AppContext.BaseDirectory, "releases")
            : Path.Combine(_env.CacheDir, "releases");
        return Path.Combine(baseReleasesRoot, ReleaseChecker.SanitizeFolderName(info.Tag));
    }

    private bool IsReleaseDownloadedLocally(ReleaseInfo info)
    {
        if (info.Kind is ReleaseKind.LocalFolder or ReleaseKind.LocalZip)
            return true;
        try
        {
            string zipPath = Path.Combine(GetReleaseWorkDir(info), info.AssetName);
            if (!File.Exists(zipPath)) return false;
            return info.AssetSizeBytes <= 0 || new FileInfo(zipPath).Length == info.AssetSizeBytes;
        }
        catch { return false; }
    }

    private void UpdateConsentGate()
    {
        if (_isRunning || RequiredHint == null || PrimaryActionButton == null || NvidiaCheck == null) return;
        var selectedRelease = GetSelectedRelease();
        bool hasSource = _env.HasPackage || selectedRelease != null || !string.IsNullOrEmpty(_demoMode);
        bool isDemoFirstTime = string.Equals(_demoMode, "firsttime", StringComparison.OrdinalIgnoreCase);
        bool hasUpdatedDlss = !isDemoFirstTime && _deps.HasUpdatedDlssVersion;
        bool nvidiaCached = !isDemoFirstTime && _env.NvidiaCached && !hasUpdatedDlss;
        bool fsrCached = !isDemoFirstTime && _env.FsrRrCached;
        bool needNvidia = !nvidiaCached && NvidiaCheck.IsChecked != true;
        RequiredHint.Text = needNvidia
            ? (hasUpdatedDlss
                ? $"Action required: confirm download of updated licensed NVIDIA files ({_deps.DlssVersion}) before Install can start."
                : "Action required: agree to download licensed NVIDIA files above before Install can start.")
            : "";
        RequiredHint.Visibility = needNvidia ? Visibility.Visible : Visibility.Collapsed;
        PrimaryActionButton.IsEnabled = hasSource && !needNvidia;

        // First-time license visual highlight (clear cue that install is locked until accepted)
        if (!nvidiaCached)
        {
            NvidiaCachedBadge.Visibility = Visibility.Collapsed;
            OpenNvidiaFolderButton.Visibility = Visibility.Collapsed;
            DeleteNvidiaCacheButton.Visibility = Visibility.Collapsed;
            NvidiaLicenseBadge.Visibility = Visibility.Visible;
            if (NvidiaCheck.IsChecked == true)
            {
                NvidiaRowCard.Background = new SolidColorBrush(Color.FromRgb(0x16, 0x1F, 0x1A));
                NvidiaRowCard.BorderBrush = new SolidColorBrush(Color.FromRgb(0x2B, 0x56, 0x3C));
                NvidiaLicenseBadge.Background = new SolidColorBrush(Color.FromRgb(0x14, 0x29, 0x1E));
                NvidiaLicenseBadge.BorderBrush = new SolidColorBrush(Color.FromRgb(0x24, 0x53, 0x39));
                NvidiaLicenseBadgeText.Foreground = (Brush)FindResource("StatusOk");
                NvidiaLicenseBadgeText.Text = "Accepted";
            }
            else
            {
                NvidiaRowCard.Background = new SolidColorBrush(Color.FromRgb(0x22, 0x1B, 0x12));
                NvidiaRowCard.BorderBrush = new SolidColorBrush(Color.FromRgb(0x6D, 0x4E, 0x20));
                NvidiaLicenseBadge.Background = new SolidColorBrush(Color.FromRgb(0x2A, 0x1F, 0x12));
                NvidiaLicenseBadge.BorderBrush = new SolidColorBrush(Color.FromRgb(0x5C, 0x40, 0x1C));
                NvidiaLicenseBadgeText.Foreground = (Brush)FindResource("StatusWarn");
                NvidiaLicenseBadgeText.Text = "License required";
            }
        }
        else
        {
            NvidiaRowCard.Background = Brushes.Transparent;
            NvidiaRowCard.BorderBrush = Brushes.Transparent;
            NvidiaLicenseBadge.Visibility = Visibility.Collapsed;
        }

        if (!fsrCached && FsrRrOptionalBadge != null)
        {
            FsrRrOptionalBadge.Visibility = Visibility.Visible;
            if (FsrRrCheck.IsChecked == true)
            {
                FsrRrOptionalBadge.Background = new SolidColorBrush(Color.FromRgb(0x14, 0x29, 0x1E));
                FsrRrOptionalBadge.BorderBrush = new SolidColorBrush(Color.FromRgb(0x24, 0x53, 0x39));
                FsrRrOptionalBadgeText.Foreground = (Brush)FindResource("StatusOk");
                FsrRrOptionalBadgeText.Text = "Accepted";
            }
            else
            {
                FsrRrOptionalBadge.Background = (Brush)Application.Current.Resources["BgControl"];
                FsrRrOptionalBadge.BorderBrush = (Brush)Application.Current.Resources["BorderControl"];
                FsrRrOptionalBadgeText.Foreground = (Brush)Application.Current.Resources["TextSecondary"];
                FsrRrOptionalBadgeText.Text = "Optional";
            }
        }

        if (!_isFinished)
        {
            if (selectedRelease != null)
            {
                bool installed = IsReleaseInstalled(selectedRelease);
                string shortTag = selectedRelease.ShortLabel.Length > 14 ? "version" : selectedRelease.ShortLabel;
                PrimaryActionButton.Content = installed ? $"Reinstall {shortTag}" : $"Install {shortTag}";
                PrimaryActionButton.ToolTip = installed
                    ? $"Reinstall selected version ({selectedRelease.Tag})"
                    : $"Install selected version ({selectedRelease.Tag})";
            }
            else if (_env.NvidiaCached && _env.HasPackage)
            {
                PrimaryActionButton.Content = "Reinstall";
                PrimaryActionButton.ToolTip = "Run local installer again";
            }
            else
            {
                PrimaryActionButton.Content = "Compile";
                PrimaryActionButton.ToolTip = null;
            }
            PrimaryActionButton.Style = (Style)FindResource("PrimaryCtaStyle");
        }
        else if (selectedRelease != null)
        {
            bool installed = IsReleaseInstalled(selectedRelease);
            string shortTag = selectedRelease.ShortLabel.Length > 14 ? "version" : selectedRelease.ShortLabel;
            PrimaryActionButton.Content = installed ? $"Reinstall {shortTag}" : $"Install {shortTag}";
            PrimaryActionButton.Style = (Style)FindResource("PrimaryCtaStyle");
        }
        else if (_state == RunState.Done)
        {
            PrimaryActionButton.Content = "✓ Done";
            PrimaryActionButton.Style = (Style)FindResource("DoneButtonStyle");
        }
    }

    private ReleaseInfo? GetSelectedRelease() =>
        _selectedRelease.TryGetValue(_selectedChannel, out var info) ? info : null;

    private bool IsSelectedReleaseLatest()
    {
        var sel = GetSelectedRelease();
        if (sel == null) return false;
        if (!_releaseCache.TryGetValue(_selectedChannel, out var list) || list.Count == 0) return false;
        return ReferenceEquals(sel, list[0]) || string.Equals(sel.Tag, list[0].Tag, StringComparison.OrdinalIgnoreCase);
    }

    private async Task RefreshReleasesAsync(bool force)
    {
        _releaseCheckCts?.Cancel();
        _releaseCheckCts?.Dispose();
        var cts = new CancellationTokenSource();
        _releaseCheckCts = cts;
        int myGen = ++_releaseCheckGen;

        if (force)
        {
            _releaseCache.Remove(ReleaseChannel.Stable);
            _releaseCache.Remove(ReleaseChannel.Nightly);
            _selectedRelease.Remove(ReleaseChannel.Stable);
            _selectedRelease.Remove(ReleaseChannel.Nightly);
            _releaseErrors.Remove(ReleaseChannel.Stable);
            _releaseErrors.Remove(ReleaseChannel.Nightly);
            _fromDiskCache.Remove(ReleaseChannel.Stable);
            _fromDiskCache.Remove(ReleaseChannel.Nightly);
        }

        _releaseCheckInProgress = true;
        RefreshReleaseButton.IsEnabled = false;
        UpdateStatusText.Text = "Checking available Windows versions...";
        UpdateStatusText.ToolTip = null;
        VersionComboBox.Visibility = Visibility.Collapsed;
        ReleaseNotesButton.Visibility = Visibility.Collapsed;

        try
        {
            // Fetch both Stable and Nightly in parallel with safe retry + disk fallback
            var stableTask = FetchChannelSafeAsync(ReleaseChannel.Stable, force, cts.Token);
            var nightlyTask = FetchChannelSafeAsync(ReleaseChannel.Nightly, force, cts.Token);
            await Task.WhenAll(stableTask, nightlyTask);
        }
        catch (OperationCanceledException)
        {
            return;
        }
        finally
        {
            if (myGen == _releaseCheckGen)
            {
                _releaseCheckInProgress = false;
                RefreshReleaseButton.IsEnabled = true;
            }
        }

        if (myGen == _releaseCheckGen)
            ApplyReleaseChannelUi();
    }

    private async Task FetchChannelSafeAsync(ReleaseChannel channel, bool force, CancellationToken ct)
    {
        if (!force && _releaseCache.TryGetValue(channel, out var existing) && existing.Count > 0 && !_fromDiskCache.Contains(channel))
            return;

        try
        {
            var list = await ReleaseChecker.FetchWindowsReleasesAsync(channel, ct);
            ct.ThrowIfCancellationRequested();
            _releaseCache[channel] = list;
            _selectedRelease[channel] = list.Count > 0 ? list[0] : null;
            _releaseErrors[channel] = list.Count == 0 ? "No Windows .zip releases found." : null;
            _fromDiskCache.Remove(channel);
            if (list.Count > 0)
                ReleaseChecker.SaveReleasesCache(_env.CacheDir, channel, list);
            InstallerLogger.Write("NET", $"Fetched {list.Count} {channel} release(s).");
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            InstallerLogger.Write("NET", $"Failed to fetch {channel} releases: {ex.Message}");
            // Do not permanently poison the cache with an empty failure list.
            // If we have a saved version list on disk, show it clearly marked as cached.
            var disk = ReleaseChecker.LoadReleasesCache(_env.CacheDir, channel);
            if (disk.Count > 0)
            {
                _releaseCache[channel] = disk;
                _selectedRelease[channel] = disk[0];
                _fromDiskCache.Add(channel);
                _releaseErrors[channel] = $"Using cached list ({ex.Message})";
            }
            else
            {
                _releaseCache.Remove(channel);
                _selectedRelease.Remove(channel);
                _fromDiskCache.Remove(channel);
                _releaseErrors[channel] = ex is TaskCanceledException
                    ? "Request timed out — click ↻ to retry."
                    : ex.Message;
            }
        }
    }

    private void PopulateVersionCombo(IReadOnlyList<ReleaseInfo> list, ReleaseInfo? selected)
    {
        _updatingVersionCombo = true;
        try
        {
            VersionComboBox.Items.Clear();
            if (list.Count == 0)
            {
                VersionComboBox.Visibility = Visibility.Collapsed;
                return;
            }
            int selIdx = 0;
            for (int i = 0; i < list.Count; i++)
            {
                var rel = list[i];
                bool isLatest = i == 0 && _selectedChannel != ReleaseChannel.Custom;
                string label = rel.VersionListLabel(isLatest);
                if (IsReleaseInstalled(rel)) label += "  · Installed";
                else if (IsReleaseDownloadedLocally(rel)) label += "  · Cached";
                VersionComboBox.Items.Add(new VersionListItem(rel, isLatest, label));
                if (selected != null && string.Equals(rel.Tag, selected.Tag, StringComparison.OrdinalIgnoreCase))
                    selIdx = i;
            }
            VersionComboBox.SelectedIndex = selIdx;
            VersionComboBox.Visibility = Visibility.Visible;
        }
        finally
        {
            _updatingVersionCombo = false;
        }
    }

    private void VersionComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_updatingVersionCombo || VersionComboBox.SelectedItem is not VersionListItem item) return;
        _selectedRelease[_selectedChannel] = item.Release;
        _isFinished = false;
        if (string.IsNullOrEmpty(_demoMode))
            RefreshCacheVisuals();
        ApplyReleaseChannelUi();
    }

    private void ApplyReleaseChannelUi()
    {
        if (UpdateStatusText == null || UpdateRow == null || CustomSourceBar == null) return;
        CustomSourceBar.Visibility = _selectedChannel == ReleaseChannel.Custom ? Visibility.Visible : Visibility.Collapsed;

        _releaseCache.TryGetValue(_selectedChannel, out var list);
        list ??= [];
        var info = GetSelectedRelease();
        if (info == null && list.Count > 0)
        {
            info = list[0];
            _selectedRelease[_selectedChannel] = info;
        }

        string channelName = _selectedChannel switch
        {
            ReleaseChannel.Stable => "Stable",
            ReleaseChannel.Nightly => "Nightly",
            _ => "Custom"
        };

        PopulateVersionCombo(list, info);

        if (info == null)
        {
            if (_selectedChannel == ReleaseChannel.Custom)
            {
                UpdateStatusText.Text = _customError ?? (string.IsNullOrWhiteSpace(CustomSourceBox.Text) ? "Enter fork, URL or local path" : "Click Check to query");
                UpdateStatusText.ToolTip = _customError;
            }
            else if (_releaseCheckInProgress)
            {
                UpdateStatusText.Text = "Checking available Windows versions...";
                UpdateStatusText.ToolTip = null;
            }
            else
            {
                string? err = _releaseErrors.TryGetValue(_selectedChannel, out var e) ? e : null;
                bool isRateLimit = err != null && err.Contains("rate limit", StringComparison.OrdinalIgnoreCase);
                bool isTimeout = err != null && err.Contains("timed out", StringComparison.OrdinalIgnoreCase);
                UpdateStatusText.Text = isRateLimit
                    ? $"{channelName}: rate limited (click Reload later)"
                    : isTimeout
                        ? $"{channelName}: timeout (click Reload)"
                        : $"{channelName}: check failed (click Reload)";
                UpdateStatusText.ToolTip = err;
            }
            ReleaseNotesButton.Visibility = Visibility.Collapsed;
            UpdateRow.Visibility = Visibility.Collapsed;
            InstalledBadge.Visibility = Visibility.Collapsed;
            UpdateBadge.Visibility = Visibility.Collapsed;
            UpdateConsentGate();
            return;
        }

        bool isFromCache = _fromDiskCache.Contains(_selectedChannel);
        string? cachedErr = _releaseErrors.TryGetValue(_selectedChannel, out var ce) ? ce : null;

        bool matchesLocal = IsReleaseInstalled(info);
        bool isCachedZip = IsReleaseDownloadedLocally(info);
        string dateText = info.PublishedAt > DateTimeOffset.MinValue ? info.PublishedAt.ToLocalTime().ToString("yyyy-MM-dd") : "";
        string localNote = !string.IsNullOrWhiteSpace(_localVersion.Version) ? $" (installed: {_localVersion.Version})" : "";
        string privateMark = info.IsPrivateAuth ? " 🔒" : "";

        UpdateStatusText.Text = _selectedChannel == ReleaseChannel.Custom
            ? $"Source{privateMark}:"
            : $"Version{privateMark}:";
        UpdateStatusText.ToolTip = isFromCache && !string.IsNullOrEmpty(cachedErr)
            ? $"Offline version list — {cachedErr}\n{info.AssetName} · {(info.SizeMb > 0 ? $"{info.SizeMb:F1} MB" : "local folder")} · {dateText}{localNote}"
            : $"{info.AssetName} · {(info.SizeMb > 0 ? $"{info.SizeMb:F1} MB" : "local folder")} · {dateText}{localNote}";

        if (!string.IsNullOrEmpty(info.HtmlUrl) && info.HtmlUrl.StartsWith("http", StringComparison.OrdinalIgnoreCase))
        {
            ReleaseNotesButton.Tag = info.HtmlUrl;
            ReleaseNotesButton.Visibility = Visibility.Visible;
        }
        else
        {
            ReleaseNotesButton.Visibility = Visibility.Collapsed;
        }

        bool isUpdateAvailable = _selectedChannel != ReleaseChannel.Custom &&
                                 IsSelectedReleaseLatest() &&
                                 !matchesLocal &&
                                 !string.IsNullOrWhiteSpace(_localVersion.Version) &&
                                 ReleaseChecker.IsNewerThanLocal(info, _localVersion);

        UpdateRow.Visibility = Visibility.Visible;
        if (info.Kind == ReleaseKind.LocalFolder)
        {
            UpdateCheckLabel.Text = $"Local folder: {info.ShortLabel}";
            UpdateCheckSize.Text = "";
        }
        else if (info.Kind == ReleaseKind.LocalZip)
        {
            UpdateCheckLabel.Text = $"Local archive: {info.AssetName}";
            UpdateCheckSize.Text = info.SizeMb > 0 ? $" ({info.SizeMb:F1} MB)" : "";
        }
        else if (matchesLocal && isCachedZip)
        {
            long diskBytes = GetPathSizeBytes(GetReleaseWorkDir(info));
            UpdateCheckLabel.Text = $"{info.ShortLabel} — installed & saved locally";
            UpdateCheckSize.Text = diskBytes > 0 ? $"  ({FormatBytes(diskBytes)} on disk)" : "";
        }
        else if (matchesLocal)
        {
            UpdateCheckLabel.Text = $"{info.ShortLabel} — installed";
            UpdateCheckSize.Text = info.SizeMb > 0 ? $"  (~{info.SizeMb:F0} MB to re-download)" : "";
        }
        else if (isCachedZip)
        {
            long diskBytes = GetPathSizeBytes(GetReleaseWorkDir(info));
            UpdateCheckLabel.Text = isUpdateAvailable
                ? $"Update available: {info.ShortLabel} — downloaded locally, ready to install"
                : $"{info.ShortLabel} — downloaded locally, ready to install";
            UpdateCheckSize.Text = diskBytes > 0 ? $"  ({FormatBytes(diskBytes)} on disk)" : "";
        }
        else
        {
            UpdateCheckLabel.Text = isUpdateAvailable
                ? $"Update available: {channelName} {info.ShortLabel}"
                : $"{channelName} {info.ShortLabel} — ready to download";
            UpdateCheckSize.Text = info.SizeMb > 0 ? $"  (~{info.SizeMb:F0} MB)" : "";
        }

        InstalledBadge.Visibility = matchesLocal ? Visibility.Visible : Visibility.Collapsed;
        if (info.Kind is ReleaseKind.LocalFolder or ReleaseKind.LocalZip)
        {
            UpdateBadge.Visibility = Visibility.Visible;
            UpdateBadge.Background = new SolidColorBrush(Color.FromRgb(0x16, 0x22, 0x30));
            UpdateBadge.BorderBrush = new SolidColorBrush(Color.FromRgb(0x2B, 0x46, 0x66));
            UpdateBadgeText.Foreground = new SolidColorBrush(Color.FromRgb(0x79, 0xB8, 0xFF));
            UpdateBadgeText.Text = "Local";
            OpenReleaseFolderButton.Visibility = Visibility.Visible;
            DeleteReleaseCacheButton.Visibility = Visibility.Collapsed;
        }
        else if (isCachedZip)
        {
            UpdateBadge.Visibility = Visibility.Visible;
            UpdateBadge.Background = new SolidColorBrush(Color.FromRgb(0x16, 0x22, 0x30));
            UpdateBadge.BorderBrush = new SolidColorBrush(Color.FromRgb(0x2B, 0x46, 0x66));
            UpdateBadgeText.Foreground = new SolidColorBrush(Color.FromRgb(0x79, 0xB8, 0xFF));
            UpdateBadgeText.Text = isUpdateAvailable ? "Update · Cached" : "Cached";
            OpenReleaseFolderButton.Visibility = Visibility.Visible;
            DeleteReleaseCacheButton.Visibility = Visibility.Visible;
            long cachedSz = GetPathSizeBytes(GetReleaseWorkDir(info));
            DeleteReleaseCacheButton.ToolTip = cachedSz > 0
                ? $"Delete cached {info.ShortLabel} ({FormatBytes(cachedSz)})"
                : $"Delete cached {info.ShortLabel}";
        }
        else
        {
            UpdateBadge.Visibility = Visibility.Visible;
            UpdateBadge.Background = new SolidColorBrush(Color.FromRgb(0x24, 0x1C, 0x16));
            UpdateBadge.BorderBrush = new SolidColorBrush(Color.FromRgb(0x4A, 0x37, 0x28));
            UpdateBadgeText.Foreground = (Brush)FindResource("StatusWarn");
            UpdateBadgeText.Text = isUpdateAvailable ? "Update available" : (info.IsPrivateAuth ? "Private" : "Online");
            OpenReleaseFolderButton.Visibility = Visibility.Collapsed;
            DeleteReleaseCacheButton.Visibility = Visibility.Collapsed;
        }

        if (!_env.HasPackage && ErrorBanner.Visibility == Visibility.Visible)
            ErrorBanner.Visibility = Visibility.Collapsed;

        UpdateInstallModeUi();
        UpdateConsentGate();
    }

    private void Channel_Changed(object sender, RoutedEventArgs e)
    {
        if (ChannelStableRadio == null || ChannelNightlyRadio == null || ChannelCustomRadio == null) return;
        _selectedChannel = ChannelNightlyRadio.IsChecked == true
            ? ReleaseChannel.Nightly
            : ChannelCustomRadio.IsChecked == true
                ? ReleaseChannel.Custom
                : ReleaseChannel.Stable;
        if (!string.IsNullOrEmpty(_demoMode))
        {
            ApplyDemoChannel();
            return;
        }
        ApplyReleaseChannelUi();
        // If this channel has no fresh data yet and no check is running, retry automatically on switch.
        if (_selectedChannel != ReleaseChannel.Custom &&
            !_releaseCheckInProgress &&
            (!_releaseCache.TryGetValue(_selectedChannel, out var list) || list.Count == 0 || _fromDiskCache.Contains(_selectedChannel)))
        {
            _ = RefreshReleasesAsync(force: false);
        }
    }

    private async void RefreshRelease_Click(object sender, RoutedEventArgs e)
    {
        if (!string.IsNullOrEmpty(_demoMode)) return;
        if (_selectedChannel == ReleaseChannel.Custom)
            await ResolveCustomAsync();
        else
            await RefreshReleasesAsync(force: true);
    }

    private async void CheckCustom_Click(object sender, RoutedEventArgs e) => await ResolveCustomAsync();

    private void BrowseCustom_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Title = "Select a custom D4R Windows .zip build",
            Filter = "D4R build archives (*.zip)|*.zip|All files (*.*)|*.*"
        };
        if (dlg.ShowDialog(this) == true)
        {
            CustomSourceBox.Text = dlg.FileName;
            _ = ResolveCustomAsync();
        }
    }

    private void CustomSourceBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (CustomSourcePlaceholder != null)
            CustomSourcePlaceholder.Visibility = string.IsNullOrEmpty(CustomSourceBox.Text) ? Visibility.Visible : Visibility.Collapsed;
    }

    private void CustomTokenBox_PasswordChanged(object sender, RoutedEventArgs e)
    {
        if (CustomTokenPlaceholder != null)
            CustomTokenPlaceholder.Visibility = string.IsNullOrEmpty(CustomTokenBox.Password) ? Visibility.Visible : Visibility.Collapsed;
    }

    private async void CustomSourceBox_KeyDown(object sender, System.Windows.Input.KeyEventArgs e)
    {
        if (e.Key == System.Windows.Input.Key.Enter)
            await ResolveCustomAsync();
    }

    private async Task ResolveCustomAsync()
    {
        string source = CustomSourceBox.Text.Trim();
        _customError = null;
        if (string.IsNullOrWhiteSpace(source))
        {
            _releaseCache.Remove(ReleaseChannel.Custom);
            _selectedRelease.Remove(ReleaseChannel.Custom);
            ApplyReleaseChannelUi();
            return;
        }

        UpdateStatusText.Text = "Checking custom source...";
        VersionComboBox.Visibility = Visibility.Collapsed;
        _releaseCheckCts?.Cancel();
        _releaseCheckCts?.Dispose();
        var cts = new CancellationTokenSource();
        _releaseCheckCts = cts;
        int myGen = ++_releaseCheckGen;
        _releaseCheckInProgress = true;
        RefreshReleaseButton.IsEnabled = false;
        try
        {
            var list = await ReleaseChecker.ResolveCustomReleasesAsync(source, CustomTokenBox.Password, cts.Token);
            if (myGen != _releaseCheckGen) return;
            _releaseCache[ReleaseChannel.Custom] = list;
            _selectedRelease[ReleaseChannel.Custom] = list.Count > 0 ? list[0] : null;
            if (list.Count == 0)
                _customError = "No Windows .zip release found.";
            else
            {
                _settings.CustomSource = source;
                _settings.Save(_env.CacheDir);
            }
        }
        catch (OperationCanceledException)
        {
            return;
        }
        catch (Exception ex)
        {
            if (myGen != _releaseCheckGen) return;
            InstallerLogger.Write("NET", $"Custom source check failed ({source}): {ex.Message}");
            _releaseCache.Remove(ReleaseChannel.Custom);
            _selectedRelease.Remove(ReleaseChannel.Custom);
            _customError = ex is TaskCanceledException
                ? "Request timed out — click Check to retry."
                : (ex.Message.Length > 72 ? ex.Message[..72] + "…" : ex.Message);
        }
        finally
        {
            if (myGen == _releaseCheckGen)
            {
                _releaseCheckInProgress = false;
                RefreshReleaseButton.IsEnabled = true;
            }
        }
        if (myGen == _releaseCheckGen)
            ApplyReleaseChannelUi();
    }

    private void ApplyDemoChannel()
    {
        CustomSourceBar.Visibility = _selectedChannel == ReleaseChannel.Custom ? Visibility.Visible : Visibility.Collapsed;
        VersionComboBox.Visibility = Visibility.Visible;
        _updatingVersionCombo = true;
        VersionComboBox.Items.Clear();
        if (_selectedChannel == ReleaseChannel.Stable)
        {
            VersionComboBox.Items.Add("v0.2.1 · 2026-12-28  · Installed");
            VersionComboBox.Items.Add("v0.2.0 · 2026-12-10  · Cached");
            VersionComboBox.Items.Add("v0.1.5a · 2026-11-28");
            VersionComboBox.SelectedIndex = 0;
            UpdateStatusText.Text = "Version:";
            UpdateCheckLabel.Text = "v0.2.1 — installed & saved locally";
            UpdateCheckSize.Text = "  (420.0 MB on disk)";
            InstalledBadge.Visibility = Visibility.Visible;
            UpdateBadge.Visibility = Visibility.Visible;
            UpdateBadgeText.Text = "Cached";
            ReleaseNotesButton.Visibility = Visibility.Visible;
        }
        else if (_selectedChannel == ReleaseChannel.Nightly)
        {
            VersionComboBox.Items.Add("nightly 12.29 · 2026-12-29");
            VersionComboBox.Items.Add("nightly 12.24 · 2026-12-24");
            VersionComboBox.SelectedIndex = 0;
            UpdateStatusText.Text = "Version:";
            UpdateCheckLabel.Text = "Nightly 12.29 — ready to download";
            UpdateCheckSize.Text = "  (~124 MB)";
            InstalledBadge.Visibility = Visibility.Collapsed;
            UpdateBadge.Visibility = Visibility.Visible;
            UpdateBadgeText.Text = "Online";
            ReleaseNotesButton.Visibility = Visibility.Visible;
        }
        else
        {
            VersionComboBox.Items.Add("windows-k-rdna4-20261121 🔒");
            VersionComboBox.SelectedIndex = 0;
            UpdateStatusText.Text = "Source 🔒:";
            UpdateCheckLabel.Text = "Custom windows-k-rdna4-20261121 — ready to download";
            UpdateCheckSize.Text = "  (~125 MB)";
            InstalledBadge.Visibility = Visibility.Collapsed;
            UpdateBadge.Visibility = Visibility.Visible;
            UpdateBadgeText.Text = "Private";
            ReleaseNotesButton.Visibility = Visibility.Visible;
        }
        _updatingVersionCombo = false;
    }

    private void ModelsDropdownToggle_Checked(object sender, RoutedEventArgs e) => UpdateModelsLabel();
    private void ModelCheck_Changed(object sender, RoutedEventArgs e) => UpdateModelsLabel();
    private void ConsentCheck_Changed(object sender, RoutedEventArgs e) => UpdateConsentGate();

    private void SelectAllModels_Click(object sender, RoutedEventArgs e)
    {
        foreach (var m in _allModels) m.IsSelected = true;
        UpdateModelsLabel();
    }

    private void SelectDefaultModels_Click(object sender, RoutedEventArgs e)
    {
        foreach (var m in _allModels) m.IsSelected = _defaultIds.Contains(m.Id);
        UpdateModelsLabel();
    }

    private void ClearModels_Click(object sender, RoutedEventArgs e)
    {
        foreach (var m in _allModels) m.IsSelected = false;
        UpdateModelsLabel();
    }

    private void OpenUrl_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string url } && !string.IsNullOrWhiteSpace(url))
        {
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
            catch { /* ignore */ }
        }
    }

    private void DetailsToggle_Click(object sender, RoutedEventArgs e)
    {
        bool open = LogDrawer.Visibility != Visibility.Visible;
        LogDrawer.Visibility = open ? Visibility.Visible : Visibility.Collapsed;
        DetailsToggleButton.Content = open ? "▾ Hide details" : "▸ View details";
        if (open)
            LogTextBox.ScrollToEnd();
    }

    private void OpenGuiLog_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string p = InstallerLogger.LogFilePath;
            if (!File.Exists(p))
                InstallerLogger.Write("GUI", "Log opened by user.");
            Process.Start(new ProcessStartInfo(p) { UseShellExecute = true });
        }
        catch { /* ignore */ }
    }

    private void CopyLog_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            Clipboard.SetText(_logBuffer.ToString());
            CopyLogButton.Content = "Copied!";
            var reset = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1.8) };
            reset.Tick += (_, _) => { reset.Stop(); CopyLogButton.Content = "Copy log"; };
            reset.Start();
        }
        catch { /* ignore */ }
    }

    private void CopyFolder_Click(object sender, RoutedEventArgs e)
    {
        if (!_lastRunUniversal)
        {
            OpenFolder_Click(sender, e);
            return;
        }
        string target = !string.IsNullOrEmpty(_lastRunDropDir) ? _lastRunDropDir : _env.OptiScalerDropDir;
        if (!Directory.Exists(target))
        {
            OpenFolder_Click(sender, e);
            return;
        }

        try
        {
            var list = new StringCollection { target };
            Clipboard.SetFileDropList(list);
            CopyFolderButton.Content = "✓ Copied! Press Ctrl+V";
            _copyResetTimer.Stop();
            _copyResetTimer.Start();
        }
        catch
        {
            try { Clipboard.SetText(target); } catch { /* ignore */ }
        }
    }

    private void OpenFolder_Click(object sender, RoutedEventArgs e)
    {
        string preferred = !_lastRunUniversal && !string.IsNullOrEmpty(_lastRunGameDir)
            ? _lastRunGameDir
            : (!string.IsNullOrEmpty(_lastRunDropDir) ? _lastRunDropDir : _env.OptiScalerDropDir);
        string target = Directory.Exists(preferred) ? preferred : _env.CacheDir;
        try { Process.Start(new ProcessStartInfo("explorer.exe", $"\"{target}\"") { UseShellExecute = true }); }
        catch { /* ignore */ }
    }

    private void ThemeToggle_Click(object sender, RoutedEventArgs e)
    {
        _activeTheme = _activeTheme switch
        {
            "warm" => "pitch",
            "pitch" => "slate",
            _ => "warm"
        };
        ApplyTheme(_activeTheme);
        _settings.Theme = _activeTheme;
        _settings.Save(_env.CacheDir);
    }

    private void ApplyTheme(string theme)
    {
        Color bgTop, bgMid, bgBot, bgSurface, bgElevated, bgInset, bgControl, bgControlHover, borderSubtle, borderControl, borderControlHover, textPrimary, textSecondary, textMuted;
        Color rootBorder, footerBg, footerBorder, barBg, barBorder, rowBg, rowBorder;
        string label;

        if (theme == "pitch")
        {
            // Deep soft obsidian black (slightly lifted from pure #000000)
            bgTop = Color.FromRgb(0x0E, 0x0E, 0x10);
            bgMid = Color.FromRgb(0x0A, 0x0A, 0x0B);
            bgBot = Color.FromRgb(0x07, 0x07, 0x08);
            bgSurface = Color.FromRgb(0x12, 0x12, 0x14);
            bgElevated = Color.FromRgb(0x1C, 0x1C, 0x1F);
            bgInset = Color.FromRgb(0x08, 0x08, 0x0A);
            bgControl = Color.FromRgb(0x1A, 0x1A, 0x1D);
            bgControlHover = Color.FromRgb(0x27, 0x27, 0x2B);
            borderSubtle = Color.FromRgb(0x2B, 0x2B, 0x30);
            borderControl = Color.FromRgb(0x34, 0x34, 0x3A);
            borderControlHover = Color.FromRgb(0x4E, 0x4E, 0x57);
            textPrimary = Color.FromRgb(0xF5, 0xF5, 0xF7);
            textSecondary = Color.FromRgb(0xB8, 0xB8, 0xBE);
            textMuted = Color.FromRgb(0x85, 0x85, 0x8D);
            rootBorder = Color.FromRgb(0x2A, 0x2A, 0x2F);
            footerBg = Color.FromRgb(0x08, 0x08, 0x0A);
            footerBorder = Color.FromRgb(0x22, 0x22, 0x26);
            barBg = Color.FromRgb(0x11, 0x11, 0x13);
            barBorder = Color.FromRgb(0x2A, 0x2A, 0x2F);
            rowBg = Color.FromRgb(0x0D, 0x0D, 0x0F);
            rowBorder = Color.FromRgb(0x26, 0x26, 0x2B);
            label = "Black";
        }
        else if (theme == "slate")
        {
            // Darker blue-tinted slate gray (closer to OG D4R theme)
            bgTop = Color.FromRgb(0x19, 0x1D, 0x26);
            bgMid = Color.FromRgb(0x14, 0x18, 0x20);
            bgBot = Color.FromRgb(0x10, 0x14, 0x1B);
            bgSurface = Color.FromRgb(0x1B, 0x20, 0x2B);
            bgElevated = Color.FromRgb(0x24, 0x2A, 0x38);
            bgInset = Color.FromRgb(0x0F, 0x13, 0x1A);
            bgControl = Color.FromRgb(0x21, 0x27, 0x34);
            bgControlHover = Color.FromRgb(0x2D, 0x35, 0x46);
            borderSubtle = Color.FromRgb(0x2C, 0x33, 0x42);
            borderControl = Color.FromRgb(0x36, 0x3F, 0x52);
            borderControlHover = Color.FromRgb(0x4D, 0x59, 0x73);
            textPrimary = Color.FromRgb(0xEC, 0xEF, 0xF4);
            textSecondary = Color.FromRgb(0xAB, 0xB4, 0xC4);
            textMuted = Color.FromRgb(0x7B, 0x85, 0x99);
            rootBorder = Color.FromRgb(0x2A, 0x31, 0x40);
            footerBg = Color.FromRgb(0x0F, 0x13, 0x1A);
            footerBorder = Color.FromRgb(0x23, 0x29, 0x36);
            barBg = Color.FromRgb(0x18, 0x1D, 0x27);
            barBorder = Color.FromRgb(0x2E, 0x36, 0x47);
            rowBg = Color.FromRgb(0x14, 0x18, 0x21);
            rowBorder = Color.FromRgb(0x29, 0x30, 0x3F);
            label = "Slate";
        }
        else
        {
            bgTop = Color.FromRgb(0x16, 0x12, 0x12);
            bgMid = Color.FromRgb(0x12, 0x0F, 0x0F);
            bgBot = Color.FromRgb(0x10, 0x0D, 0x0D);
            bgSurface = Color.FromRgb(0x1B, 0x16, 0x16);
            bgElevated = Color.FromRgb(0x26, 0x1E, 0x1E);
            bgInset = Color.FromRgb(0x14, 0x10, 0x10);
            bgControl = Color.FromRgb(0x22, 0x1B, 0x1B);
            bgControlHover = Color.FromRgb(0x32, 0x27, 0x27);
            borderSubtle = Color.FromRgb(0x33, 0x28, 0x28);
            borderControl = Color.FromRgb(0x3B, 0x2F, 0x2F);
            borderControlHover = Color.FromRgb(0x57, 0x44, 0x44);
            textPrimary = Color.FromRgb(0xF7, 0xF3, 0xF3);
            textSecondary = Color.FromRgb(0xBC, 0xB1, 0xB1);
            textMuted = Color.FromRgb(0x8E, 0x80, 0x80);
            rootBorder = Color.FromRgb(0x2E, 0x24, 0x24);
            footerBg = Color.FromRgb(0x10, 0x0D, 0x0D);
            footerBorder = Color.FromRgb(0x24, 0x1C, 0x1C);
            barBg = Color.FromRgb(0x19, 0x14, 0x14);
            barBorder = Color.FromRgb(0x31, 0x26, 0x26);
            rowBg = Color.FromRgb(0x15, 0x11, 0x11);
            rowBorder = Color.FromRgb(0x2C, 0x22, 0x22);
            label = "Warm";
        }

        var res = Application.Current.Resources;
        res["BgBase"] = new SolidColorBrush(bgMid);
        res["BgSurface"] = new SolidColorBrush(bgSurface);
        res["BgElevated"] = new SolidColorBrush(bgElevated);
        res["BgInset"] = new SolidColorBrush(bgInset);
        res["BgControl"] = new SolidColorBrush(bgControl);
        res["BgControlHover"] = new SolidColorBrush(bgControlHover);
        res["BorderSubtle"] = new SolidColorBrush(Color.FromArgb(0xE6, borderSubtle.R, borderSubtle.G, borderSubtle.B));
        res["BorderControl"] = new SolidColorBrush(borderControl);
        res["BorderControlHover"] = new SolidColorBrush(borderControlHover);
        res["TextPrimary"] = new SolidColorBrush(textPrimary);
        res["TextSecondary"] = new SolidColorBrush(textSecondary);
        res["TextMuted"] = new SolidColorBrush(textMuted);

        RootBorder.BorderBrush = new SolidColorBrush(rootBorder);
        RootBorder.Background = new LinearGradientBrush(
            new GradientStopCollection
            {
                new(bgTop, 0.0),
                new(bgMid, 0.45),
                new(bgBot, 1.0)
            },
            new Point(0.5, 0.0),
            new Point(0.5, 1.0));
        FooterBar.Background = new SolidColorBrush(footerBg);
        FooterBar.BorderBrush = new SolidColorBrush(footerBorder);
        VersionBar.Background = new SolidColorBrush(barBg);
        VersionBar.BorderBrush = new SolidColorBrush(barBorder);
        UpdateRow.Background = new SolidColorBrush(rowBg);
        UpdateRow.BorderBrush = new SolidColorBrush(rowBorder);
        InstallModeRow.Background = new SolidColorBrush(rowBg);
        InstallModeRow.BorderBrush = new SolidColorBrush(rowBorder);
        ThemeLabel.Text = label;
    }

    private void Minimize_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;

    private void Maximize_Click(object sender, RoutedEventArgs e) => ToggleMaximize();

    private void Close_Click(object sender, RoutedEventArgs e) => Close();

    private void Window_Closing(object? sender, System.ComponentModel.CancelEventArgs e)
    {
        if (_isRunning && !_allowClose)
        {
            e.Cancel = true;
            ExitModalOverlay.Visibility = Visibility.Visible;
            HeroLogoControl.SuppressGlitch = true;
            return;
        }
        _tickTimer.Stop();
        _copyResetTimer.Stop();
        try { _releaseCheckCts?.Cancel(); _releaseCheckCts?.Dispose(); } catch { /* ignore */ }
        try { _optiScanCts?.Cancel(); _optiScanCts?.Dispose(); } catch { /* ignore */ }
        RestoreWndProc();
        StopInstallerProcess();
        _job.Dispose();
    }

    private void RestoreWndProc()
    {
        if (_prevWndProc == IntPtr.Zero) return;
        try
        {
            IntPtr hwnd = new WindowInteropHelper(this).Handle;
            if (hwnd != IntPtr.Zero)
                NativeMethods.SetWindowLongPtr(hwnd, NativeMethods.GWLP_WNDPROC, _prevWndProc);
        }
        catch { /* ignore */ }
        _prevWndProc = IntPtr.Zero;
    }

    private void KeepRunning_Click(object sender, RoutedEventArgs e)
    {
        ExitModalOverlay.Visibility = Visibility.Collapsed;
        HeroLogoControl.SuppressGlitch = false;
    }

    private void ConfirmExit_Click(object sender, RoutedEventArgs e)
    {
        _allowClose = true;
        _tickTimer.Stop();
        _copyResetTimer.Stop();
        try { _releaseCheckCts?.Cancel(); _releaseCheckCts?.Dispose(); } catch { /* ignore */ }
        try { _optiScanCts?.Cancel(); _optiScanCts?.Dispose(); } catch { /* ignore */ }
        RestoreWndProc();
        StopInstallerProcess();
        _job.Dispose();
        Close();
    }

    private void PrimaryAction_Click(object sender, RoutedEventArgs e)
    {
        if (_isRunning)
        {
            CancelCompilation();
            return;
        }

        // Always install the currently selected release when one is selected.
        var selectedRelease = GetSelectedRelease();
        StartCompilation(rebuildEngine: false, downloadRelease: selectedRelease);
    }

    private void ReinstallLocal_Click(object sender, RoutedEventArgs e) =>
        StartCompilation(rebuildEngine: false, downloadRelease: null);

    private void Recompile_Click(object sender, RoutedEventArgs e) =>
        StartCompilation(rebuildEngine: true, downloadRelease: GetSelectedRelease());

    private async void StartCompilation(bool rebuildEngine, ReleaseInfo? downloadRelease)
    {
        if (_isRunning) return;

        ModelsDropdownToggle.IsChecked = false;
        ModelsDropdownToggle.IsEnabled = false;
        SecondaryActionsPanel.Visibility = Visibility.Collapsed;
        ErrorBanner.Visibility = Visibility.Collapsed;
        HeroLogoControl.SuppressGlitch = false;

        _logBuffer.Clear();
        LogTextBox.Clear();
        _completedModels = 0;
        _isCancelling = false;
        _isRunning = true;
        _isFinished = false;
        _activeDownloadedRelease = null;
        _activeRunIsUniversal = false;
        _state = RunState.Running;
        _runStarted = DateTime.UtcNow;
        _targetProgress = 1;
        _displayProgress = 0;
        _stepCap = downloadRelease != null ? 18 : 6;

        var selected = _allModels.Where(m => m.IsSelected).Select(m => m.Id).ToList();
        _totalSelectedModels = selected.Count;

        LiquidBar.IsError = false;
        LiquidBar.IsWarning = false;
        LiquidBar.Value = 0;
        LiquidBar.IsActive = true;
        SetStatusMessage(downloadRelease != null ? $"Downloading {downloadRelease.ShortLabel}..." : "Starting D4R installer...", immediate: true);
        ProgressPercentText.Text = "0%";
        ElapsedText.Text = " · 00:00";

        PrimaryActionButton.Content = "Cancel";
        PrimaryActionButton.Style = (Style)FindResource("CancelButtonStyle");
        PrimaryActionButton.IsEnabled = true;

        RevealElement(ProgressSection, ProgressSlide);
        CompletionCard.Visibility = Visibility.Collapsed;
        CompletionCard.Opacity = 0;

        _tickTimer.Start();

        string scriptPath = _env.InstallScriptPath;
        string folderArg = _env.InstallerRoot;
        bool useUniversal = _env.IsUniversal;
        PackageLayoutKind runLayout = _env.Layout;
        string? targetGameDir = null;
        InstallerEntrypoint? entrypoint = null;

        if (downloadRelease == null && runLayout != PackageLayoutKind.Proxy)
        {
            var localCaps = InstallEnvironment.ReadScriptCapabilities(scriptPath);
            if (localCaps.SupportsUniversal)
                useUniversal = (_selectedInstallMode == InstallMode.Universal) || (runLayout == PackageLayoutKind.Universal);
            else
                useUniversal = false;
        }
        UpdateInstallModeUi();

        if (downloadRelease != null)
        {
            _updateCts?.Dispose();
            _updateCts = new CancellationTokenSource();
            string baseReleasesRoot = InstallerLogger.CanWriteToDir(AppContext.BaseDirectory)
                ? Path.Combine(AppContext.BaseDirectory, "releases")
                : Path.Combine(_env.CacheDir, "releases");
            string releaseWorkDir = Path.Combine(baseReleasesRoot, ReleaseChecker.SanitizeFolderName(downloadRelease.Tag));
            _activeTempUpdateDir = null; // keep downloaded & extracted release beside D4RInstaller.exe so scripts can be run manually

            try
            {
                InstallerLogger.Write("GUI", $"Downloading release {downloadRelease.Tag} ({downloadRelease.AssetName}) into {releaseWorkDir}");
                AppendLog($"> Downloading {downloadRelease.AssetName} ({downloadRelease.SizeMb:F1} MB) -> {releaseWorkDir}");
                string extractedRoot = await ReleaseChecker.DownloadAndExtractAsync(
                    downloadRelease,
                    releaseWorkDir,
                    CustomTokenBox.Password,
                    (msg, pct) => Dispatcher.BeginInvoke(() =>
                    {
                        if (!_isRunning) return;
                        if (pct > _targetProgress) _targetProgress = pct;
                        _stepCap = Math.Max(_stepCap, pct + 2);
                        SetStatusMessage(msg, immediate: false);
                    }),
                    _updateCts.Token);

                entrypoint = InstallerEntrypoint.Discover(extractedRoot, _env.CacheDir);
                _activeDownloadedRelease = downloadRelease;

                // Pure drag-and-drop / unknown release layout without any installer script: finish cleanly without crashing!
                if (entrypoint == null)
                {
                    _lastRunUniversal = false;
                    _lastRunLayout = InstallEnvironment.DetectPackageLayout(extractedRoot);
                    _lastRunGameDir = extractedRoot;
                    _lastRunDropDir = extractedRoot;
                    AppendLog($"> Extracted cleanly to {extractedRoot}. No installer script detected — open the folder to inspect or copy manually.");
                    InstallerLogger.Write("GUI", $"No installer entrypoint found in {extractedRoot}; completing cleanly as extracted package.");
                    _state = RunState.Warning;
                    HandleProcessExit(0);
                    SetStatusMessage("Release extracted — no auto-installer script found. Open folder to use manually.", immediate: true);
                    return;
                }

                scriptPath = entrypoint.ScriptPath;
                folderArg = entrypoint.RootDir;
                runLayout = entrypoint.Kind == InstallerScriptKind.PowerShell
                    ? InstallEnvironment.DetectPackageLayout(folderArg)
                    : PackageLayoutKind.Proxy;
                var extractedCaps = entrypoint.Kind == InstallerScriptKind.PowerShell
                    ? InstallEnvironment.ReadScriptCapabilities(scriptPath)
                    : InstallScriptCapabilities.Empty;
                AppendLog($"> Extracted to {folderArg} (runner: {entrypoint.Kind}, script: {Path.GetFileName(scriptPath)}, layout: {runLayout})");

                if (runLayout == PackageLayoutKind.Proxy && entrypoint.Kind != InstallerScriptKind.Batch)
                {
                    string? pickedGame = PromptForGameFolder(
                        "Select the game folder (next to the game's .exe) for this D4R proxy release",
                        requireOptiScalerIni: false);
                    if (string.IsNullOrEmpty(pickedGame))
                    {
                        CleanupTempUpdate();
                        _isCancelling = true;
                        HandleProcessExit(1);
                        return;
                    }
                    if (File.Exists(Path.Combine(pickedGame, "dxgi.dll")) &&
                        !File.Exists(Path.Combine(pickedGame, "d4r", "package-files.sha256")))
                    {
                        var overwrite = MessageBox.Show(
                            this,
                            $"The selected folder already contains a dxgi.dll that does not look like an earlier D4R proxy install:\n\n{pickedGame}\n\nOverwrite it with this release?",
                            "Confirm proxy install",
                            MessageBoxButton.YesNo,
                            MessageBoxImage.Warning,
                            MessageBoxResult.No);
                        if (overwrite != MessageBoxResult.Yes)
                        {
                            CleanupTempUpdate();
                            _isCancelling = true;
                            HandleProcessExit(1);
                            return;
                        }
                    }
                    SetStatusMessage($"Copying release into {Path.GetFileName(pickedGame.TrimEnd('\\', '/'))}...", immediate: true);
                    AppendLog($"> Copying proxy release into {pickedGame}");
                    string srcDir = folderArg;
                    string relScript = Path.GetRelativePath(srcDir, scriptPath);
                    await Task.Run(() => ReleaseChecker.CopyDirectoryContents(srcDir, pickedGame));
                    scriptPath = Path.Combine(pickedGame, relScript);
                    folderArg = pickedGame;
                    targetGameDir = pickedGame;
                    useUniversal = false;
                    entrypoint = entrypoint with { ScriptPath = scriptPath, RootDir = folderArg };
                }
                else if (extractedCaps.SupportsUniversal && (_selectedInstallMode == InstallMode.Universal || runLayout == PackageLayoutKind.Universal))
                {
                    useUniversal = true;
                }
                else if (runLayout == PackageLayoutKind.ClassicAsi && extractedCaps.SupportsGamePath)
                {
                    string? pickedGame = PromptForGameFolder(
                        "Select the game folder containing OptiScaler.ini for this classic ASI release",
                        requireOptiScalerIni: true);
                    if (string.IsNullOrEmpty(pickedGame))
                    {
                        CleanupTempUpdate();
                        _isCancelling = true;
                        HandleProcessExit(1);
                        return;
                    }
                    targetGameDir = pickedGame;
                    useUniversal = false;
                    AppendLog($"> Classic ASI release: targeting {targetGameDir}");
                }
                else
                {
                    // Never abort just because a layout looks unfamiliar — just hand off to the release's own script.
                    useUniversal = false;
                    AppendLog($"> Delegating directly to {Path.GetFileName(scriptPath)} ({entrypoint.Kind}, layout: {runLayout}).");
                }
            }
            catch (OperationCanceledException)
            {
                CleanupTempUpdate();
                _isCancelling = true;
                HandleProcessExit(1);
                return;
            }
            catch (Exception ex)
            {
                CleanupTempUpdate();
                InstallerLogger.Write("NET-ERR", $"Release download/extract failed: {ex}");
                AppendLog($"ERROR: {ex.Message}");
                HandleProcessExit(1);
                return;
            }
        }
        else if (!useUniversal && runLayout == PackageLayoutKind.ClassicAsi && !_env.HasOptiScalerIni)
        {
            var localCaps = InstallEnvironment.ReadScriptCapabilities(scriptPath);
            if (localCaps.SupportsGamePath)
            {
                string? pickedGame = PromptForGameFolder(
                    "Select the game folder containing OptiScaler.ini to install d4r.asi into",
                    requireOptiScalerIni: true);
                if (string.IsNullOrEmpty(pickedGame))
                {
                    _isCancelling = true;
                    HandleProcessExit(1);
                    return;
                }
                targetGameDir = pickedGame;
            }
        }

        entrypoint ??= InstallerEntrypoint.Discover(folderArg, _env.CacheDir)
                       ?? new InstallerEntrypoint(InstallerScriptKind.PowerShell, scriptPath, folderArg, null);

        _activeRunIsUniversal = useUniversal;

        string cleanFolderArg = folderArg.Length == 3 && folderArg[1] == ':' && (folderArg[2] == '\\' || folderArg[2] == '/')
            ? folderArg
            : folderArg.TrimEnd('\\', '/');

        ProcessStartInfo psi;
        bool writeYesToStdin = false;

        if (entrypoint.Kind == InstallerScriptKind.Python)
        {
            string? pyExe = entrypoint.PythonExe ?? InstallerEntrypoint.FindPythonForPackage(folderArg, _env.CacheDir);
            if (string.IsNullOrEmpty(pyExe) || !File.Exists(pyExe))
            {
                CleanupTempUpdate();
                AppendLog($"ERROR: No Python runtime found to execute {Path.GetFileName(scriptPath)}.");
                HandleProcessExit(1);
                return;
            }
            var pyCaps = PythonScriptCapabilities.Read(scriptPath);
            _lastRunUniversal = false;
            _lastRunLayout = runLayout;
            _lastRunGameDir = folderArg;
            _lastRunDropDir = folderArg;
            _stepCap = Math.Max(_stepCap, 25);

            psi = new ProcessStartInfo
            {
                FileName = pyExe,
                WorkingDirectory = folderArg,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                RedirectStandardInput = true,
                UseShellExecute = false,
                CreateNoWindow = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8
            };
            psi.ArgumentList.Add(scriptPath);
            if (pyCaps.SupportsPackageRoot)
            {
                psi.ArgumentList.Add(pyCaps.PackageRootFlag);
                psi.ArgumentList.Add(cleanFolderArg);
            }
            if (pyCaps.SupportsYes) psi.ArgumentList.Add(pyCaps.YesFlag);
            writeYesToStdin = !pyCaps.SupportsYes;
            psi.Environment["PYTHONNOUSERSITE"] = "1";
            psi.Environment.Remove("PYTHONHOME");
            psi.Environment.Remove("PYTHONPATH");
            psi.Environment.Remove("PYTHONSTARTUP");

            AppendLog($"> {Path.GetFileName(pyExe)} {string.Join(" ", psi.ArgumentList)}");
            InstallerLogger.Write("GUI", $"Launching python runner: {pyExe} {string.Join(" ", psi.ArgumentList)}");
        }
        else if (entrypoint.Kind == InstallerScriptKind.Batch)
        {
            _lastRunUniversal = false;
            _lastRunLayout = runLayout;
            _lastRunGameDir = folderArg;
            _lastRunDropDir = folderArg;
            _stepCap = Math.Max(_stepCap, 30);

            psi = new ProcessStartInfo
            {
                FileName = Path.Combine(Environment.SystemDirectory, "cmd.exe"),
                Arguments = $"/d /c \"\"{scriptPath}\"\"",
                WorkingDirectory = folderArg,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                RedirectStandardInput = true,
                UseShellExecute = false,
                CreateNoWindow = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8
            };
            writeYesToStdin = true;
            AppendLog($"> cmd.exe /d /c \"{scriptPath}\"");
            InstallerLogger.Write("GUI", $"Launching batch runner: {scriptPath}");
        }
        else
        {
            var caps = InstallEnvironment.ReadScriptCapabilities(scriptPath);
            InstallerLogger.Write("CAPS", $"script={scriptPath} yes={caps.SupportsYes}({caps.YesParamName}) folder={caps.SupportsFolder}({caps.FolderParamName}) universal={caps.SupportsUniversal} models={caps.SupportsModels} game={caps.SupportsGamePath} unknown=[{string.Join(",", caps.UnknownParameters)}]");
            if (caps.UnknownParameters.Count > 0)
                AppendLog($"> Note: {Path.GetFileName(scriptPath)} exposes new/unrecognized parameters ({string.Join(", ", caps.UnknownParameters.Select(p => "-" + p))}); delegating safely.");

            bool passUniversal = useUniversal && caps.SupportsUniversal;
            string effectiveGameDir = !string.IsNullOrEmpty(targetGameDir) ? targetGameDir : (runLayout == PackageLayoutKind.Proxy && downloadRelease != null ? folderArg : _env.GameDir);
            _lastRunUniversal = passUniversal;
            _lastRunLayout = runLayout;
            _lastRunGameDir = effectiveGameDir;
            _lastRunDropDir = passUniversal ? Path.Combine(_env.CacheDir, "OptiScaler") : effectiveGameDir;

            if (useUniversal && !caps.SupportsUniversal)
                AppendLog($"WARNING: {Path.GetFileName(scriptPath)} does not support -Universal; running in its default mode.");

            _stepCap = Math.Max(_stepCap, _env.NvidiaCached ? 20 : 8);
            var psArgs = new List<string>();
            if (caps.SupportsYes) psArgs.Add("-" + caps.YesParamName);
            if (caps.SupportsFolder)
            {
                psArgs.Add("-" + caps.FolderParamName);
                psArgs.Add(cleanFolderArg);
            }

            if (!string.IsNullOrEmpty(targetGameDir) && !passUniversal && caps.SupportsGamePath)
            {
                psArgs.Add("-Game");
                psArgs.Add(targetGameDir.Length == 3 && targetGameDir[1] == ':' && (targetGameDir[2] == '\\' || targetGameDir[2] == '/')
                    ? targetGameDir
                    : targetGameDir.TrimEnd('\\', '/'));
            }

            if (passUniversal) psArgs.Add("-Universal");
            if (rebuildEngine && caps.SupportsRebuildEngine) psArgs.Add("-RebuildEngine");
            if ((_isUnsupportedGpu || (selected.Count == 0 && !_isRdna2)) && caps.SupportsNoEngine)
                psArgs.Add("-NoEngine");
            else if (selected.Count > 0 && selected.Count < _allModels.Count && !_isRdna2)
            {
                if (caps.SupportsModels)
                {
                    psArgs.Add("-Models");
                    psArgs.Add(string.Join(",", selected));
                }
                else
                {
                    AppendLog($"WARNING: {Path.GetFileName(scriptPath)} does not support -Models; building all GPU-supported models instead of ({string.Join(",", selected)}).");
                }
            }

            if (FsrRrCheck.IsChecked != true && caps.SupportsNoFsrRr) psArgs.Add("-NoFsrRr");
            if (OptiPatcherRow.Visibility == Visibility.Visible && OptiPatcherCheck.IsChecked != true && caps.SupportsNoOptiPatcher) psArgs.Add("-NoOptiPatcher");
            if (FrameGenRow.Visibility == Visibility.Visible && FrameGenCheck.IsChecked != true && caps.SupportsNoFrameGeneration) psArgs.Add("-NoFrameGeneration");
            writeYesToStdin = !caps.SupportsYes;

            // Wrap via -Command with $ProgressPreference='SilentlyContinue' so Invoke-WebRequest in older/future scripts
            // never stalls burning 100% CPU rendering hidden console progress bars. Leave $ErrorActionPreference untouched
            // so each script keeps its own error-handling semantics.
            static string PsQuote(string s) => "'" + s.Replace("'", "''") + "'";
            string invokedArgs = string.Join(" ", psArgs.Select(a => a.StartsWith('-') ? a : PsQuote(a)));
            string psCommand = $"$ProgressPreference='SilentlyContinue'; & {PsQuote(scriptPath)} {invokedArgs}; if ($LASTEXITCODE -is [int] -and $LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}";

            psi = new ProcessStartInfo
            {
                FileName = Path.Combine(Environment.SystemDirectory, "WindowsPowerShell", "v1.0", "powershell.exe"),
                WorkingDirectory = folderArg,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                RedirectStandardInput = true,
                UseShellExecute = false,
                CreateNoWindow = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8
            };
            psi.ArgumentList.Add("-NoProfile");
            psi.ArgumentList.Add("-ExecutionPolicy");
            psi.ArgumentList.Add("Bypass");
            psi.ArgumentList.Add("-Command");
            psi.ArgumentList.Add(psCommand);

            AppendLog($"> powershell.exe -File {scriptPath} {string.Join(" ", psArgs)}");
            InstallerLogger.Write("GUI", $"Launching PowerShell runner: {scriptPath} {string.Join(" ", psArgs)}");
        }

        psi.Environment["PYTHONUNBUFFERED"] = "1";
        psi.Environment["D4R_INSTALL_CMD"] = "1";

        try
        {
            var proc = new Process { StartInfo = psi };
            proc.OutputDataReceived += (_, ev) =>
            {
                if (ev.Data != null) Dispatcher.BeginInvoke(() => HandleProcessLine(ev.Data, false));
            };
            proc.ErrorDataReceived += (_, ev) =>
            {
                if (ev.Data != null) Dispatcher.BeginInvoke(() => HandleProcessLine(ev.Data, true));
            };

            if (!proc.Start())
                throw new InvalidOperationException($"Failed to start {psi.FileName}.");

            _job.Assign(proc);
            _installerProcess = proc;
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();
            try
            {
                if (writeYesToStdin)
                {
                    proc.StandardInput.WriteLine("Y");
                    proc.StandardInput.WriteLine();
                }
                proc.StandardInput.Close();
            }
            catch { /* non-fatal if child exited immediately */ }

            _ = Task.Run(() =>
            {
                int code = -1;
                try
                {
                    proc.WaitForExit();
                    code = proc.ExitCode;
                }
                catch { /* ignore */ }
                finally
                {
                    if (ReferenceEquals(_installerProcess, proc))
                        _installerProcess = null;
                    try { proc.Dispose(); } catch { /* ignore */ }
                }
                Dispatcher.BeginInvoke(() => HandleProcessExit(code));
            });
        }
        catch (Exception ex)
        {
            CleanupTempUpdate();
            AppendLog($"ERROR: {ex.Message}");
            HandleProcessExit(1);
        }
    }

    private void CleanupTempUpdate()
    {
        if (string.IsNullOrEmpty(_activeTempUpdateDir)) return;
        string dir = _activeTempUpdateDir;
        _activeTempUpdateDir = null;
        try { if (Directory.Exists(dir)) Directory.Delete(dir, true); } catch { /* ignore */ }
    }

    private void CancelCompilation()
    {
        if (!_isRunning) return;
        _isCancelling = true;
        PrimaryActionButton.IsEnabled = false;
        SetStatusMessage("Cancelling and cleaning up...", immediate: true);
        StopInstallerProcess();
    }

    private void StopInstallerProcess()
    {
        _tickTimer.Stop();
        try { _updateCts?.Cancel(); } catch { /* ignore */ }
        _job.TerminateAll();
        try
        {
            if (_installerProcess is { HasExited: false })
                _installerProcess.Kill(entireProcessTree: true);
        }
        catch { /* ignore */ }
        CleanupTempUpdate();
    }

    private void HandleProcessLine(string line, bool isError)
    {
        InstallerLogger.Write(isError ? "PS1-ERR" : "PS1", line);
        AppendLog(isError ? $"[stderr] {line}" : line);

        var update = StageTranslator.Parse(line, _completedModels, Math.Max(1, _totalSelectedModels));
        if (update != null)
        {
            if (update.ActiveModel != null)
                _completedModels++;

            if (update.ProgressFloor is double floor && floor > _targetProgress)
                _targetProgress = Math.Min(99, floor);
            if (update.ProgressCap is double cap)
                _stepCap = Math.Min(99, Math.Max(_targetProgress, cap));
            SetStatusMessage(update.Message, immediate: false);
        }

        if (line.Contains("were not built", StringComparison.OrdinalIgnoreCase))
            _state = RunState.Warning;
    }

    private void HandleProcessExit(int exitCode)
    {
        if (!_isRunning) return;
        _isRunning = false;
        _tickTimer.Stop();
        InstallerLogger.Write("GUI", $"Process exit: code={exitCode} state={_state} cancelling={_isCancelling}");
        LiquidBar.IsActive = false;
        ModelsDropdownToggle.IsEnabled = !_isRdna2;
        UpdateInstallModeUi();

        if (exitCode == 0 && _activeDownloadedRelease != null && _activeRunIsUniversal)
        {
            ReleaseChecker.SaveLocalVersion(_env.CacheDir, _activeDownloadedRelease);
            ReloadEnvironmentAndRefresh();
        }
        else if (exitCode == 0 && _activeDownloadedRelease != null)
        {
            InstallerLogger.Write("GUI", $"Skipping global .d4r-version update for non-Universal install ({_activeDownloadedRelease.Tag}).");
            ReloadEnvironmentAndRefresh();
        }
        else
        {
            ReloadEnvironmentAndRefresh();
        }
        _activeDownloadedRelease = null;
        _activeRunIsUniversal = false;
        CleanupTempUpdate();

        if (_isCancelling)
        {
            _state = RunState.Cancelled;
            _isFinished = false;
            UpdateConsentGate();
            SetStatusMessage("Cancelled cleanly. Nothing left running in the background.", immediate: true);
            return;
        }

        if (exitCode == 0 && _state == RunState.Warning)
        {
            MirrorUniversalDropIfLocal();
            _isFinished = true;
            _targetProgress = _displayProgress = 100;
            LiquidBar.IsWarning = true;
            LiquidBar.Value = 100;
            ProgressPercentText.Text = "100%";
            SetStatusMessage("Finished with a warning — expand details below to review.", immediate: true);
            PrimaryActionButton.Content = "Reinstall";
            PrimaryActionButton.Style = (Style)FindResource("PrimaryCtaStyle");
            SecondaryActionsPanel.Visibility = Visibility.Visible;
            PopulateCompletionCard();
            RevealElement(CompletionCard, CompletionSlide);
            Dispatcher.BeginInvoke(() => MainScrollViewer.ScrollToEnd(), DispatcherPriority.Loaded);
            return;
        }

        if (exitCode == 0)
        {
            MirrorUniversalDropIfLocal();
            _state = RunState.Done;
            _isFinished = true;
            _targetProgress = _displayProgress = 100;
            LiquidBar.Value = 100;
            ProgressPercentText.Text = "100%";
            SetStatusMessage("All done — green math is now speaking Radeon!", immediate: true);
            PrimaryActionButton.Content = "✓ Done";
            PrimaryActionButton.Style = (Style)FindResource("DoneButtonStyle");
            SecondaryActionsPanel.Visibility = Visibility.Visible;
            PopulateCompletionCard();
            RevealElement(CompletionCard, CompletionSlide);
            Dispatcher.BeginInvoke(() => MainScrollViewer.ScrollToEnd(), DispatcherPriority.Loaded);
        }
        else
        {
            _state = RunState.Error;
            _isFinished = false;
            LiquidBar.IsError = true;
            SetStatusMessage("Something went sideways — open details below to see why.", immediate: true);
            UpdateConsentGate();
            LogDrawer.Visibility = Visibility.Visible;
            DetailsToggleButton.Content = "▾ Hide details";
        }
    }

    private string? PromptForGameFolder(string title, bool requireOptiScalerIni)
    {
        var dlg = new Microsoft.Win32.OpenFolderDialog
        {
            Title = title,
            Multiselect = false
        };
        while (dlg.ShowDialog(this) == true)
        {
            string chosen = dlg.FolderName;
            if (!requireOptiScalerIni || File.Exists(Path.Combine(chosen, "OptiScaler.ini")))
                return chosen;
            var retry = MessageBox.Show(
                this,
                $"No OptiScaler.ini was found in:\n\n{chosen}\n\nInstall OptiScaler there first, or choose the folder containing OptiScaler.ini.",
                "OptiScaler.ini not found",
                MessageBoxButton.OKCancel,
                MessageBoxImage.Warning);
            if (retry != MessageBoxResult.OK)
                return null;
        }
        return null;
    }

    private void MirrorUniversalDropIfLocal()
    {
        if (!_lastRunUniversal) return;
        string cacheDrop = Path.Combine(_env.CacheDir, "OptiScaler");
        string localDrop = Path.Combine(AppContext.BaseDirectory, "OptiScaler");
        if (!Directory.Exists(cacheDrop) || !InstallerLogger.CanWriteToDir(AppContext.BaseDirectory)) return;
        try
        {
            string fullCache = Path.GetFullPath(cacheDrop).TrimEnd('\\', '/');
            string fullLocal = Path.GetFullPath(localDrop).TrimEnd('\\', '/');
            if (!string.Equals(fullCache, fullLocal, StringComparison.OrdinalIgnoreCase))
            {
                ReleaseChecker.CopyDirectoryContents(cacheDrop, localDrop);
                _lastRunDropDir = localDrop;
                InstallerLogger.Write("GUI", $"Mirrored Universal OptiScaler drop-in -> {localDrop}");
            }
        }
        catch (Exception ex)
        {
            InstallerLogger.Write("GUI", $"Could not mirror OptiScaler folder beside exe: {ex.Message}");
        }
    }

    private void PopulateCompletionCard()
    {
        string gameName = Path.GetFileName((!string.IsNullOrEmpty(_lastRunGameDir) ? _lastRunGameDir : _env.GameDir).TrimEnd('\\', '/'));
        if (string.IsNullOrEmpty(gameName)) gameName = _lastRunGameDir;

        if (_lastRunUniversal)
        {
            CompletionHeading.Text = "Activate D4R in OptiScaler";
            FolderTreeText.Text = "OptiScaler\\\n└── plugins\\\n    ├── d4r.asi\n    └── d4r.ini";
            FolderCaptionText.Text = "Paste next to your game's .exe (merge with existing OptiScaler\\).";
            Step1Text.Text = "1.  Start the game and press Insert for OptiScaler's menu.";
            CopyFolderButton.Content = "Copy OptiScaler folder";
            OpenFolderButton.Visibility = Visibility.Visible;
            DetectedOptiScalerPanel.Visibility = Visibility.Visible;
            _ = ScanOptiScalerGamesAsync();
        }
        else if (_lastRunLayout == PackageLayoutKind.ClassicAsi)
        {
            CompletionHeading.Text = "Ready to launch";
            FolderTreeText.Text = "OptiScaler\\\n└── plugins\\\n    ├── d4r.asi\n    └── d4r\\";
            FolderCaptionText.Text = $"Installed directly in {gameName}.";
            Step1Text.Text = $"1.  Installed in {gameName} — launch the game and press Insert.";
            CopyFolderButton.Content = "Open game folder";
            OpenFolderButton.Visibility = Visibility.Collapsed;
            DetectedOptiScalerPanel.Visibility = Visibility.Collapsed;
        }
        else
        {
            CompletionHeading.Text = "Ready to launch";
            FolderTreeText.Text = $"{gameName}\\\n├── dxgi.dll (OptiScaler)\n└── d4r\\";
            FolderCaptionText.Text = $"Installed directly in {gameName}.";
            Step1Text.Text = $"1.  Installed in {gameName} — launch the game and press Insert.";
            CopyFolderButton.Content = "Open game folder";
            OpenFolderButton.Visibility = Visibility.Collapsed;
            DetectedOptiScalerPanel.Visibility = Visibility.Collapsed;
        }
    }

    private async Task ScanOptiScalerGamesAsync()
    {
        _optiScanCts?.Cancel();
        _optiScanCts?.Dispose();
        var cts = new CancellationTokenSource();
        _optiScanCts = cts;
        int myGen = ++_optiScanGen;

        string dropDir = !string.IsNullOrEmpty(_lastRunDropDir) ? _lastRunDropDir : _env.OptiScalerDropDir;
        OptiScanStatusText.Text = "Scanning...";
        OptiEmptyText.Visibility = Visibility.Collapsed;
        OptiCopyStatusText.Visibility = Visibility.Collapsed;
        RescanOptiButton.IsEnabled = false;

        var sw = Stopwatch.StartNew();
        IReadOnlyList<DetectedOptiScalerGame> found = [];
        try
        {
            found = await Task.Run(() => OptiScalerScanner.Scan(dropDir, cts.Token), cts.Token);
        }
        catch (OperationCanceledException)
        {
            return;
        }
        catch (Exception ex)
        {
            InstallerLogger.Write("SCAN", $"OptiScaler scan error: {ex.Message}");
        }
        sw.Stop();

        if (myGen != _optiScanGen) return;

        _detectedOptiGames.Clear();
        foreach (var g in found)
            _detectedOptiGames.Add(new DetectedOptiGameVm(g));

        RescanOptiButton.IsEnabled = true;
        OptiScanStatusText.Text = $"{found.Count} found · {sw.Elapsed.TotalSeconds:F1}s";
        OptiEmptyText.Visibility = found.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private void RescanOpti_Click(object sender, RoutedEventArgs e)
    {
        if (!string.IsNullOrEmpty(_demoMode)) return;
        _ = ScanOptiScalerGamesAsync();
    }

    private void CopyPluginToGame_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: DetectedOptiGameVm vm }) return;
        if (!string.IsNullOrEmpty(_demoMode))
        {
            OptiCopyStatusText.Foreground = (Brush)FindResource("StatusOk");
            OptiCopyStatusText.Text = $"✓ Copied d4r.asi and d4r.ini to {vm.DisplayName}!";
            OptiCopyStatusText.Visibility = Visibility.Visible;
            return;
        }

        string dropDir = !string.IsNullOrEmpty(_lastRunDropDir) ? _lastRunDropDir : _env.OptiScalerDropDir;
        var res = OptiScalerScanner.CopyUniversalPluginFiles(dropDir, vm.PluginsDir);
        OptiCopyStatusText.Foreground = res.Success
            ? (Brush)FindResource("StatusOk")
            : (Brush)FindResource("StatusError");
        OptiCopyStatusText.Text = res.Success
            ? $"✓ {vm.DisplayName}: {res.Message}"
            : $"! {vm.DisplayName}: {res.Message}";
        OptiCopyStatusText.Visibility = Visibility.Visible;

        if (res.Success)
        {
            int idx = _detectedOptiGames.IndexOf(vm);
            if (idx >= 0)
            {
                var updated = vm.Game with
                {
                    HasD4rAsi = true,
                    HasD4rIni = true,
                    IsD4rUpToDate = true
                };
                _detectedOptiGames[idx] = new DetectedOptiGameVm(updated);
            }
        }
    }

    private void OpenOptiPluginsDir_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string dir })
            OpenDirectoryInExplorer(dir);
    }

    private void OnProgressTick(object? sender, EventArgs e)
    {
        var elapsed = DateTime.UtcNow - _runStarted;
        ElapsedText.Text = $" · {(int)elapsed.TotalMinutes:00}:{elapsed.Seconds:00}";

        // Gentle calibrated drift inside the active stage cap (never runs ahead of real milestones)
        if (_targetProgress < _stepCap)
            _targetProgress += (_stepCap - _targetProgress) * 0.0065;

        _displayProgress += (_targetProgress - _displayProgress) * 0.14;
        LiquidBar.Value = _displayProgress;
        ProgressPercentText.Text = $"{(int)Math.Round(_displayProgress)}%";
    }

    private void SetStatusMessage(string message, bool immediate)
    {
        if (string.Equals(_lastStatusMessage, message, StringComparison.Ordinal))
            return;
        _lastStatusMessage = message;

        StatusTooltipText.BeginAnimation(OpacityProperty, null);
        StatusTooltipText.Text = message;
        StatusTooltipText.Opacity = 1;
    }

    private void RevealElement(UIElement element, TranslateTransform slide)
    {
        element.Visibility = Visibility.Visible;
        if (_reducedMotion)
        {
            element.Opacity = 1;
            slide.Y = 0;
            return;
        }

        var fade = new DoubleAnimation(0, 1, TimeSpan.FromMilliseconds(280))
        {
            EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut }
        };
        var move = new DoubleAnimation(10, 0, TimeSpan.FromMilliseconds(320))
        {
            EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut }
        };
        element.BeginAnimation(OpacityProperty, fade);
        slide.BeginAnimation(TranslateTransform.YProperty, move);
    }

    private void AppendLog(string line)
    {
        _logBuffer.AppendLine(line);
        LogTextBox.AppendText(line + Environment.NewLine);
        if (LogDrawer.Visibility == Visibility.Visible)
            LogTextBox.ScrollToEnd();
    }

    private void ApplyDemoMode(string mode)
    {
        SetGpuBadge("RDNA4", "RX 9060 XT", "AMD Radeon RX 9060 XT · gfx1200");
        NvidiaCachedBadge.Visibility = Visibility.Visible;
        NvidiaSizeText.Text = " (106.5 MB on disk)";
        FsrRrCachedBadge.Visibility = Visibility.Visible;
        FsrRrSizeText.Text = " (9.1 MB on disk)  ";
        PrimaryActionButton.IsEnabled = true;

        switch (mode)
        {
            case "running":
                ProgressSection.Visibility = Visibility.Visible;
                ProgressSection.Opacity = 1;
                ProgressSlide.Y = 0;
                LiquidBar.Value = 48;
                LiquidBar.IsActive = true;
                StatusTooltipText.Text = "Translating Super Resolution math into Radeon silicon...";
                ProgressPercentText.Text = "48%";
                ElapsedText.Text = " · 01:14";
                PrimaryActionButton.Content = "Cancel";
                PrimaryActionButton.Style = (Style)FindResource("CancelButtonStyle");
                break;

            case "update":
                UpdateRow.Visibility = Visibility.Visible;
                NvidiaCheck.IsChecked = true;
                FsrRrCheck.IsChecked = true;
                OpenReleaseFolderButton.Visibility = Visibility.Visible;
                DeleteReleaseCacheButton.Visibility = Visibility.Visible;
                OpenNvidiaFolderButton.Visibility = Visibility.Visible;
                DeleteNvidiaCacheButton.Visibility = Visibility.Visible;
                OpenFsrRrFolderButton.Visibility = Visibility.Visible;
                DeleteFsrRrCacheButton.Visibility = Visibility.Visible;
                ApplyDemoChannel();
                PrimaryActionButton.Content = "Reinstall v0.2.1";
                SecondaryActionsPanel.Visibility = Visibility.Collapsed;
                break;

            case "firsttime":
                UpdateRow.Visibility = Visibility.Visible;
                NvidiaCachedBadge.Visibility = Visibility.Collapsed;
                OpenNvidiaFolderButton.Visibility = Visibility.Collapsed;
                DeleteNvidiaCacheButton.Visibility = Visibility.Collapsed;
                FsrRrCachedBadge.Visibility = Visibility.Collapsed;
                OpenFsrRrFolderButton.Visibility = Visibility.Collapsed;
                DeleteFsrRrCacheButton.Visibility = Visibility.Collapsed;
                RefreshDependencyManifest();
                NvidiaLabel.Text = $"I agree to download licensed NVIDIA files{_deps.FormatNvidiaDetails()}";
                NvidiaSizeText.Text = " (~1.1 GB)";
                NvidiaSubText.Text = "Required on first download — driver archive is extracted only, never installed.  ";
                FsrRrLabel.Text = $"I agree to download licensed AMD files — FSR Ray Regeneration{_deps.FormatFsrRrDetails()}";
                FsrRrSizeText.Text = " (~9 MB)  ";
                NvidiaCheck.IsChecked = false;
                FsrRrCheck.IsChecked = false;
                ApplyDemoChannel();
                InstalledBadge.Visibility = Visibility.Collapsed;
                UpdateBadge.Background = new SolidColorBrush(Color.FromRgb(0x24, 0x1C, 0x16));
                UpdateBadge.BorderBrush = new SolidColorBrush(Color.FromRgb(0x4A, 0x37, 0x28));
                UpdateBadgeText.Foreground = (Brush)FindResource("StatusWarn");
                UpdateBadgeText.Text = "Online";
                UpdateCheckLabel.Text = "Stable v0.2.1 — ready to download";
                UpdateCheckSize.Text = "  (~126 MB)";
                PrimaryActionButton.Content = "Install v0.2.1";
                UpdateConsentGate();
                break;

            case "custom":
                ChannelCustomRadio.IsChecked = true;
                CustomSourceBox.Text = "owner/d4r-fork";
                UpdateRow.Visibility = Visibility.Visible;
                ApplyDemoChannel();
                PrimaryActionButton.Content = "Compile";
                break;

            case "done":
                UpdateRow.Visibility = Visibility.Visible;
                ApplyDemoChannel();
                ProgressSection.Visibility = Visibility.Visible;
                ProgressSection.Opacity = 1;
                ProgressSlide.Y = 0;
                LiquidBar.Value = 100;
                LiquidBar.IsActive = false;
                StatusTooltipText.Text = "All done — green math is now speaking Radeon!";
                ProgressPercentText.Text = "100%";
                ElapsedText.Text = " · 02:38";
                PrimaryActionButton.Content = "✓ Done";
                PrimaryActionButton.Style = (Style)FindResource("DoneButtonStyle");
                SecondaryActionsPanel.Visibility = Visibility.Visible;
                CompletionCard.Visibility = Visibility.Visible;
                CompletionCard.Opacity = 1;
                CompletionSlide.Y = 0;
                DetectedOptiScalerPanel.Visibility = Visibility.Visible;
                _detectedOptiGames.Clear();
                _detectedOptiGames.Add(new DetectedOptiGameVm(new DetectedOptiScalerGame(
                    @"D:\SteamLibrary\steamapps\common\Cyberpunk 2077\bin\x64",
                    "Cyberpunk 2077", "Steam",
                    @"D:\SteamLibrary\steamapps\common\Cyberpunk 2077\bin\x64\dxgi.dll",
                    @"D:\SteamLibrary\steamapps\common\Cyberpunk 2077\bin\x64\OptiScaler\plugins",
                    "v10.0-nightly", false, false, false)));
                _detectedOptiGames.Add(new DetectedOptiGameVm(new DetectedOptiScalerGame(
                    @"E:\Epic Games\AlanWake2",
                    "Alan Wake 2", "Epic",
                    @"E:\Epic Games\AlanWake2\winmm.dll",
                    @"E:\Epic Games\AlanWake2\OptiScaler\plugins",
                    "v10.0-nightly", true, true, true)));
                _detectedOptiGames.Add(new DetectedOptiGameVm(new DetectedOptiScalerGame(
                    @"F:\Games\Witcher 3\bin\x64_dx12",
                    "Witcher 3", "F:",
                    @"F:\Games\Witcher 3\bin\x64_dx12\dxgi.dll",
                    @"F:\Games\Witcher 3\bin\x64_dx12\OptiScaler\plugins",
                    "v10.0-nightly", true, true, false)));
                OptiScanStatusText.Text = "3 found · 0.3s";
                Dispatcher.BeginInvoke(() => MainScrollViewer.ScrollToEnd(), DispatcherPriority.Loaded);
                break;

            case "warn":
                ProgressSection.Visibility = Visibility.Visible;
                ProgressSection.Opacity = 1;
                ProgressSlide.Y = 0;
                LiquidBar.IsWarning = true;
                LiquidBar.Value = 100;
                StatusTooltipText.Text = "Finished with a warning — expand details below to review.";
                ProgressPercentText.Text = "100%";
                ElapsedText.Text = " · 02:51";
                SecondaryActionsPanel.Visibility = Visibility.Visible;
                CompletionCard.Visibility = Visibility.Visible;
                CompletionCard.Opacity = 1;
                CompletionSlide.Y = 0;
                break;

            case "dropdown":
                ModelsDropdownToggle.IsChecked = true;
                break;

            case "dforr":
                HeroLogoControl.ShowDForRSnapshot();
                break;

            case "colorswap":
                HeroLogoControl.ShowColorSwapSnapshot();
                break;

            case "pacradeon":
                HeroLogoControl.ShowPacRadeonSnapshot(1.45);
                break;

            case "pacradeon-hold":
                HeroLogoControl.ShowPacRadeonSnapshot(4.80);
                break;

            case "pacradeon-eject":
                HeroLogoControl.ShowPacRadeonSnapshot(6.70);
                break;

            case "glitch":
                HeroLogoControl.ShowGlitchSnapshot();
                ProgressSection.Visibility = Visibility.Visible;
                ProgressSection.Opacity = 1;
                ProgressSlide.Y = 0;
                LiquidBar.Value = 72;
                LiquidBar.IsActive = true;
                StatusTooltipText.Text = "Forging native D3D12 shaders (k-ldr)...";
                ProgressPercentText.Text = "72%";
                ElapsedText.Text = " · 01:58";
                PrimaryActionButton.Content = "Cancel";
                PrimaryActionButton.Style = (Style)FindResource("CancelButtonStyle");
                break;
        }
    }

    private async Task CaptureAfterDelayAsync(string outputPath)
    {
        await Task.Delay(350);
        try
        {
            UpdateLayout();
            double dpiX = 1.0, dpiY = 1.0;
            var src = PresentationSource.FromVisual(this);
            if (src?.CompositionTarget != null)
            {
                dpiX = src.CompositionTarget.TransformToDevice.M11;
                dpiY = src.CompositionTarget.TransformToDevice.M22;
            }
            int pxW = Math.Max(1, (int)Math.Round(ActualWidth * dpiX));
            int pxH = Math.Max(1, (int)Math.Round(ActualHeight * dpiY));
            var rtb = new RenderTargetBitmap(pxW, pxH, 96 * dpiX, 96 * dpiY, PixelFormats.Pbgra32);
            rtb.Render(this);

            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outputPath))!);
            var encoder = new PngBitmapEncoder();
            encoder.Frames.Add(BitmapFrame.Create(rtb));
            using var fs = File.Create(outputPath);
            encoder.Save(fs);
        }
        catch { /* ignore */ }
        finally
        {
            _allowClose = true;
            Close();
        }
    }
}
