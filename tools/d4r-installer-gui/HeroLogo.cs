using System.Diagnostics;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Effects;
using System.Windows.Shapes;
using System.Windows.Threading;

namespace D4RInstaller;

/// <summary>
/// Hero D4R logo using custom geometric vector glyphs inspired by:
///  - D (#76B900): NVIDIA DLSS / Handel-Gothic-style bold geometric rounded D
///  - 4 (#F4F0F0): clean monolithic geometric 4 bridge
///  - R (#ED1C24): AMD Radeon / FSR 2020+ geometric R with chamfered outer corners, squared counter & angled leg
///
/// Six mutually exclusive effects (never overlap — if one is active, any other trigger is discarded):
///  - Every 30 s, 50% chance to animate; if yes, 1/5 equal chance among:
///      1. Cyberpunk glitch -> "DLSS FOR RADEON" (~3.2–4.8 s)
///      2. Realistic neon glass D fails (ballast flicker, arc flash, falling sparks/shards), replaced by a fresh D (~4.0–5.0 s)
///      3. Stretch D & R apart and replace 4 with FOR -> "D FOR R" (4.5 s)
///      4. Smooth D <-> R color swap (holds swapped 3–7 s, then swaps back)
///      5. Cartoonish R eats D, then chases and eats fleeing 4 (~6.0 s)
///  - Every 60 s, 50% chance:
///      6. Ambient neon sign flicker (independent D/4/R tube buzz & glow, ~1.8–3.2 s)
/// Clicking the logo picks uniformly at random among ALL 6 effects.
/// </summary>
public sealed class HeroLogo : Grid
{
    private readonly Viewbox _d4rBox;
    private readonly Viewbox _d4rGhostGreenBox;
    private readonly Viewbox _d4rGhostRedBox;
    private readonly Canvas _lockupCanvas;
    private readonly Path _pathD;
    private readonly Path _pathDCrack;
    private readonly Path _path4;
    private readonly Path _pathR;
    private readonly Canvas _rGroup;
    private readonly TextBlock _forText;

    private readonly ScaleTransform _dScale = new(1, 1);
    private readonly TranslateTransform _dMove = new();
    private readonly RotateTransform _dRotate = new();
    private readonly TransformGroup _dTransform = new();
    private readonly ScaleTransform _rScale = new(1, 1);
    private readonly RotateTransform _rRotate = new();
    private readonly TranslateTransform _rMove = new();
    private readonly TransformGroup _rTransform = new();
    private readonly ScaleTransform _fourScale = new(1, 1);
    private readonly RotateTransform _fourRotate = new();
    private readonly TranslateTransform _fourMove = new();
    private readonly TransformGroup _fourTransform = new();
    private readonly ScaleTransform _forScale = new(0.85, 0.85);
    private readonly Ellipse _pacEye;
    private readonly Ellipse _pacPupil;
    private readonly ScaleTransform _pacEyeScale = new(1, 1);
    private readonly TranslateTransform _pacPupilMove = new();
    private double _swapHoldSec = 5.0;
    private bool _chompD;
    private bool _chomp4;
    private bool _ejectD;
    private bool _eject4;
    private bool _hiccupDone;

    private readonly DropShadowEffect _glowD;
    private readonly DropShadowEffect _glow4;
    private readonly DropShadowEffect _glowR;

    private readonly TextBlock _expandedText;
    private readonly TextBlock _expandedGhostGreen;
    private readonly TextBlock _expandedGhostRed;
    private readonly Canvas _sliceLayer;
    private readonly Canvas _sparkLayer;
    private readonly Rectangle _scanlineBar;
    private readonly Ellipse _greenGlow;
    private readonly Ellipse _redGlow;

    private readonly DispatcherTimer _primaryCadenceTimer;
    private readonly DispatcherTimer _neonCadenceTimer;
    private readonly DispatcherTimer _animTimer;
    private readonly Random _rng = new();

    private struct SparkParticle
    {
        public UIElement Shape;
        public double X, Y, Vx, Vy, Life, MaxLife, Angle, Spin;
        public bool IsShard;
    }
    private readonly List<SparkParticle> _particles = [];
    private bool _burstSpawned;
    private double _lastTickSec;

    private enum ActiveEffect { None, Glitch, Neon, BrokenD, DForR, ColorSwap, PacRadeon }
    private ActiveEffect _activeEffect = ActiveEffect.None;
    private long _effectStartTicks;
    private double _effectDurationMs = 4000;
    private bool _reducedMotion;
    private bool _suppressEffects;

    private static readonly SolidColorBrush GreenBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x76, 0xB9, 0x00)));
    private static readonly SolidColorBrush GreenCoreBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xD4, 0xFF, 0x80)));
    private static readonly SolidColorBrush GreenDeadBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x28, 0x36, 0x16)));
    private static readonly SolidColorBrush NeutralBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xF4, 0xF0, 0xF0)));
    private static readonly SolidColorBrush RedBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xED, 0x1C, 0x24)));
    private static readonly SolidColorBrush GhostGreenBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x66, 0x76, 0xB9, 0x00)));
    private static readonly SolidColorBrush GhostRedBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x66, 0xED, 0x1C, 0x24)));
    private static readonly SolidColorBrush ArcWhiteBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xF4, 0xFF, 0xDC)));

    private static readonly FontFamily DlssFont = new("Bahnschrift SemiBold, Arial Black, Segoe UI Variable Display, Segoe UI");
    private static readonly FontFamily BridgeFont = new("Segoe UI Variable Display, Segoe UI, Inter, sans-serif");
    private static readonly FontFamily RadeonFont = new("Bahnschrift, Eurostile, Segoe UI Variable Display, Segoe UI");

    private static readonly Geometry GlyphD = FreezeGeometry(
        "M 0,0 L 42,0 C 73,0 87,16 87,50 C 87,84 73,100 42,100 L 0,100 Z " +
        "M 23,20 L 23,80 L 40,80 C 57,80 63,70 63,50 C 63,30 57,20 40,20 Z");

    // Inner neon tube centerline path for realistic glass-tube highlight
    private static readonly Geometry GlyphDTube = FreezeGeometry(
        "M 11.5,10 L 41,10 C 65,10 75,22 75,50 C 75,78 65,90 41,90 L 11.5,90 Z", evenOdd: false);

    private static readonly Geometry Glyph4 = FreezeGeometry(
        "M 47,0 L 70,0 L 70,58 L 83,58 L 83,76 L 70,76 L 70,100 L 48,100 L 48,76 L 0,76 L 0,58 Z " +
        "M 23,58 L 48,58 L 48,25 Z");

    private static readonly Geometry GlyphR = FreezeGeometry(
        "M 0,0 L 66,0 L 84,18 L 84,48 L 69,62 L 88,100 L 62,100 L 44,63 L 23,63 L 23,100 L 0,100 Z " +
        "M 23,20 L 23,44 L 54,44 L 61,37 L 61,27 L 54,20 Z");

    public bool ReducedMotion
    {
        get => _reducedMotion;
        set
        {
            _reducedMotion = value;
            if (value)
            {
                _primaryCadenceTimer.Stop();
                _neonCadenceTimer.Stop();
                EndEffect();
            }
            else if (IsLoaded)
            {
                if (!_primaryCadenceTimer.IsEnabled) _primaryCadenceTimer.Start();
                if (!_neonCadenceTimer.IsEnabled) _neonCadenceTimer.Start();
            }
        }
    }

    public bool SuppressGlitch
    {
        get => _suppressEffects;
        set
        {
            _suppressEffects = value;
            if (value && _activeEffect != ActiveEffect.None)
                EndEffect();
        }
    }

    public HeroLogo()
    {
        ClipToBounds = false;
        Cursor = Cursors.Hand;
        Background = Brushes.Transparent;
        Height = 108;
        ToolTip = null;

        _greenGlow = new Ellipse
        {
            Width = 180, Height = 100, IsHitTestVisible = false,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(-118, 0, 0, 0),
            Opacity = 1.0,
            RenderTransform = new TranslateTransform(),
            Fill = new RadialGradientBrush(
                Color.FromArgb(0x1E, 0x76, 0xB9, 0x00),
                Color.FromArgb(0x00, 0x76, 0xB9, 0x00))
        };
        _redGlow = new Ellipse
        {
            Width = 180, Height = 100, IsHitTestVisible = false,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(118, 0, 0, 0),
            Opacity = 1.0,
            RenderTransform = new TranslateTransform(),
            Fill = new RadialGradientBrush(
                Color.FromArgb(0x24, 0xED, 0x1C, 0x24),
                Color.FromArgb(0x00, 0xED, 0x1C, 0x24))
        };
        Children.Add(_greenGlow);
        Children.Add(_redGlow);

        _d4rGhostGreenBox = BuildD4RLockup(GhostGreenBrush, GhostGreenBrush, GhostGreenBrush, out _, out _, out _, out _);
        _d4rGhostGreenBox.Opacity = 0;
        _d4rGhostGreenBox.RenderTransform = new TranslateTransform();

        _d4rGhostRedBox = BuildD4RLockup(GhostRedBrush, GhostRedBrush, GhostRedBrush, out _, out _, out _, out _);
        _d4rGhostRedBox.Opacity = 0;
        _d4rGhostRedBox.RenderTransform = new TranslateTransform();

        _d4rBox = BuildD4RLockup(GreenBrush, NeutralBrush, RedBrush, out _lockupCanvas, out _pathD, out _path4, out _pathR);
        _d4rBox.RenderTransform = new TranslateTransform();

        // Neon tube inner filament highlight attached to the exact same transform as D
        _pathDCrack = new Path
        {
            Data = GlyphDTube,
            Stroke = GreenCoreBrush,
            StrokeThickness = 3.2,
            StrokeStartLineCap = PenLineCap.Round,
            StrokeEndLineCap = PenLineCap.Round,
            Fill = Brushes.Transparent,
            Opacity = 0,
            IsHitTestVisible = false
        };
        Canvas.SetLeft(_pathDCrack, 0);
        Canvas.SetTop(_pathDCrack, 0);
        _lockupCanvas.Children.Add(_pathDCrack);

        _dTransform.Children.Add(_dScale);
        _dTransform.Children.Add(_dRotate);
        _dTransform.Children.Add(_dMove);
        _dScale.CenterX = 43.5;
        _dScale.CenterY = 50;
        _dRotate.CenterX = 43.5;
        _dRotate.CenterY = 50;
        _pathD.RenderTransform = _dTransform;
        _pathDCrack.RenderTransform = _dTransform;

        _rTransform.Children.Add(_rScale);
        _rTransform.Children.Add(_rRotate);
        _rTransform.Children.Add(_rMove);
        _rScale.CenterX = 44;
        _rScale.CenterY = 50;
        _rRotate.CenterX = 44;
        _rRotate.CenterY = 50;

        // Wrap R + Pac-mouth + cartoon eye in a local Canvas positioned at R's origin (199, 0)
        // so the mouth wedge and eye stay 100% locked to R when moving, bouncing, rotating, or flipping.
        _lockupCanvas.Children.Remove(_pathR);
        _rGroup = new Canvas
        {
            Width = 88,
            Height = 100,
            IsHitTestVisible = false,
            RenderTransform = _rTransform
        };
        Canvas.SetLeft(_rGroup, 199);
        Canvas.SetTop(_rGroup, 0);
        Canvas.SetLeft(_pathR, 0);
        Canvas.SetTop(_pathR, 0);
        _rGroup.Children.Add(_pathR);

        // Cartoon eye + pupil inside a shared group so blinking/squinting scales both together around the exact eye center
        var pacEyeGroup = new Canvas
        {
            Width = 22,
            Height = 22,
            IsHitTestVisible = false,
            RenderTransform = _pacEyeScale
        };
        _pacEyeScale.CenterX = 11;
        _pacEyeScale.CenterY = 11;
        Canvas.SetLeft(pacEyeGroup, 34);
        Canvas.SetTop(pacEyeGroup, 10);

        _pacEye = new Ellipse
        {
            Width = 22, Height = 22,
            Fill = NeutralBrush,
            Stroke = Freeze(new SolidColorBrush(Color.FromRgb(0x12, 0x12, 0x14))),
            StrokeThickness = 2.0,
            Opacity = 0,
            IsHitTestVisible = false
        };
        pacEyeGroup.Children.Add(_pacEye);

        _pacPupil = new Ellipse
        {
            Width = 10, Height = 10,
            Fill = Freeze(new SolidColorBrush(Color.FromRgb(0x12, 0x12, 0x14))),
            Opacity = 0,
            IsHitTestVisible = false,
            RenderTransform = _pacPupilMove
        };
        Canvas.SetLeft(_pacPupil, 3);
        Canvas.SetTop(_pacPupil, 6);
        pacEyeGroup.Children.Add(_pacPupil);

        _rGroup.Children.Add(pacEyeGroup);

        _lockupCanvas.Children.Add(_rGroup);

        _fourTransform.Children.Add(_fourScale);
        _fourTransform.Children.Add(_fourRotate);
        _fourTransform.Children.Add(_fourMove);
        _fourScale.CenterX = 41.5;
        _fourScale.CenterY = 50;
        _fourRotate.CenterX = 41.5;
        _fourRotate.CenterY = 50;
        _path4.RenderTransform = _fourTransform;

        // "FOR" label centered in the lockup canvas for the D-FOR-R stretch animation
        _forText = new TextBlock
        {
            Text = "FOR",
            Width = 170,
            TextAlignment = TextAlignment.Center,
            FontFamily = BridgeFont,
            FontSize = 62,
            FontWeight = FontWeights.ExtraBold,
            Foreground = NeutralBrush,
            Opacity = 0,
            IsHitTestVisible = false,
            RenderTransformOrigin = new Point(0.5, 0.5),
            RenderTransform = _forScale
        };
        Canvas.SetLeft(_forText, 58.5);
        Canvas.SetTop(_forText, 11);
        _lockupCanvas.Children.Add(_forText);

        _glowD = new DropShadowEffect { Color = Color.FromRgb(0x76, 0xB9, 0x00), ShadowDepth = 0, BlurRadius = 26, Opacity = 0 };
        _glow4 = new DropShadowEffect { Color = Color.FromRgb(0xF5, 0xF7, 0xFA), ShadowDepth = 0, BlurRadius = 20, Opacity = 0 };
        _glowR = new DropShadowEffect { Color = Color.FromRgb(0xED, 0x1C, 0x24), ShadowDepth = 0, BlurRadius = 26, Opacity = 0 };
        _pathD.Effect = _glowD;
        _path4.Effect = _glow4;
        _pathR.Effect = _glowR;

        Children.Add(_d4rGhostGreenBox);
        Children.Add(_d4rGhostRedBox);
        Children.Add(_d4rBox);

        _expandedGhostGreen = BuildExpandedText(GhostGreenBrush, GhostGreenBrush, GhostGreenBrush);
        _expandedGhostGreen.Opacity = 0;
        _expandedGhostGreen.RenderTransform = new TranslateTransform();

        _expandedGhostRed = BuildExpandedText(GhostRedBrush, GhostRedBrush, GhostRedBrush);
        _expandedGhostRed.Opacity = 0;
        _expandedGhostRed.RenderTransform = new TranslateTransform();

        _expandedText = BuildExpandedText(GreenBrush, NeutralBrush, RedBrush);
        _expandedText.Opacity = 0;
        _expandedText.RenderTransform = new TranslateTransform();

        Children.Add(_expandedGhostGreen);
        Children.Add(_expandedGhostRed);
        Children.Add(_expandedText);

        _sliceLayer = new Canvas { IsHitTestVisible = false, Opacity = 0 };
        _sparkLayer = new Canvas { IsHitTestVisible = false, Opacity = 0 };
        Children.Add(_sliceLayer);
        Children.Add(_sparkLayer);

        _scanlineBar = new Rectangle
        {
            Height = 2,
            Fill = Freeze(new SolidColorBrush(Color.FromArgb(0x28, 0xF5, 0xF7, 0xFA))),
            VerticalAlignment = VerticalAlignment.Top,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            IsHitTestVisible = false,
            Opacity = 0,
            RenderTransform = new TranslateTransform()
        };
        Children.Add(_scanlineBar);

        // Primary 30 s cadence: 50% chance to animate; if yes, equal 1/5 chance among Glitch, BrokenD, DFORR, ColorSwap, PacRadeon
        _primaryCadenceTimer = new DispatcherTimer(DispatcherPriority.Background) { Interval = TimeSpan.FromSeconds(30) };
        _primaryCadenceTimer.Tick += (_, _) =>
        {
            if (_reducedMotion || _suppressEffects || _activeEffect != ActiveEffect.None) return;
            if (_rng.NextDouble() < 0.5)
            {
                switch (_rng.Next(5))
                {
                    case 0: TriggerGlitch(); break;
                    case 1: TriggerBrokenD(); break;
                    case 2: TriggerDForR(); break;
                    case 3: TriggerColorSwap(); break;
                    default: TriggerPacRadeon(); break;
                }
            }
        };

        // Secondary 60 s cadence: 50% chance for ambient Neon sign flicker
        _neonCadenceTimer = new DispatcherTimer(DispatcherPriority.Background) { Interval = TimeSpan.FromSeconds(60) };
        _neonCadenceTimer.Tick += (_, _) =>
        {
            if (!_reducedMotion && !_suppressEffects && _activeEffect == ActiveEffect.None && _rng.NextDouble() < 0.5)
                TriggerNeonFlicker();
        };

        // Use Normal priority so animation ticks never starve or stall under WPF layout/render load
        _animTimer = new DispatcherTimer(DispatcherPriority.Normal) { Interval = TimeSpan.FromMilliseconds(24) };
        _animTimer.Tick += OnEffectTick;

        Loaded += (_, _) =>
        {
            if (!_reducedMotion)
            {
                if (!_primaryCadenceTimer.IsEnabled) _primaryCadenceTimer.Start();
                if (!_neonCadenceTimer.IsEnabled) _neonCadenceTimer.Start();
            }
        };
        Unloaded += (_, _) =>
        {
            _primaryCadenceTimer.Stop();
            _neonCadenceTimer.Stop();
            _animTimer.Stop();
        };

        // Click logo: uniform random pick among all 6 effects
        MouseLeftButtonUp += (_, _) =>
        {
            if (_reducedMotion || _suppressEffects || _activeEffect != ActiveEffect.None) return;
            switch (_rng.Next(6))
            {
                case 0: TriggerGlitch(); break;
                case 1: TriggerNeonFlicker(); break;
                case 2: TriggerBrokenD(); break;
                case 3: TriggerDForR(); break;
                case 4: TriggerColorSwap(); break;
                default: TriggerPacRadeon(); break;
            }
        };
    }

    public void SetWindowWidth(double windowWidth)
    {
        double heroHeight = Math.Clamp(windowWidth * 0.068, 54, 84);
        double expandedSize = Math.Clamp(heroHeight * 0.58, 30, 48);
        Height = Math.Clamp(heroHeight * 1.40, 84, 122);

        _d4rBox.Height = heroHeight;
        _d4rGhostGreenBox.Height = heroHeight;
        _d4rGhostRedBox.Height = heroHeight;

        _expandedText.FontSize = expandedSize;
        _expandedGhostGreen.FontSize = expandedSize;
        _expandedGhostRed.FontSize = expandedSize;

        _greenGlow.Margin = new Thickness(-heroHeight * 1.45, 0, 0, 0);
        _redGlow.Margin = new Thickness(heroHeight * 1.45, 0, 0, 0);
    }

    private void BeginEffect(ActiveEffect effect, double durationMs)
    {
        if (_activeEffect != ActiveEffect.None) return;
        _activeEffect = effect;
        _effectStartTicks = Stopwatch.GetTimestamp();
        _lastTickSec = 0;
        _effectDurationMs = durationMs;
        _burstSpawned = false;
        ClearParticles();
        if (!_animTimer.IsEnabled) _animTimer.Start();
        OnEffectTick(null, EventArgs.Empty);
    }

    public void TriggerGlitch(double? fixedDurationMs = null) =>
        BeginEffect(ActiveEffect.Glitch, fixedDurationMs ?? _rng.Next(3200, 4801));

    public void TriggerNeonFlicker(double? fixedDurationMs = null) =>
        BeginEffect(ActiveEffect.Neon, fixedDurationMs ?? _rng.Next(1800, 3201));

    public void TriggerBrokenD(double? fixedDurationMs = null) =>
        BeginEffect(ActiveEffect.BrokenD, fixedDurationMs ?? _rng.Next(4000, 4901));

    public void TriggerDForR(double? fixedDurationMs = null) =>
        BeginEffect(ActiveEffect.DForR, fixedDurationMs ?? 4500);

    public void TriggerColorSwap(double? fixedHoldSeconds = null)
    {
        if (_activeEffect != ActiveEffect.None) return;
        _swapHoldSec = fixedHoldSeconds ?? (3.0 + _rng.NextDouble() * 4.0); // 3 to 7 seconds swapped hold
        double totalMs = (0.75 + _swapHoldSec + 0.75) * 1000.0;
        BeginEffect(ActiveEffect.ColorSwap, totalMs);
    }

    public void TriggerPacRadeon(double? fixedDurationMs = null)
    {
        if (_activeEffect != ActiveEffect.None) return;
        _chompD = false;
        _chomp4 = false;
        _ejectD = false;
        _eject4 = false;
        _hiccupDone = false;
        BeginEffect(ActiveEffect.PacRadeon, fixedDurationMs ?? 7600);
    }

    public void ShowColorSwapSnapshot()
    {
        _primaryCadenceTimer.Stop();
        _neonCadenceTimer.Stop();
        _animTimer.Stop();
        _pathD.Fill = RedBrush;
        _pathR.Fill = GreenBrush;
        _glowD.Opacity = 0;
        _glowR.Opacity = 0;
        _greenGlow.Opacity = 0;
        _redGlow.Opacity = 0;
        ((TranslateTransform)_greenGlow.RenderTransform).X = 0;
        ((TranslateTransform)_redGlow.RenderTransform).X = 0;
    }

    public void ShowPacRadeonSnapshot(double? sec = null)
    {
        _primaryCadenceTimer.Stop();
        _neonCadenceTimer.Stop();
        _animTimer.Stop();
        _chompD = true;
        _chomp4 = true;
        _ejectD = true;
        _eject4 = true;
        _hiccupDone = true;
        TickPacRadeon(sec ?? 1.45, 0.0);
    }

    public void ShowGlitchSnapshot()
    {
        _primaryCadenceTimer.Stop();
        _neonCadenceTimer.Stop();
        _animTimer.Stop();
        _d4rBox.Opacity = 0.0;
        _expandedText.Opacity = 1.0;
        _expandedGhostGreen.Opacity = 0.55;
        ((TranslateTransform)_expandedGhostGreen.RenderTransform).X = -4.5;
        _expandedGhostRed.Opacity = 0.55;
        ((TranslateTransform)_expandedGhostRed.RenderTransform).X = 4.5;
        _scanlineBar.Opacity = 0.55;
        ((TranslateTransform)_scanlineBar.RenderTransform).Y = Height * 0.44;
        DrawSlices(3);
    }

    public void ShowDForRSnapshot()
    {
        _primaryCadenceTimer.Stop();
        _neonCadenceTimer.Stop();
        _animTimer.Stop();
        _dMove.X = -28;
        _rMove.X = 28;
        _path4.Opacity = 0;
        _forText.Opacity = 1;
        _forScale.ScaleX = 1;
        _forScale.ScaleY = 1;
        ((TranslateTransform)_greenGlow.RenderTransform).X = -18;
        ((TranslateTransform)_redGlow.RenderTransform).X = 18;
    }

    private void OnEffectTick(object? sender, EventArgs e)
    {
        if (_activeEffect == ActiveEffect.None)
        {
            _animTimer.Stop();
            return;
        }

        double elapsedSec = (Stopwatch.GetTimestamp() - _effectStartTicks) / (double)Stopwatch.Frequency;
        double dt = Math.Clamp(elapsedSec - _lastTickSec, 0.0, 0.08);
        _lastTickSec = elapsedSec;
        double t = (elapsedSec * 1000.0) / _effectDurationMs;

        if (t >= 1.0)
        {
            EndEffect();
            return;
        }

        switch (_activeEffect)
        {
            case ActiveEffect.Glitch: TickGlitch(t); break;
            case ActiveEffect.Neon: TickNeon(t); break;
            case ActiveEffect.BrokenD: TickBrokenD(t, dt); break;
            case ActiveEffect.DForR: TickDForR(t); break;
            case ActiveEffect.ColorSwap: TickColorSwap(elapsedSec); break;
            case ActiveEffect.PacRadeon: TickPacRadeon(elapsedSec, dt); break;
        }
    }

    private void TickColorSwap(double elapsedSec)
    {
        const double fadeSec = 0.75;
        double swapFrac;
        if (elapsedSec < fadeSec)
        {
            double p = elapsedSec / fadeSec;
            swapFrac = p * p * (3.0 - 2.0 * p);
        }
        else if (elapsedSec < fadeSec + _swapHoldSec)
        {
            swapFrac = 1.0;
        }
        else
        {
            double p = Math.Clamp((elapsedSec - fadeSec - _swapHoldSec) / fadeSec, 0.0, 1.0);
            swapFrac = 1.0 - p * p * (3.0 - 2.0 * p);
        }

        Color green = Color.FromRgb(0x76, 0xB9, 0x00);
        Color red = Color.FromRgb(0xED, 0x1C, 0x24);
        Color dCol = LerpColor(green, red, swapFrac);
        Color rCol = LerpColor(red, green, swapFrac);

        _pathD.Fill = new SolidColorBrush(dCol);
        _pathR.Fill = new SolidColorBrush(rCol);

        // No left/right ambient or drop-shadow glow during color swap
        _glowD.Opacity = 0;
        _glowR.Opacity = 0;
        double ambientFade = Math.Clamp(1.0 - swapFrac * 1.35, 0.0, 1.0);
        _greenGlow.Opacity = ambientFade;
        _redGlow.Opacity = ambientFade;
        ((TranslateTransform)_greenGlow.RenderTransform).X = 0;
        ((TranslateTransform)_redGlow.RenderTransform).X = 0;
    }

    private static Color LerpColor(Color a, Color b, double t) => Color.FromRgb(
        (byte)Math.Round(a.R + (b.R - a.R) * t),
        (byte)Math.Round(a.G + (b.G - a.G) * t),
        (byte)Math.Round(a.B + (b.B - a.B) * t));

    private void UpdatePacMouth(double halfAngleDeg)
    {
        if (halfAngleDeg <= 0.5)
        {
            _pathR.Data = GlyphR;
            return;
        }
        double rad = Math.Clamp(halfAngleDeg, 0, 44) * Math.PI / 180.0;
        double cx = 56.0, cy = 54.0;
        double reach = cx + 18.0;
        double dy = Math.Tan(rad) * reach;
        var fig = new PathFigure { StartPoint = new Point(cx, cy), IsClosed = true };
        fig.Segments.Add(new LineSegment(new Point(-18, cy - dy), true));
        fig.Segments.Add(new LineSegment(new Point(-18, cy + dy), true));
        var wedge = new PathGeometry([fig]);
        _pathR.Data = new CombinedGeometry(GeometryCombineMode.Exclude, GlyphR, wedge);
    }

    private void SpawnCrumbs(double canvasX, double canvasY, Color color, int count)
    {
        double w = ActualWidth > 0 ? ActualWidth : 480;
        double scale = _d4rBox.Height / 100.0;
        double left = (w - 287 * scale) * 0.5 + canvasX * scale;
        double top = (Height - _d4rBox.Height) * 0.5 + canvasY * scale;
        _sparkLayer.Opacity = 1;
        for (int i = 0; i < count; i++)
        {
            double ang = _rng.NextDouble() * Math.PI * 2.0;
            double spd = 35 + _rng.NextDouble() * 85;
            var rect = new Rectangle
            {
                Width = 4 + _rng.NextDouble() * 4,
                Height = 3 + _rng.NextDouble() * 3,
                RadiusX = 1.2, RadiusY = 1.2,
                Fill = new SolidColorBrush(color),
                RenderTransformOrigin = new Point(0.5, 0.5),
                RenderTransform = new RotateTransform(_rng.NextDouble() * 360)
            };
            Canvas.SetLeft(rect, left);
            Canvas.SetTop(rect, top);
            _sparkLayer.Children.Add(rect);
            _particles.Add(new SparkParticle
            {
                Shape = rect, X = left, Y = top,
                Vx = Math.Cos(ang) * spd, Vy = Math.Sin(ang) * spd - 45,
                Life = 0, MaxLife = 0.45 + _rng.NextDouble() * 0.35,
                Angle = 0, Spin = (_rng.NextDouble() - 0.5) * 280, IsShard = true
            });
        }
    }

    private void SpawnPuffs(double canvasX, double canvasY, Color tint, int count)
    {
        double w = ActualWidth > 0 ? ActualWidth : 480;
        double scale = _d4rBox.Height / 100.0;
        double left = (w - 287 * scale) * 0.5 + canvasX * scale;
        double top = (Height - _d4rBox.Height) * 0.5 + canvasY * scale;
        _sparkLayer.Opacity = 1;
        for (int i = 0; i < count; i++)
        {
            double sz = 6 + _rng.NextDouble() * 8;
            double spreadY = (_rng.NextDouble() - 0.5) * 34;
            var puff = new Ellipse
            {
                Width = sz,
                Height = sz,
                Fill = new SolidColorBrush(Color.FromArgb(0xB8, tint.R, tint.G, tint.B))
            };
            Canvas.SetLeft(puff, left);
            Canvas.SetTop(puff, top + spreadY * 0.35);
            _sparkLayer.Children.Add(puff);
            _particles.Add(new SparkParticle
            {
                Shape = puff,
                X = left,
                Y = top + spreadY * 0.35,
                Vx = -(38 + _rng.NextDouble() * 68),
                Vy = spreadY - 12,
                Life = 0,
                MaxLife = 0.42 + _rng.NextDouble() * 0.32,
                Angle = 0,
                Spin = 0,
                IsShard = false
            });
        }
    }

    private static double Smooth(double u)
    {
        u = Math.Clamp(u, 0.0, 1.0);
        return u * u * (3.0 - 2.0 * u);
    }

    private static double EaseOutCubic(double u)
    {
        u = Math.Clamp(u, 0.0, 1.0);
        return 1.0 - Math.Pow(1.0 - u, 3.0);
    }

    private void TickPacRadeon(double sec, double dt)
    {
        double chomp = Math.Abs(Math.Sin(sec * 11.5));
        double hop = Math.Abs(Math.Sin(sec * 9.5));
        _pacEye.Opacity = 1;
        _pacPupil.Opacity = 1;
        _pacEyeScale.ScaleX = 1.0;
        _pacEyeScale.ScaleY = 1.0;
        _pacPupilMove.X = 0;

        if (sec < 0.90)
        {
            // Phase 1 (0.00 - 0.90 s): R wakes up, eye pops open, opens chomping jaw; 4 trembles nervously
            double u = sec / 0.90;
            double open = Smooth(u * 1.4);
            UpdatePacMouth(6 + 30 * chomp * open);
            _rScale.ScaleX = 1.0 + 0.07 * Math.Sin(u * Math.PI * 3.0);
            _rScale.ScaleY = 1.0 - 0.05 * Math.Sin(u * Math.PI * 3.0);
            _rMove.X = -u * 12;
            _rMove.Y = -Math.Abs(Math.Sin(u * Math.PI * 2.0)) * 5 * u;
            _rRotate.Angle = -4.5 * open;
            _pacEyeScale.ScaleY = 0.25 + 0.82 * EaseOutCubic(u * 2.0);
            _pacPupilMove.X = -1.2 * open;

            _dMove.X = 0; _dMove.Y = 0; _dRotate.Angle = 0;
            _dScale.ScaleX = 1; _dScale.ScaleY = 1; _pathD.Opacity = 1;

            _fourMove.X = Math.Sin(u * Math.PI * 12) * 3.0 * u;
            _fourMove.Y = -Math.Abs(Math.Sin(u * Math.PI * 4)) * 7 * u;
            _fourRotate.Angle = Math.Sin(u * Math.PI * 10) * 7 * u;
            _fourScale.ScaleX = 1; _fourScale.ScaleY = 1; _path4.Opacity = 1;
        }
        else if (sec < 2.20)
        {
            // Phase 2 (0.90 - 2.20 s): R hops left & eats D while 4 leaps up over R and flees right
            double u = (sec - 0.90) / 1.30;
            double e = Smooth(u);
            UpdatePacMouth(6 + 34 * chomp);

            _rMove.X = -12 - e * 188; // lands right on top of D (x≈-1)
            _rMove.Y = -hop * 7;
            _rRotate.Angle = -7 + Math.Sin(u * Math.PI * 7) * 3;
            double belly = u > 0.62 ? Smooth((u - 0.62) / 0.28) : 0.0;
            _rScale.ScaleX = 1.04 + 0.05 * hop + 0.11 * belly;
            _rScale.ScaleY = 0.96 - 0.04 * hop + 0.14 * belly;
            _pacEyeScale.ScaleY = 0.92;
            _pacPupilMove.X = -1.4;

            if (u < 0.62)
            {
                _dMove.X = Math.Sin(u * Math.PI * 18) * 2.8;
                _dMove.Y = -Math.Abs(Math.Sin(u * Math.PI * 8)) * 4;
                _dRotate.Angle = Math.Sin(u * Math.PI * 14) * 5;
                _dScale.ScaleX = 1; _dScale.ScaleY = 1;
                _pathD.Opacity = 1;
            }
            else
            {
                if (!_chompD)
                {
                    _chompD = true;
                    SpawnCrumbs(44, 50, Color.FromRgb(0x76, 0xB9, 0x00), 10);
                }
                double eatU = Math.Clamp((u - 0.62) / 0.26, 0.0, 1.0);
                _dScale.ScaleX = Math.Max(0.01, 1.0 - eatU);
                _dScale.ScaleY = Math.Max(0.01, 1.0 - eatU);
                _dRotate.Angle = -eatU * 35;
                _pathD.Opacity = Math.Max(0, 1.0 - eatU * 1.25);
            }

            // 4 vaults over R toward the right and lands trembling nervously
            double runU = Math.Clamp(u * 1.18, 0.0, 1.0);
            _fourMove.X = Smooth(runU) * 124;
            _fourMove.Y = -Math.Sin(runU * Math.PI) * 44;
            _fourRotate.Angle = 14 * Math.Sin(runU * Math.PI) + (runU >= 1.0 ? Math.Sin(sec * 24) * 4 : 0);
            _fourScale.ScaleX = 1; _fourScale.ScaleY = 1; _path4.Opacity = 1;
            _greenGlow.Opacity = Math.Max(0.0, 1.0 - u * 1.3);
        }
        else if (sec < 3.55)
        {
            // Phase 3 (2.20 - 3.55 s): Smooth cartoon flip right, chase fleeing 4, and gulp 4!
            double u = (sec - 2.20) / 1.35;
            _pathD.Opacity = 0;
            _greenGlow.Opacity = 0;
            UpdatePacMouth(6 + 34 * chomp);

            // Smooth flip around X from +1.15 -> -1.15 over the first 0.16 s
            double flipU = Math.Clamp((sec - 2.20) / 0.16, 0.0, 1.0);
            double dir = 1.0 - 2.0 * Smooth(flipU); // +1 -> -1
            if (Math.Abs(dir) < 0.06) dir = dir < 0 ? -0.06 : 0.06;

            double chase = Smooth(Math.Clamp((u - 0.10) / 0.72, 0.0, 1.0));
            double belly2 = u > 0.68 ? Smooth((u - 0.68) / 0.25) : 0.0;
            double magX = 1.16 + 0.04 * hop + 0.30 * belly2; // swells dramatically up to 1.46+!
            double sy = 1.12 - 0.03 * hop + 0.30 * belly2;   // swells dramatically up to 1.42+!
            _rScale.ScaleX = dir * magX;
            _rScale.ScaleY = sy;
            _rMove.X = -200 + chase * 238; // chases toward fleeing 4 on right
            _rMove.Y = -((sy - 1.0) * 50.0) - hop * 7;
            _rRotate.Angle = -dir * 7 + Math.Sin(u * Math.PI * 7) * 3;
            _pacEyeScale.ScaleY = 0.92;
            _pacPupilMove.X = -1.4;

            if (u < 0.68)
            {
                double fU = u / 0.68;
                _fourMove.X = 124 + fU * 38;
                _fourMove.Y = -Math.Abs(Math.Sin(fU * Math.PI * 4.0)) * 18;
                _fourRotate.Angle = 15 + Math.Sin(fU * Math.PI * 10) * 7;
                _fourScale.ScaleX = 1; _fourScale.ScaleY = 1;
                _path4.Opacity = 1;
            }
            else
            {
                if (!_chomp4)
                {
                    _chomp4 = true;
                    SpawnCrumbs(268, 50, Color.FromRgb(0xF4, 0xF0, 0xF0), 10);
                }
                double eatU = Math.Clamp((u - 0.68) / 0.24, 0.0, 1.0);
                _fourScale.ScaleX = Math.Max(0.01, 1.0 - eatU);
                _fourScale.ScaleY = Math.Max(0.01, 1.0 - eatU);
                _fourRotate.Angle = 15 + eatU * 35;
                _path4.Opacity = Math.Max(0, 1.0 - eatU * 1.25);
            }
        }
        else if (sec < 4.10)
        {
            // Phase 4 (3.55 - 4.10 s): Full, VERY chubby R waddles back to its own spot (x=0) and flips back to normal R!
            double u = (sec - 3.55) / 0.55;
            double e = Smooth(u);
            _pathD.Opacity = 0; _path4.Opacity = 0;
            _greenGlow.Opacity = 0;
            UpdatePacMouth(18 * (1.0 - e));

            // Flip cleanly from facing right (-1) back to normal R (+1) during the first half of the return
            double flipU = Math.Clamp(u / 0.45, 0.0, 1.0);
            double dir = -1.0 + 2.0 * Smooth(flipU);
            if (Math.Abs(dir) < 0.06) dir = dir < 0 ? -0.06 : 0.06;

            double magX = 1.48 - 0.04 * e; // stays BIG at +1.44!
            double sy = 1.44 - 0.04 * e;   // stays BIG at +1.40!
            _rMove.X = 38 * (1.0 - e);
            _rMove.Y = -((sy - 1.0) * 50.0) - Math.Abs(Math.Sin(u * Math.PI * 3.0)) * 7 * (1.0 - e);
            _rRotate.Angle = Math.Sin(u * Math.PI * 4.0) * 4.5 * (1.0 - e);
            _rScale.ScaleX = dir * magX;
            _rScale.ScaleY = sy;
            _pacEyeScale.ScaleY = 0.85 - 0.25 * e;
            _pacPupilMove.X = -0.5;
        }
        else if (sec < 6.10)
        {
            // Phase 5 (4.10 - 6.10 s): Exact 2.0 s sitting BIG & enlarged on R's own spot in normal R orientation!
            double hold = sec - 4.10;
            _pathD.Opacity = 0; _path4.Opacity = 0;
            _greenGlow.Opacity = 0;
            UpdatePacMouth(0);
            _rMove.X = 0;

            if (hold < 1.15)
            {
                // Smug breathing + satisfied little hiccup around 0.65 s
                double breath = Math.Sin(hold * 4.8) * 0.03;
                double hic = (hold > 0.62 && hold < 0.86)
                    ? Math.Sin((hold - 0.62) / 0.24 * Math.PI)
                    : 0.0;
                if (!_hiccupDone && hold >= 0.65)
                {
                    _hiccupDone = true;
                    SpawnPuffs(236, -6, Color.FromRgb(0xF4, 0xF0, 0xF0), 2);
                }
                double sy = 1.40 - breath * 0.8 + hic * 0.09;
                _rScale.ScaleX = +(1.44 + breath + hic * 0.07); // upright normal R!
                _rScale.ScaleY = sy;
                _rMove.Y = -((sy - 1.0) * 50.0) - hic * 8.0;
                _rRotate.Angle = Math.Sin(hold * 2.4) * 1.6;
                // Sleepy smug blink
                bool blink = (hold > 0.30 && hold < 0.42);
                _pacEyeScale.ScaleY = blink ? 0.14 : 0.60;
                _pacPupilMove.X = 0.4;
            }
            else
            {
                // Tummy rumble! Squashes slightly and vibrates faster building up pressure
                double s = (hold - 1.15) / 0.95; // 0 -> 1
                double shake = Math.Sin(hold * 52.0) * (2.0 + 3.4 * s);
                double sy = 1.40 - s * 0.14;
                _rMove.X = shake * 0.65;
                _rMove.Y = -((sy - 1.0) * 50.0) + s * 2.0;
                _rScale.ScaleX = +(1.44 + s * 0.12); // upright normal R!
                _rScale.ScaleY = sy;
                _rRotate.Angle = -3.0 * s + shake * 0.45;
                _pacEyeScale.ScaleY = 0.32;
                _pacPupilMove.X = -0.2;
            }
        }
        else if (sec < 7.20)
        {
            // Phase 6 (6.10 - 7.20 s): Plop! Still facing upright as R, ejects D first (far left), then 4 (middle), left-to-right!
            double p = sec - 6.10;
            UpdatePacMouth(0);
            _greenGlow.Opacity = Math.Clamp(p / 0.55, 0.0, 1.0);

            if (!_ejectD)
            {
                _ejectD = true;
                SpawnPuffs(204, 62, Color.FromRgb(0x9E, 0xCC, 0x5A), 7);
            }
            if (!_eject4 && p >= 0.45)
            {
                _eject4 = true;
                SpawnPuffs(206, 62, Color.FromRgb(0xE0, 0xDC, 0xDC), 7);
            }

            // D pops out from behind R's left edge (x=+185 -> 0) with bouncy arc & squash landing
            double dU = Math.Clamp(p / 0.56, 0.0, 1.0);
            double dEase = EaseOutCubic(dU);
            double dBounce = dU > 0.72 ? Math.Sin((dU - 0.72) / 0.28 * Math.PI) * 0.14 : 0.0;
            _pathD.Opacity = Math.Clamp(dU * 4.5, 0.0, 1.0);
            _dMove.X = 185.0 * (1.0 - dEase);
            _dMove.Y = -Math.Sin(dU * Math.PI) * 34.0;
            _dRotate.Angle = -(1.0 - dEase) * 210.0;
            _dScale.ScaleX = Math.Clamp(0.45 + 0.55 * dEase, 0.45, 1.2) + dBounce;
            _dScale.ScaleY = Math.Clamp(0.45 + 0.55 * dEase, 0.45, 1.2) - dBounce;

            // 4 pops out 0.45 s later from behind R's left edge (x=+83 -> 0) with shorter arc
            if (p < 0.45)
            {
                _path4.Opacity = 0;
            }
            else
            {
                double fU = Math.Clamp((p - 0.45) / 0.52, 0.0, 1.0);
                double fEase = EaseOutCubic(fU);
                double fBounce = fU > 0.72 ? Math.Sin((fU - 0.72) / 0.28 * Math.PI) * 0.14 : 0.0;
                _path4.Opacity = Math.Clamp(fU * 4.5, 0.0, 1.0);
                _fourMove.X = 83.0 * (1.0 - fEase);
                _fourMove.Y = -Math.Sin(fU * Math.PI) * 26.0;
                _fourRotate.Angle = -(1.0 - fEase) * 165.0;
                _fourScale.ScaleX = Math.Clamp(0.45 + 0.55 * fEase, 0.45, 1.2) + fBounce;
                _fourScale.ScaleY = Math.Clamp(0.45 + 0.55 * fEase, 0.45, 1.2) - fBounce;
            }

            // R shrinks in two steps from 1.44×1.40 back to 1.00×1.00 with cute forward recoils!
            double rRecoil1 = p < 0.26 ? Math.Sin(p / 0.26 * Math.PI) * 12.0 : 0.0;
            double rRecoil2 = (p >= 0.45 && p < 0.70) ? Math.Sin((p - 0.45) / 0.25 * Math.PI) * 9.0 : 0.0;
            double shrink1 = EaseOutCubic(p / 0.28);
            double shrink2 = p >= 0.45 ? EaseOutCubic((p - 0.45) / 0.28) : 0.0;
            double sy = 1.40 - 0.20 * shrink1 - 0.20 * shrink2;
            _rMove.X = rRecoil1 + rRecoil2;
            _rMove.Y = -((sy - 1.0) * 50.0) - (rRecoil1 + rRecoil2) * 0.35;
            _rRotate.Angle = (rRecoil1 + rRecoil2) * 0.55;
            _rScale.ScaleX = +(1.44 - 0.22 * shrink1 - 0.22 * shrink2); // upright normal R!
            _rScale.ScaleY = sy;
            _pacEyeScale.ScaleY = 1.10;
            _pacPupilMove.X = -0.6;
        }
        else
        {
            // Phase 7 (7.20 - 7.60 s): Already upright normal R; gentle sigh bounce as eye fades out
            double u = Math.Clamp((sec - 7.20) / 0.40, 0.0, 1.0);
            double e = Smooth(u);

            UpdatePacMouth(0);
            _rScale.ScaleX = 1.0 - Math.Sin(u * Math.PI) * 0.03;
            _rScale.ScaleY = 1.0 + Math.Sin(u * Math.PI) * 0.05;
            _rMove.X = 0; _rMove.Y = 0; _rRotate.Angle = 0;
            _pacEye.Opacity = 1.0 - e;
            _pacPupil.Opacity = 1.0 - e;

            _pathD.Opacity = 1; _dMove.X = 0; _dMove.Y = 0; _dRotate.Angle = 0;
            _dScale.ScaleX = 1; _dScale.ScaleY = 1; _greenGlow.Opacity = 1;
            _path4.Opacity = 1; _fourMove.X = 0; _fourMove.Y = 0; _fourRotate.Angle = 0;
            _fourScale.ScaleX = 1; _fourScale.ScaleY = 1;
        }

        UpdateParticles(dt);
    }

    private void TickDForR(double t)
    {
        // Tight, smooth stretch D left / R right just enough to frame FOR naturally (like D FOR R) -> hold -> glide back
        const double maxSpread = 28.0; // canvas coordinates
        double glowShift = _d4rBox.Height * 0.28;

        double openFrac;
        if (t < 0.16)
        {
            double u = t / 0.16;
            openFrac = u * u * (3.0 - 2.0 * u); // smoothstep ease-in-out
        }
        else if (t < 0.84)
        {
            openFrac = 1.0;
        }
        else
        {
            double u = (t - 0.84) / 0.16;
            openFrac = 1.0 - (u * u * (3.0 - 2.0 * u));
        }

        _dMove.X = -maxSpread * openFrac;
        _dMove.Y = 0;
        _dRotate.Angle = 0;
        _rMove.X = maxSpread * openFrac;

        ((TranslateTransform)_greenGlow.RenderTransform).X = -glowShift * openFrac;
        ((TranslateTransform)_redGlow.RenderTransform).X = glowShift * openFrac;

        double fourVis = Math.Clamp(1.0 - openFrac * 2.2, 0.0, 1.0);
        _path4.Opacity = fourVis;
        _fourScale.ScaleX = 0.72 + 0.28 * fourVis;
        _fourScale.ScaleY = 0.72 + 0.28 * fourVis;

        double forVis = Math.Clamp((openFrac - 0.30) / 0.70, 0.0, 1.0);
        _forText.Opacity = forVis;
        _forScale.ScaleX = 0.82 + 0.18 * forVis;
        _forScale.ScaleY = 0.82 + 0.18 * forVis;
    }

    private void TickBrokenD(double t, double dt)
    {
        // Phase 1 (0.00 - 0.28): Authentic glass neon ballast buzz & erratic hot/cold flicker
        if (t < 0.28)
        {
            double stress = t / 0.28;
            double roll = _rng.NextDouble();
            bool dead = roll < (0.18 + stress * 0.44);
            bool surge = !dead && roll > 0.86;

            _pathD.Fill = dead ? GreenDeadBrush : (surge ? ArcWhiteBrush : GreenBrush);
            _pathD.Opacity = 1.0;
            _pathDCrack.Opacity = dead ? 0.04 : (surge ? 0.95 : 0.62);
            _glowD.Color = surge ? Color.FromRgb(0xC8, 0xFF, 0x70) : Color.FromRgb(0x76, 0xB9, 0x00);
            _glowD.BlurRadius = surge ? 34 : 26;
            _glowD.Opacity = dead ? 0.0 : (surge ? 1.0 : 0.82 * (1.0 - stress * 0.25));
            _dRotate.Angle = dead ? 0 : (_rng.NextDouble() - 0.5) * 2.2 * stress;
            _dMove.X = dead ? 0 : (_rng.NextDouble() - 0.5) * 1.4 * stress;
            _dMove.Y = 0;
            _greenGlow.Opacity = dead ? 0.18 : (surge ? 1.9 : 1.15);
            return;
        }

        // Phase 2 (0.28 - 0.48): Short-circuit arc flash + glass shards & glowing sparks fall, dead D drops tilted
        if (t < 0.48)
        {
            double u = (t - 0.28) / 0.20;
            if (!_burstSpawned)
            {
                _burstSpawned = true;
                SpawnNeonBreakBurst();
            }

            bool arcFlash = u < 0.11;
            _pathD.Fill = arcFlash ? ArcWhiteBrush : GreenDeadBrush;
            _pathD.Opacity = Math.Clamp(1.15 - u * 1.25, 0.0, 1.0);
            _pathDCrack.Opacity = arcFlash ? 1.0 : 0.0;
            _glowD.Opacity = arcFlash ? 1.0 : 0.0;
            _glowD.BlurRadius = arcFlash ? 42 : 20;

            _dRotate.Angle = -u * 26.0 - Math.Sin(u * Math.PI) * 5.0;
            _dMove.X = -u * 8.0;
            _dMove.Y = u * u * 78.0;
            _greenGlow.Opacity = arcFlash ? 2.4 : Math.Max(0.1, 0.8 - u * 1.1);
            UpdateParticles(dt);
            return;
        }

        // Phase 3 (0.48 - 0.58): Empty dead socket while sparks finish fading out
        if (t < 0.58)
        {
            _pathD.Opacity = 0.0;
            _pathDCrack.Opacity = 0.0;
            _glowD.Opacity = 0.0;
            _greenGlow.Opacity = 0.12;
            if (_rng.NextDouble() < 0.16 && _particles.Count < 16)
                SpawnSingleSpark();
            UpdateParticles(dt);
            return;
        }

        // Phase 4 (0.58 - 0.80): Fresh unlit neon D slides smoothly down into socket with soft bounce
        if (t < 0.80)
        {
            double u = (t - 0.58) / 0.22;
            double ease = 1.0 - Math.Pow(1.0 - u, 3.0);
            double overshoot = u > 0.72 ? Math.Sin((u - 0.72) / 0.28 * Math.PI) * 5.5 : 0.0;
            _pathD.Fill = GreenBrush;
            _pathD.Opacity = Math.Min(1.0, u * 2.4);
            _pathDCrack.Opacity = 0.22 * ease;
            _dMove.X = 0;
            _dMove.Y = -(1.0 - ease) * 66.0 - overshoot;
            _dRotate.Angle = (1.0 - ease) * 7.5;
            _glowD.Color = Color.FromRgb(0x76, 0xB9, 0x00);
            _glowD.BlurRadius = 24;
            _glowD.Opacity = 0.15 + 0.35 * ease;
            _greenGlow.Opacity = 0.30 + 0.70 * ease;
            UpdateParticles(dt);
            return;
        }

        // Phase 5 (0.80 - 1.00): Authentic neon gas-ignition warm-up (double flash -> crisp settle)
        double p = (t - 0.80) / 0.20;
        _dMove.X = 0; _dMove.Y = 0; _dRotate.Angle = 0;
        bool f1 = p > 0.06 && p < 0.22;
        bool dip = p >= 0.22 && p < 0.36;
        bool f2 = p >= 0.36 && p < 0.58;
        double fade = Math.Clamp(1.0 - (p - 0.58) / 0.42, 0.0, 1.0);

        _pathD.Fill = dip ? GreenDeadBrush : (f1 || f2 ? GreenBrush : GreenBrush);
        _pathD.Opacity = dip ? 0.65 : 1.0;
        _pathDCrack.Opacity = dip ? 0.0 : (f1 || f2 ? 0.88 : 0.70 * fade);
        _glowD.Color = (f1 || f2) ? Color.FromRgb(0xB6, 0xFF, 0x45) : Color.FromRgb(0x76, 0xB9, 0x00);
        _glowD.BlurRadius = (f1 || f2) ? 34 : 22;
        _glowD.Opacity = dip ? 0.0 : (f1 || f2 ? 1.0 : 0.65 * fade);
        _greenGlow.Opacity = dip ? 0.25 : (f1 || f2 ? 1.9 : 1.0 + 0.45 * fade);
        UpdateParticles(dt);
    }

    private void SpawnNeonBreakBurst()
    {
        double w = ActualWidth > 0 ? ActualWidth : 480;
        double cx = w * 0.5 - (_d4rBox.Height * 1.05);
        double cy = Height * 0.48;
        _sparkLayer.Opacity = 1;

        for (int i = 0; i < 14; i++)
        {
            bool shard = i < 5;
            double ang = (i / 14.0) * Math.PI * 2.0 + (_rng.NextDouble() - 0.5) * 0.45;
            double spd = shard ? 35 + _rng.NextDouble() * 55 : 55 + _rng.NextDouble() * 95;
            Shape shape;
            if (shard)
            {
                shape = new Polygon
                {
                    Points = [new Point(0, 0), new Point(5 + _rng.NextDouble() * 4, 1.5), new Point(2, 5 + _rng.NextDouble() * 3)],
                    Fill = new SolidColorBrush(Color.FromArgb(0xD8, 0xD8, 0xFF, 0xA8)),
                    RenderTransformOrigin = new Point(0.5, 0.5)
                };
            }
            else
            {
                Color c = (i % 2 == 0) ? Color.FromRgb(0xFF, 0xFF, 0xD6) : Color.FromRgb(0x8E, 0xE6, 0x10);
                shape = new Rectangle
                {
                    Width = 3.0 + _rng.NextDouble() * 4.5,
                    Height = 1.8,
                    RadiusX = 0.9, RadiusY = 0.9,
                    Fill = new SolidColorBrush(c),
                    RenderTransformOrigin = new Point(0.5, 0.5)
                };
            }

            var rt = new RotateTransform(_rng.NextDouble() * 360);
            shape.RenderTransform = rt;
            Canvas.SetLeft(shape, cx);
            Canvas.SetTop(shape, cy);
            _sparkLayer.Children.Add(shape);

            _particles.Add(new SparkParticle
            {
                Shape = shape,
                X = cx + (_rng.NextDouble() - 0.5) * 18,
                Y = cy + (_rng.NextDouble() - 0.5) * 20,
                Vx = Math.Cos(ang) * spd,
                Vy = Math.Sin(ang) * spd - 38.0,
                Life = 0,
                MaxLife = shard ? 0.85 + _rng.NextDouble() * 0.45 : 0.45 + _rng.NextDouble() * 0.40,
                Angle = rt.Angle,
                Spin = (_rng.NextDouble() - 0.5) * (shard ? 320 : 180),
                IsShard = shard
            });
        }
    }

    private void SpawnSingleSpark()
    {
        double w = ActualWidth > 0 ? ActualWidth : 480;
        double cx = w * 0.5 - (_d4rBox.Height * 1.05) + (_rng.NextDouble() - 0.5) * 26;
        double cy = Height * 0.36 + (_rng.NextDouble() - 0.5) * 18;
        var rect = new Rectangle
        {
            Width = 3.5, Height = 1.6, RadiusX = 0.8, RadiusY = 0.8,
            Fill = new SolidColorBrush(Color.FromRgb(0xE8, 0xFF, 0xB8)),
            RenderTransformOrigin = new Point(0.5, 0.5),
            RenderTransform = new RotateTransform(_rng.NextDouble() * 360)
        };
        Canvas.SetLeft(rect, cx);
        Canvas.SetTop(rect, cy);
        _sparkLayer.Children.Add(rect);
        _sparkLayer.Opacity = 1;
        _particles.Add(new SparkParticle
        {
            Shape = rect, X = cx, Y = cy,
            Vx = (_rng.NextDouble() - 0.5) * 60, Vy = -20 - _rng.NextDouble() * 30,
            Life = 0, MaxLife = 0.32 + _rng.NextDouble() * 0.22,
            Angle = 0, Spin = (_rng.NextDouble() - 0.5) * 240, IsShard = false
        });
    }

    private void UpdateParticles(double dt)
    {
        if (_particles.Count == 0)
        {
            _sparkLayer.Opacity = 0;
            return;
        }
        const double gravity = 240.0;
        for (int i = _particles.Count - 1; i >= 0; i--)
        {
            var p = _particles[i];
            p.Life += dt;
            if (p.Life >= p.MaxLife)
            {
                _sparkLayer.Children.Remove(p.Shape);
                _particles.RemoveAt(i);
                continue;
            }
            p.Vy += gravity * dt * (p.IsShard ? 1.15 : 0.75);
            p.X += p.Vx * dt;
            p.Y += p.Vy * dt;
            p.Angle += p.Spin * dt;
            Canvas.SetLeft(p.Shape, p.X);
            Canvas.SetTop(p.Shape, p.Y);
            if (p.Shape.RenderTransform is RotateTransform rt) rt.Angle = p.Angle;
            p.Shape.Opacity = Math.Clamp(1.0 - (p.Life / p.MaxLife), 0.0, 1.0);
            _particles[i] = p;
        }
    }

    private void ClearParticles()
    {
        _particles.Clear();
        _sparkLayer.Children.Clear();
        _sparkLayer.Opacity = 0;
    }

    private void TickNeon(double t)
    {
        double env = t < 0.08 ? t / 0.08 : (t > 0.88 ? (1.0 - t) / 0.12 : 1.0);
        double buzzD = _rng.NextDouble() < 0.14 ? 0.18 + _rng.NextDouble() * 0.25 : 0.88 + _rng.NextDouble() * 0.12;
        double buzz4 = _rng.NextDouble() < 0.10 ? 0.28 + _rng.NextDouble() * 0.25 : 0.90 + _rng.NextDouble() * 0.10;
        double buzzR = _rng.NextDouble() < 0.16 ? 0.14 + _rng.NextDouble() * 0.26 : 0.86 + _rng.NextDouble() * 0.14;

        _pathD.Opacity = buzzD;
        _pathDCrack.Opacity = buzzD > 0.6 ? env * 0.55 : 0;
        _path4.Opacity = buzz4;
        _pathR.Opacity = buzzR;

        _glowD.Color = Color.FromRgb(0x76, 0xB9, 0x00);
        _glowD.BlurRadius = 26;
        _glowD.Opacity = Math.Clamp(env * (buzzD > 0.6 ? 0.95 : 0.10), 0, 1);
        _glow4.Opacity = Math.Clamp(env * (buzz4 > 0.6 ? 0.72 : 0.08), 0, 1);
        _glowR.Opacity = Math.Clamp(env * (buzzR > 0.6 ? 1.00 : 0.10), 0, 1);

        _greenGlow.Opacity = 1.0 + env * (buzzD > 0.6 ? 1.4 : -0.5);
        _redGlow.Opacity = 1.0 + env * (buzzR > 0.6 ? 1.6 : -0.5);
    }

    private void TickGlitch(double t)
    {
        if (t < 0.11)
        {
            double jitterX = (_rng.NextDouble() - 0.5) * 14;
            double jitterY = (_rng.NextDouble() - 0.5) * 4;
            ((TranslateTransform)_d4rBox.RenderTransform).X = jitterX;
            ((TranslateTransform)_d4rBox.RenderTransform).Y = jitterY;
            _d4rBox.Opacity = t < 0.055 ? 0.92 : 0.35;

            _d4rGhostGreenBox.Opacity = 0.7;
            ((TranslateTransform)_d4rGhostGreenBox.RenderTransform).X = jitterX - _rng.Next(4, 10);
            _d4rGhostRedBox.Opacity = 0.7;
            ((TranslateTransform)_d4rGhostRedBox.RenderTransform).X = jitterX + _rng.Next(4, 10);

            _expandedText.Opacity = t > 0.045 ? 0.55 : 0;
            ((TranslateTransform)_expandedText.RenderTransform).X = -jitterX * 0.5;
            _expandedGhostGreen.Opacity = 0;
            _expandedGhostRed.Opacity = 0;

            _scanlineBar.Opacity = 0.65;
            ((TranslateTransform)_scanlineBar.RenderTransform).Y = _rng.NextDouble() * Height;
            DrawSlices(3);
        }
        else if (t < 0.89)
        {
            _d4rBox.Opacity = 0;
            _d4rGhostGreenBox.Opacity = 0;
            _d4rGhostRedBox.Opacity = 0;

            _expandedText.Opacity = _rng.NextDouble() < 0.07 ? 0.82 : 1.0;
            double drift = _rng.NextDouble() < 0.12 ? (_rng.NextDouble() - 0.5) * 4 : 0;
            ((TranslateTransform)_expandedText.RenderTransform).X = drift;

            bool flashGhost = _rng.NextDouble() < 0.22;
            _expandedGhostGreen.Opacity = flashGhost ? 0.42 : 0.12;
            ((TranslateTransform)_expandedGhostGreen.RenderTransform).X = flashGhost ? -3.5 : -1.2;
            _expandedGhostRed.Opacity = flashGhost ? 0.42 : 0.12;
            ((TranslateTransform)_expandedGhostRed.RenderTransform).X = flashGhost ? 3.5 : 1.2;

            _scanlineBar.Opacity = _rng.NextDouble() < 0.35 ? 0.45 : 0.14;
            ((TranslateTransform)_scanlineBar.RenderTransform).Y = ((t - 0.11) / 0.78) * Height;
            _sliceLayer.Opacity = 0;
            _sliceLayer.Children.Clear();
        }
        else
        {
            double jitterX = (_rng.NextDouble() - 0.5) * 12;
            _expandedText.Opacity = t < 0.945 ? 0.4 : 0;
            ((TranslateTransform)_expandedText.RenderTransform).X = jitterX;
            _expandedGhostGreen.Opacity = 0;
            _expandedGhostRed.Opacity = 0;

            _d4rBox.Opacity = t > 0.925 ? 0.95 : 0.45;
            ((TranslateTransform)_d4rBox.RenderTransform).X = -jitterX * 0.4;
            _d4rGhostGreenBox.Opacity = 0.6;
            ((TranslateTransform)_d4rGhostGreenBox.RenderTransform).X = -_rng.Next(3, 8);
            _d4rGhostRedBox.Opacity = 0.6;
            ((TranslateTransform)_d4rGhostRedBox.RenderTransform).X = _rng.Next(3, 8);

            _scanlineBar.Opacity = 0.5;
            ((TranslateTransform)_scanlineBar.RenderTransform).Y = _rng.NextDouble() * Height;
            DrawSlices(2);
        }
    }

    private void DrawSlices(int count)
    {
        _sliceLayer.Children.Clear();
        _sliceLayer.Opacity = 1;
        double w = ActualWidth > 0 ? ActualWidth : 480;
        for (int i = 0; i < count; i++)
        {
            double barH = _rng.Next(3, 8);
            double y = _rng.NextDouble() * Math.Max(10, Height - barH);
            double barW = w * (0.45 + _rng.NextDouble() * 0.4);
            double x = (w - barW) * 0.5 + (_rng.NextDouble() - 0.5) * 28;
            Color tint = i % 2 == 0
                ? Color.FromArgb(0x2A, 0x76, 0xB9, 0x00)
                : Color.FromArgb(0x2A, 0xED, 0x1C, 0x24);
            var rect = new Rectangle { Width = barW, Height = barH, Fill = new SolidColorBrush(tint) };
            Canvas.SetLeft(rect, x);
            Canvas.SetTop(rect, y);
            _sliceLayer.Children.Add(rect);
        }
    }

    private void EndEffect()
    {
        _activeEffect = ActiveEffect.None;
        _animTimer.Stop();

        _d4rBox.Opacity = 1;
        ((TranslateTransform)_d4rBox.RenderTransform).X = 0;
        ((TranslateTransform)_d4rBox.RenderTransform).Y = 0;
        _d4rGhostGreenBox.Opacity = 0;
        _d4rGhostRedBox.Opacity = 0;

        _dScale.ScaleX = 1; _dScale.ScaleY = 1;
        _dMove.X = 0; _dMove.Y = 0; _dRotate.Angle = 0;
        _rScale.ScaleX = 1; _rScale.ScaleY = 1;
        _rMove.X = 0; _rMove.Y = 0; _rRotate.Angle = 0;
        _fourScale.ScaleX = 1; _fourScale.ScaleY = 1;
        _fourMove.X = 0; _fourMove.Y = 0; _fourRotate.Angle = 0;
        _forScale.ScaleX = 0.85; _forScale.ScaleY = 0.85;
        _forText.Opacity = 0;
        _pacEye.Opacity = 0; _pacPupil.Opacity = 0;
        _pacEyeScale.ScaleX = 1; _pacEyeScale.ScaleY = 1;
        _pacPupilMove.X = 0;

        _pathD.Fill = GreenBrush;
        _pathR.Fill = RedBrush;
        _glowD.Color = Color.FromRgb(0x76, 0xB9, 0x00);
        _glowR.Color = Color.FromRgb(0xED, 0x1C, 0x24);
        _pathD.Opacity = 1; _path4.Opacity = 1; _pathR.Opacity = 1;
        _pathR.Data = GlyphR;
        _pathDCrack.Opacity = 0;
        _glowD.Opacity = 0; _glow4.Opacity = 0; _glowR.Opacity = 0;
        _greenGlow.Opacity = 1; _redGlow.Opacity = 1;
        ((TranslateTransform)_greenGlow.RenderTransform).X = 0;
        ((TranslateTransform)_redGlow.RenderTransform).X = 0;

        _expandedText.Opacity = 0;
        ((TranslateTransform)_expandedText.RenderTransform).X = 0;
        _expandedGhostGreen.Opacity = 0;
        _expandedGhostRed.Opacity = 0;

        _scanlineBar.Opacity = 0;
        _sliceLayer.Opacity = 0;
        _sliceLayer.Children.Clear();
        ClearParticles();
    }

    private static Viewbox BuildD4RLockup(Brush dBrush, Brush fourBrush, Brush rBrush,
                                          out Canvas canvas, out Path pathD, out Path path4, out Path pathR)
    {
        canvas = new Canvas { Width = 287, Height = 100, IsHitTestVisible = false };

        pathD = new Path { Data = GlyphD, Fill = dBrush };
        Canvas.SetLeft(pathD, 0); Canvas.SetTop(pathD, 0);
        canvas.Children.Add(pathD);

        path4 = new Path { Data = Glyph4, Fill = fourBrush };
        Canvas.SetLeft(path4, 102); Canvas.SetTop(path4, 0);
        canvas.Children.Add(path4);

        pathR = new Path { Data = GlyphR, Fill = rBrush };
        Canvas.SetLeft(pathR, 199); Canvas.SetTop(pathR, 0);
        canvas.Children.Add(pathR);

        return new Viewbox
        {
            Height = 66,
            Stretch = Stretch.Uniform,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            IsHitTestVisible = false,
            Child = canvas
        };
    }

    private static TextBlock BuildExpandedText(Brush dlss, Brush f, Brush radeon)
    {
        var tb = new TextBlock
        {
            FontFamily = BridgeFont,
            FontSize = 36,
            FontWeight = FontWeights.ExtraBold,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            TextAlignment = TextAlignment.Center,
            IsHitTestVisible = false
        };
        tb.Inlines.Add(new Run("DLSS") { Foreground = dlss, FontFamily = DlssFont, FontWeight = FontWeights.Bold });
        tb.Inlines.Add(new Run("  FOR  ") { Foreground = f, FontFamily = BridgeFont, FontWeight = FontWeights.Bold });
        tb.Inlines.Add(new Run("RADEON") { Foreground = radeon, FontFamily = RadeonFont, FontWeight = FontWeights.Bold });
        return tb;
    }

    private static Geometry FreezeGeometry(string pathData, bool evenOdd = true)
    {
        var g = Geometry.Parse(pathData);
        if (evenOdd && g is PathGeometry pg) pg.FillRule = FillRule.EvenOdd;
        g.Freeze();
        return g;
    }

    private static T Freeze<T>(T freezable) where T : Freezable
    {
        freezable.Freeze();
        return freezable;
    }
}
