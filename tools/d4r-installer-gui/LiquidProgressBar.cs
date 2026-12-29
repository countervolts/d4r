using System.Windows;
using System.Windows.Media;

namespace D4RInstaller;

/// <summary>
/// Rounded pill progress bar transitioning NVIDIA Green (#76B900) → luminous neutral bridge → Radeon Red (#ED1C24),
/// with a calm dual-sine liquid leading edge and subtle internal sheen.
/// </summary>
public sealed class LiquidProgressBar : FrameworkElement
{
    public static readonly DependencyProperty ValueProperty =
        DependencyProperty.Register(nameof(Value), typeof(double), typeof(LiquidProgressBar),
            new FrameworkPropertyMetadata(0.0, FrameworkPropertyMetadataOptions.AffectsRender));

    public static readonly DependencyProperty IsActiveProperty =
        DependencyProperty.Register(nameof(IsActive), typeof(bool), typeof(LiquidProgressBar),
            new FrameworkPropertyMetadata(false, FrameworkPropertyMetadataOptions.AffectsRender, OnIsActiveChanged));

    public static readonly DependencyProperty ReducedMotionProperty =
        DependencyProperty.Register(nameof(ReducedMotion), typeof(bool), typeof(LiquidProgressBar),
            new FrameworkPropertyMetadata(false, FrameworkPropertyMetadataOptions.AffectsRender, OnIsActiveChanged));

    public static readonly DependencyProperty IsWarningProperty =
        DependencyProperty.Register(nameof(IsWarning), typeof(bool), typeof(LiquidProgressBar),
            new FrameworkPropertyMetadata(false, FrameworkPropertyMetadataOptions.AffectsRender));

    public static readonly DependencyProperty IsErrorProperty =
        DependencyProperty.Register(nameof(IsError), typeof(bool), typeof(LiquidProgressBar),
            new FrameworkPropertyMetadata(false, FrameworkPropertyMetadataOptions.AffectsRender));

    public double Value
    {
        get => (double)GetValue(ValueProperty);
        set => SetValue(ValueProperty, Math.Clamp(value, 0, 100));
    }

    public bool IsActive
    {
        get => (bool)GetValue(IsActiveProperty);
        set => SetValue(IsActiveProperty, value);
    }

    public bool ReducedMotion
    {
        get => (bool)GetValue(ReducedMotionProperty);
        set => SetValue(ReducedMotionProperty, value);
    }

    public bool IsWarning
    {
        get => (bool)GetValue(IsWarningProperty);
        set => SetValue(IsWarningProperty, value);
    }

    public bool IsError
    {
        get => (bool)GetValue(IsErrorProperty);
        set => SetValue(IsErrorProperty, value);
    }

    private double _phase;
    private TimeSpan _lastRender;
    private bool _subscribed;

    private static readonly Color NvidiaGreen = Color.FromRgb(0x76, 0xB9, 0x00);
    private static readonly Color MidChartreuse = Color.FromRgb(0x9E, 0xB8, 0x00);
    private static readonly Color MidAmber = Color.FromRgb(0xDE, 0x6E, 0x0A);
    private static readonly Color WarmAccent = Color.FromRgb(0xE8, 0xA8, 0x38);
    private static readonly Color RadeonRed = Color.FromRgb(0xED, 0x1C, 0x24);

    private static readonly SolidColorBrush TrackBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x23, 0x1C, 0x1C)));
    private static readonly Pen TrackBorderPen = Freeze(new Pen(Freeze(new SolidColorBrush(Color.FromArgb(0xE6, 0x38, 0x2C, 0x2C))), 1.0));
    private static readonly SolidColorBrush ErrorBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xFF, 0x4D, 0x4F)));

    public LiquidProgressBar()
    {
        Height = 16;
        SnapsToDevicePixels = false;
        Unloaded += (_, _) => SetSubscription(false);
        Loaded += (_, _) => UpdateSubscription();
    }

    private static void OnIsActiveChanged(DependencyObject d, DependencyPropertyChangedEventArgs e) =>
        ((LiquidProgressBar)d).UpdateSubscription();

    private void UpdateSubscription() => SetSubscription(IsLoaded && IsActive && !ReducedMotion);

    private void SetSubscription(bool subscribe)
    {
        if (subscribe == _subscribed) return;
        _subscribed = subscribe;
        if (subscribe)
        {
            _lastRender = TimeSpan.Zero;
            CompositionTarget.Rendering += OnRendering;
        }
        else
        {
            CompositionTarget.Rendering -= OnRendering;
        }
    }

    private void OnRendering(object? sender, EventArgs e)
    {
        if (e is RenderingEventArgs re)
        {
            if (_lastRender == TimeSpan.Zero)
                _lastRender = re.RenderingTime;
            double dt = Math.Clamp((re.RenderingTime - _lastRender).TotalSeconds, 0, 0.05);
            _lastRender = re.RenderingTime;
            _phase += dt * 2.6;
        }
        else
        {
            _phase += 0.04;
        }
        InvalidateVisual();
    }

    protected override void OnRender(DrawingContext dc)
    {
        double w = ActualWidth;
        double h = ActualHeight;
        if (w <= 2 || h <= 2) return;

        double r = h * 0.5;
        var trackRect = new Rect(0.5, 0.5, w - 1, h - 1);
        var trackClip = new RectangleGeometry(new Rect(0, 0, w, h), r, r);

        // Track background
        dc.DrawRoundedRectangle(TrackBrush, null, trackRect, r, r);

        double progress = Math.Clamp(Value / 100.0, 0.0, 1.0);
        if (progress > 0.002)
        {
            double fillW = Math.Max(h * 0.8, progress * w);
            bool animateWave = IsActive && !ReducedMotion && progress > 0.01 && progress < 0.996;

            dc.PushClip(trackClip);

            // Soft leading-edge radial glow inside track
            if (!IsError)
            {
                Color edgeColor = InterpolateBrandColor(progress);
                var glowBrush = new RadialGradientBrush(
                    Color.FromArgb(0x55, edgeColor.R, edgeColor.G, edgeColor.B),
                    Color.FromArgb(0x00, edgeColor.R, edgeColor.G, edgeColor.B))
                {
                    Center = new Point(Math.Min(w, fillW) / w, 0.5),
                    GradientOrigin = new Point(Math.Min(w, fillW) / w, 0.5),
                    RadiusX = 0.14,
                    RadiusY = 1.6
                };
                dc.DrawRectangle(glowBrush, null, new Rect(0, 0, w, h));
            }

            // Build fill geometry (rounded on left, calm dual-sine vertical wave along leading edge when active)
            Geometry fillGeom = animateWave
                ? BuildWaveFillGeometry(fillW, h, _phase)
                : new RectangleGeometry(new Rect(0, 0, fillW, h), progress >= 0.998 ? r : r * 0.65, r * 0.65);

            Brush fillBrush;
            if (IsError)
            {
                fillBrush = ErrorBrush;
            }
            else if (IsWarning)
            {
                fillBrush = new LinearGradientBrush(new GradientStopCollection
                {
                    new(NvidiaGreen, 0.0),
                    new(WarmAccent, 0.55),
                    new(Color.FromRgb(0xF5, 0xA6, 0x23), 1.0)
                }, new Point(0, 0), new Point(w, 0))
                { MappingMode = BrushMappingMode.Absolute };
            }
            else
            {
                // Direct vibrant gradient: NVIDIA Green -> warm amber -> Radeon Red (no white band)
                fillBrush = new LinearGradientBrush(new GradientStopCollection
                {
                    new(NvidiaGreen, 0.0),
                    new(MidChartreuse, 0.34),
                    new(MidAmber, 0.56),
                    new(Color.FromRgb(0xED, 0x38, 0x1C), 0.78),
                    new(RadeonRed, 1.0)
                }, new Point(0, 0), new Point(w, 0))
                { MappingMode = BrushMappingMode.Absolute };
            }

            dc.DrawGeometry(fillBrush, null, fillGeom);

            // Soft translucent caustic sheen drifting smoothly inside the liquid fill
            dc.PushClip(fillGeom);
            if (!ReducedMotion && (IsActive || progress >= 0.999))
            {
                double shimmerOffset = IsActive ? ((_phase * 0.16) % 1.4) - 0.2 : 0.65;
                var sheen = new LinearGradientBrush(new GradientStopCollection
                {
                    new(Color.FromArgb(0x00, 0xFF, 0xFF, 0xFF), 0.0),
                    new(Color.FromArgb(0x30, 0xFF, 0xFF, 0xFF), 0.5),
                    new(Color.FromArgb(0x00, 0xFF, 0xFF, 0xFF), 1.0)
                }, new Point(shimmerOffset - 0.18, 0), new Point(shimmerOffset + 0.18, 1));
                dc.DrawRectangle(sheen, null, new Rect(0, 0, Math.Min(w, fillW + 6), h));
            }

            // Subtle upper meniscus highlight (glass tube feel)
            var topHighlight = new LinearGradientBrush(
                Color.FromArgb(0x40, 0xFF, 0xFF, 0xFF),
                Color.FromArgb(0x00, 0xFF, 0xFF, 0xFF),
                new Point(0, 0), new Point(0, 1));
            dc.DrawRectangle(topHighlight, null, new Rect(0, 0, Math.Min(w, fillW + 6), h * 0.45));

            // Bright leading-edge crest glint while flowing
            if (animateWave && !IsError)
            {
                var crestPen = new Pen(new SolidColorBrush(Color.FromArgb(0x70, 0xFF, 0xFF, 0xFF)), 1.5);
                dc.DrawGeometry(null, crestPen, BuildWaveCrest(fillW, h, _phase));
            }

            dc.Pop(); // fillGeom clip
            dc.Pop(); // track clip
        }

        // Subtle outer border on top
        dc.DrawRoundedRectangle(null, TrackBorderPen, trackRect, r, r);
    }

    private static Geometry BuildWaveFillGeometry(double fillW, double h, double phase)
    {
        var geom = new StreamGeometry();
        using var ctx = geom.Open();

        ctx.BeginFigure(new Point(0, 0), true, true);
        double topX = WaveEdgeX(fillW, 0, h, phase);
        ctx.LineTo(new Point(topX, 0), true, false);

        const int steps = 12;
        for (int i = 1; i <= steps; i++)
        {
            double y = h * i / steps;
            double x = WaveEdgeX(fillW, y, h, phase);
            ctx.LineTo(new Point(x, y), true, false);
        }

        ctx.LineTo(new Point(0, h), true, false);
        geom.Freeze();
        return geom;
    }

    private static Geometry BuildWaveCrest(double fillW, double h, double phase)
    {
        var geom = new StreamGeometry();
        using var ctx = geom.Open();
        ctx.BeginFigure(new Point(WaveEdgeX(fillW, 0, h, phase) - 0.8, 0), false, false);
        const int steps = 12;
        for (int i = 1; i <= steps; i++)
        {
            double y = h * i / steps;
            ctx.LineTo(new Point(WaveEdgeX(fillW, y, h, phase) - 0.8, y), true, false);
        }
        geom.Freeze();
        return geom;
    }

    private static double WaveEdgeX(double fillW, double y, double h, double phase)
    {
        double ny = y / h;
        double w1 = Math.Sin(ny * Math.PI * 2.0 + phase) * 2.2;
        double w2 = Math.Sin(ny * Math.PI * 4.0 - phase * 1.45) * 0.9;
        return Math.Max(4, fillW + w1 + w2);
    }

    private static Color InterpolateBrandColor(double t)
    {
        if (t <= 0.5)
            return Lerp(NvidiaGreen, MidAmber, t * 2.0);
        return Lerp(MidAmber, RadeonRed, (t - 0.5) * 2.0);
    }

    private static Color Lerp(Color a, Color b, double t) => Color.FromRgb(
        (byte)(a.R + (b.R - a.R) * t),
        (byte)(a.G + (b.G - a.G) * t),
        (byte)(a.B + (b.B - a.B) * t));

    private static T Freeze<T>(T freezable) where T : Freezable
    {
        freezable.Freeze();
        return freezable;
    }
}
