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
    private static readonly Color MidChartreuse = Color.FromRgb(0x9C, 0xBD, 0x0E);
    private static readonly Color MidAmber = Color.FromRgb(0xE0, 0x82, 0x16);
    private static readonly Color WarmAccent = Color.FromRgb(0xE8, 0xA8, 0x38);
    private static readonly Color RadeonRed = Color.FromRgb(0xED, 0x1C, 0x24);

    private static readonly SolidColorBrush TrackBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x1B, 0x15, 0x15)));
    private static readonly Pen TrackInnerShadowPen = Freeze(new Pen(Freeze(new SolidColorBrush(Color.FromArgb(0x66, 0x00, 0x00, 0x00))), 1.0));
    private static readonly Pen TrackBorderPen = Freeze(new Pen(Freeze(new SolidColorBrush(Color.FromArgb(0xF0, 0x42, 0x35, 0x35))), 1.0));
    private static readonly Pen CrestPen = Freeze(new Pen(Freeze(new SolidColorBrush(Color.FromArgb(0x95, 0xFF, 0xFF, 0xFF))), 1.0));
    private static readonly SolidColorBrush ErrorBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xFF, 0x4D, 0x4F)));

    public LiquidProgressBar()
    {
        Height = 14;
        SnapsToDevicePixels = true;
        UseLayoutRounding = true;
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
        var trackClip = new RectangleGeometry(new Rect(1, 1, Math.Max(0, w - 2), Math.Max(0, h - 2)), Math.Max(0, r - 1), Math.Max(0, r - 1));

        // Crisp recessed track background
        dc.DrawRoundedRectangle(TrackBrush, null, trackRect, r, r);

        dc.PushClip(trackClip);

        // Subtle recessed top edge inside track
        dc.DrawLine(TrackInnerShadowPen, new Point(r, 1.0), new Point(w - r, 1.0));

        double progress = Math.Clamp(Value / 100.0, 0.0, 1.0);
        if (progress > 0.002)
        {
            double fillW = Math.Max(h * 0.65, progress * (w - 2));
            bool animateWave = IsActive && !ReducedMotion && progress > 0.01 && progress < 0.996;

            // Tight leading-edge tint (refined, never muddy)
            if (!IsError)
            {
                Color edgeColor = InterpolateBrandColor(progress);
                double edgeX = Math.Min(w, fillW + 1);
                var glowBrush = new RadialGradientBrush(
                    Color.FromArgb(0x2E, edgeColor.R, edgeColor.G, edgeColor.B),
                    Color.FromArgb(0x00, edgeColor.R, edgeColor.G, edgeColor.B))
                {
                    Center = new Point(edgeX / w, 0.5),
                    GradientOrigin = new Point(edgeX / w, 0.5),
                    RadiusX = 0.075,
                    RadiusY = 1.1
                };
                dc.DrawRectangle(glowBrush, null, new Rect(0, 0, w, h));
            }

            // Build crisp fill geometry
            Geometry fillGeom = animateWave
                ? BuildWaveFillGeometry(fillW + 1, h, _phase)
                : new RectangleGeometry(new Rect(1, 1, fillW, Math.Max(0, h - 2)), progress >= 0.998 ? r - 1 : r * 0.45, r * 0.45);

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
                fillBrush = new LinearGradientBrush(new GradientStopCollection
                {
                    new(NvidiaGreen, 0.0),
                    new(MidChartreuse, 0.32),
                    new(MidAmber, 0.55),
                    new(Color.FromRgb(0xED, 0x3A, 0x1E), 0.78),
                    new(RadeonRed, 1.0)
                }, new Point(0, 0), new Point(w, 0))
                { MappingMode = BrushMappingMode.Absolute };
            }

            dc.DrawGeometry(fillBrush, null, fillGeom);

            dc.PushClip(fillGeom);
            // Tight, clean sheen pass
            if (!ReducedMotion && (IsActive || progress >= 0.999))
            {
                double shimmerOffset = IsActive ? ((_phase * 0.14) % 1.35) - 0.18 : 0.72;
                var sheen = new LinearGradientBrush(new GradientStopCollection
                {
                    new(Color.FromArgb(0x00, 0xFF, 0xFF, 0xFF), 0.0),
                    new(Color.FromArgb(0x22, 0xFF, 0xFF, 0xFF), 0.5),
                    new(Color.FromArgb(0x00, 0xFF, 0xFF, 0xFF), 1.0)
                }, new Point(shimmerOffset - 0.12, 0), new Point(shimmerOffset + 0.12, 1));
                dc.DrawRectangle(sheen, null, new Rect(0, 0, Math.Min(w, fillW + 4), h));
            }

            // Crisp upper specular band
            var topHighlight = new LinearGradientBrush(
                Color.FromArgb(0x32, 0xFF, 0xFF, 0xFF),
                Color.FromArgb(0x00, 0xFF, 0xFF, 0xFF),
                new Point(0, 0), new Point(0, 1));
            dc.DrawRectangle(topHighlight, null, new Rect(1, 1, Math.Min(w, fillW + 4), (h - 2) * 0.42));

            // Sharp 1px leading edge crest line while active
            if (animateWave && !IsError)
                dc.DrawGeometry(null, CrestPen, BuildWaveCrest(fillW + 1, h, _phase));

            dc.Pop(); // fillGeom clip
        }

        dc.Pop(); // trackClip

        // Sharp outer border on top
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
        double w1 = Math.Sin(ny * Math.PI * 2.0 + phase) * 1.4;
        double w2 = Math.Sin(ny * Math.PI * 4.0 - phase * 1.4) * 0.55;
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
