using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace Yotei;

/// The wind that answers the Play button: ginkgo leaves cross the window once.
public class Gust : Control
{
    internal static readonly Geometry Leaf = Geometry.Parse("M20 38C19 31 18 28 17 25 11 26 4 22 1 15 6 8 13 4 19 3L20 9 22 3C29 4 35 9 39 16 35 23 28 26 21 25 21 29 21 33 22 38z");
    static readonly IBrush Colour = new SolidColorBrush(Color.Parse("#E9A00C"));
    record struct Flight(double Size, double Top, double Time, double Wait, double Fall, double Turn);
    Flight[] leaves = [];
    TimeSpan? begin;
    double at;

    public Gust() => IsHitTestVisible = false;

    public void Blow()
    {
        if (!Motion.On || TopLevel.GetTopLevel(this) is not { } top) return;
        var running = leaves.Length != 0;
        var r = Random.Shared;
        leaves = Enumerable.Range(0, 22).Select(_ => new Flight(18 + r.NextDouble() * 46, r.NextDouble() * 0.9, 1.1 + r.NextDouble() * 1.1, r.NextDouble() * 0.6, r.NextDouble() * 0.34 - 0.2, r.NextDouble() * 900 - 300)).ToArray();
        begin = null;
        at = 0;
        if (!running) top.RequestAnimationFrame(Step);
    }
    void Step(TimeSpan now)
    {
        at = (now - (begin ??= now)).TotalSeconds;
        if (at > 2.8 || !Motion.On) { leaves = []; begin = null; }
        InvalidateVisual();
        if (leaves.Length > 0) TopLevel.GetTopLevel(this)?.RequestAnimationFrame(Step);
    }
    public override void Render(DrawingContext context)
    {
        foreach (var f in leaves)
        {
            var t = Math.Clamp((at - f.Wait) / f.Time, 0, 1);
            if (t is <= 0 or >= 1) continue;
            t = t * t * (3 - 2 * t);
            var place = Matrix.CreateTranslation(-20, -20) * Matrix.CreateScale(f.Size / 40, f.Size / 40) * Matrix.CreateRotation(f.Turn * t * Math.PI / 180)
                * Matrix.CreateTranslation(Bounds.Width * (1.26 * t - 0.12), Bounds.Height * (f.Top + f.Fall * t));
            using (context.PushTransform(place)) context.DrawGeometry(Colour, null, Leaf);
        }
    }
}

/// Six ginkgo leaves that float gently around the update dialog while it is visible.
public class DialogLeaves : Control
{
    static readonly IBrush Gold = new SolidColorBrush(Color.Parse("#F2B01E")).ToImmutable();
    static readonly IBrush Deep = new SolidColorBrush(Color.Parse("#D99508")).ToImmutable();
    static readonly IPen Vein = new Pen(new SolidColorBrush(Color.Parse("#3C765000")), 0.8).ToImmutable();

    // Normalized offsets from the card edge (-0.5..0.5 is the card box), size, base turn, tilt, deep tint, float phase & speed.
    static readonly (double X, double Y, double Size, double Turn, double Tilt, bool Deep, double Phase, double Speed)[] Leaves =
    [
        (-0.50, -0.52, 46, -28, 0.90, false, 0.0, 1.05),
        ( 0.42, -0.55, 32,  42, 0.78, true,  1.2, 0.92),
        (-0.55,  0.08, 26, -112, 0.85, true, 2.4, 1.18),
        ( 0.53, -0.08, 40,  72, 0.74, false, 3.6, 0.86),
        (-0.36,  0.56, 30, -148, 0.82, false, 4.7, 1.12),
        ( 0.52,  0.50, 44,  24, 0.88, false, 5.5, 0.96),
    ];

    TimeSpan? begin;
    double at;
    bool active;

    public DialogLeaves()
    {
        IsHitTestVisible = false;
        ClipToBounds = false;
    }

    public void Start()
    {
        if (active) return;
        active = true;
        begin = null;
        at = 0;
        InvalidateVisual();
        if (Motion.On && TopLevel.GetTopLevel(this) is { } top) top.RequestAnimationFrame(Step);
    }

    public void Stop()
    {
        active = false;
        begin = null;
    }

    protected override void OnDetachedFromVisualTree(VisualTreeAttachmentEventArgs e)
    {
        Stop();
        base.OnDetachedFromVisualTree(e);
    }

    void Step(TimeSpan now)
    {
        if (!active || !IsEffectivelyVisible || !Motion.On) { Stop(); InvalidateVisual(); return; }
        at = (now - (begin ??= now)).TotalSeconds;
        InvalidateVisual();
        TopLevel.GetTopLevel(this)?.RequestAnimationFrame(Step);
    }

    public override void Render(DrawingContext context)
    {
        var (w, h) = Bounds.Size;
        if (w <= 0 || h <= 0) return;
        var moving = active && Motion.On;
        // Soft settle-in on open (0 -> 1 over 0.45s).
        var enter = moving ? Math.Clamp(at / 0.45, 0, 1) : 1;
        enter = 1 - Math.Pow(1 - enter, 3);
        foreach (var l in Leaves)
        {
            var t = moving ? at * l.Speed + l.Phase : 0;
            var dx = moving ? Math.Sin(t * 1.1) * 6 : 0;
            var dy = moving ? Math.Cos(t * 0.85) * 7 - (1 - enter) * 14 : 0;
            var turn = l.Turn + (moving ? Math.Sin(t * 0.95) * 12 : 0);
            var scale = l.Size / 40 * (0.75 + 0.25 * enter);
            var x = (0.5 + l.X) * w + dx;
            var y = (0.5 + l.Y) * h + dy;
            var place = Matrix.CreateTranslation(-20, -20) * Matrix.CreateScale(scale * l.Tilt, scale)
                * Matrix.CreateRotation(turn * Math.PI / 180) * Matrix.CreateTranslation(x, y);
            using (context.PushOpacity(enter))
            using (context.PushTransform(place))
            {
                context.DrawGeometry(l.Deep ? Deep : Gold, null, Gust.Leaf);
                if (l.Size >= 30) foreach (var vx in new[] { 6.0, 13, 27, 34 }) context.DrawLine(Vein, new(20, 25), new(vx, 13 - Math.Abs(vx - 20) * -0.15));
            }
        }
    }
}
