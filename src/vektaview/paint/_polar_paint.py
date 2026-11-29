"""Painting of PolarAxes: rings, spokes, axis lines and labels. The card behind them comes from PolarAxes._insets."""
import math

TICK_SIZE, LABEL_SIZE, TITLE_SIZE = 12, 14, 16


def draw_polar(p, ax, a):
    """p is the Painter. Pixel y grows downwards, so a point at angle t is (cx + R cos t, cy - R sin t)."""
    lim = (0, 0, p.W, p.H)
    color = p._color(ax.color)
    L, B, R, T = ax.rect
    (px0, py0), (px1, py1) = p.to_px(L, T), p.to_px(R, B)
    cx, cy = float(px0 + px1) / 2, float(py0 + py1) / 2
    Rpx = float(px1 - px0) / 2
    s = Rpx / ax.r_max
    rings, thetas = ax.r_ticks(), ax.theta_ticks()
    ang = [math.radians(t) if ax.degrees else float(t) for t in thetas]
    if ax.grid:
        for r in rings:
            p.ring(cx, cy, float(r) * s, 1, color, 0.22 * a, lim)
        for t in ang:
            p.polyline([cx, cx + Rpx * math.cos(t)], [cy, cy - Rpx * math.sin(t)], 1, color, 0.18 * a, lim)
    p.ring(cx, cy, Rpx, 1.5, color, 0.75 * a, lim)                     # the rim
    if ax.outline:
        p.polyline([px0, px1, px1, px0, px0], [py0, py0, py1, py1, py0], 1, color, a, lim)
    if ax.axis:
        p.polyline([cx - Rpx, cx + Rpx], [cy, cy], 1.5, color, a, lim)
        p.polyline([cx, cx], [cy + Rpx, cy - Rpx], 1.5, color, a, lim)
    if ax.title:
        p.text(ax.title, cx, py0 - 8, TITLE_SIZE, color, a, lim, anchor=(0.5, 1.0), bold=True)
    if not ax.show_ticks:
        return
    for r in rings:                                                    # ring values just under the theta = 0 spoke
        p.text(p._fmt(float(r)), cx + float(r) * s, cy + 4, TICK_SIZE, color, a, lim, anchor=(0.5, 0.0))
    for th, t in zip(thetas, ang):                                     # angle labels just inside the rim
        x, y = cx + (Rpx - 20) * math.cos(t), cy - (Rpx - 20) * math.sin(t)
        if abs(math.sin(t)) < 0.05:
            y -= 11                                                    # keep off the horizontal axis line
        if abs(math.cos(t)) < 0.05:
            x += 14                                                    # keep off the vertical axis line
        p.text(ax.theta_label(float(th)), x, y, TICK_SIZE, color, 0.6 * a, lim)
    label = " ".join(v for v in (ax.r_label, f"[{ax.r_unit}]" if ax.r_unit else None) if v)
    if label:
        p.text(label, cx + Rpx, cy + 22, LABEL_SIZE, color, a, lim, anchor=(1.0, 0.0))
