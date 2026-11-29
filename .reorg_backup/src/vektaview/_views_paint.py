"""Painting of the tab strip and of the drag overlay. Reads the ViewManager; owns no state except a cached drag layer.

Performance note. The painter records every item each frame and fingerprints it (Painter._k) to find what changed, so
the cost of a frame grows with the NUMBER of items, not with their pixels. The dotted drop outlines are therefore not
drawn as hundreds of tiny dash polylines: they are rasterised once per geometry into pixel lists (a "sparse" layer, the
same primitive a Trace uses) and replayed as one cheap item per outline.
"""
import math
import numpy as np
from ._widget_paint import CARD_R, mix

R_TAB, R_FLARE, TEXT_SIZE = 9.0, 8.0, 12
DASH_ON, DASH_OFF, DOT_THICKNESS = 5.0, 4.0, 1.6


def _arc(cx, cy, r, a0, a1, n=8):
    """Points of a circular arc from angle a0 to a1 (degrees, screen coordinates: y grows downwards)."""
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]


def _selected_tab(x0, y0, x1, y1):
    """Outline of the selected tab: rounded on top, flowing into the card below with a concave flare on the right.
    It reaches CARD_R below the card's top edge so it also covers the card's rounded top-left corner."""
    top = y0 + 4
    pts = [(x0, y1 + CARD_R)]
    pts += _arc(x0 + R_TAB, top + R_TAB, R_TAB, 180, 270)
    pts += _arc(x1 - R_TAB, top + R_TAB, R_TAB, 270, 360)
    pts += _arc(x1 + R_FLARE, y1 - R_FLARE, R_FLARE, 180, 90)
    pts += [(x1 + R_FLARE, y1 + 2)]
    return [p[0] for p in pts], [p[1] for p in pts]


def _rounded_path(x0, y0, x1, y1, r, n=6):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        pts += _arc(cx, cy, r, a0, a0 + 90, n)
    pts.append(pts[0])
    return pts


def dashes(pts, on=DASH_ON, off=DASH_OFF):
    """Split a polyline into dashes of length `on` separated by gaps of length `off` (measured along the line)."""
    out, cur, drawing, left = [], [pts[0]], True, on
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        seg = math.hypot(bx - ax, by - ay)
        if seg == 0:
            continue
        pos = 0.0
        while seg - pos > left:
            pos += left
            t = pos / seg
            q = (ax + (bx - ax) * t, ay + (by - ay) * t)
            if drawing:
                cur.append(q)
                out.append(cur)
                cur = []
            else:
                cur = [q]
            drawing = not drawing
            left = on if drawing else off
        left -= seg - pos
        if drawing:
            cur.append((bx, by))
    if drawing and len(cur) > 1:
        out.append(cur)
    return out


def _dotted_rect(p, x0, y0, x1, y1, r, color, thickness, lim):
    """A few dozen small items: fine for the one tab that is being dragged. The big drop outlines use DragLayer."""
    for d in dashes(_rounded_path(x0 + 1, y0 + 1, x1 - 1, y1 - 1, r)):
        p.polyline([q[0] for q in d], [q[1] for q in d], thickness, color, 1.0, lim)


class DragLayer:
    """Dotted outlines rasterised once for a given geometry: per outline, the pixels it covers (the coverage is shared)."""

    def __init__(self, p, zones_px):
        self.key = DragLayer.key_of(p, zones_px)
        s, half = p.scale, DOT_THICKNESS * p.scale / 2
        self.cov = np.zeros((p.ph, p.pw), np.float32)
        self.pix = {}
        for name, (x0, y0, x1, y1) in zones_px.items():
            r = 12.0 if name != "strip" else 8.0
            pts = np.array(_rounded_path(x0 + 1, y0 + 1, x1 - 1, y1 - 1, r)) * s            # the continuous outline, device pixels
            x_lo, x_hi = max(int(pts[:, 0].min() - half - 3), 0), min(int(pts[:, 0].max() + half + 4), p.pw)
            y_lo, y_hi = max(int(pts[:, 1].min() - half - 3), 0), min(int(pts[:, 1].max() + half + 4), p.ph)
            p._stroke_cov(self.cov, 0, 0, pts[:, 0], pts[:, 1], half)                      # one call for the whole outline
            ys, xs = np.nonzero(self.cov[y_lo:y_hi, x_lo:x_hi] > 0)
            ys, xs = ys + y_lo, xs + x_lo
            A, D = pts[:-1], pts[1:] - pts[:-1]                                              # dash pattern: arclength of the nearest outline point
            L = np.hypot(D[:, 0], D[:, 1])
            ok = L > 1e-9
            A, D, L = A[ok], D[ok], L[ok]
            cum = np.concatenate([[0.0], np.cumsum(L)[:-1]])
            rel = np.column_stack([xs + 0.5, ys + 0.5])[:, None, :] - A[None, :, :]
            t = np.clip((rel * D[None]).sum(-1) / (L ** 2)[None], 0, 1)
            nearest = ((rel - t[..., None] * D[None]) ** 2).sum(-1).argmin(1)
            arclength = cum[nearest] + t[np.arange(len(nearest)), nearest] * L[nearest]
            keep = (arclength % ((DASH_ON + DASH_OFF) * s)) < DASH_ON * s
            self.pix[name] = (ys[keep].astype(np.int32), xs[keep].astype(np.int32))
        np.minimum(self.cov, 1.0, out=self.cov)

    @staticmethod
    def key_of(p, zones_px):
        return (tuple(sorted(zones_px.items())), p.scale, p.pw, p.ph)


def _glyph(p, x, y, slot, color, lim):
    """A 12 x 9 icon of the window with the slot of this view filled (nothing filled for a tab)."""
    p.polyline([x, x + 12, x + 12, x, x], [y, y, y + 9, y + 9, y], 1, color, 1.0, lim)
    fills = {"main": (0, 0, 6, 9), "top": (6, 0, 6, 4.5), "bottom": (6, 4.5, 6, 4.5)}
    if slot == "main" and p.window.views._arr.shape == "big":
        fills["main"] = (0, 0, 12, 9)
    if slot in fills:
        dx, dy, w, h = fills[slot]
        p._fill(x + dx, y + dy, x + dx + w, y + dy + h, color, 1.0, 0, lim)


def _px_rect(p, rect):
    l, b, r, t = rect
    (x0, y0), (x1, y1) = p.to_px(l, t), p.to_px(r, b)
    return float(x0), float(y0), float(x1), float(y1)


def draw_strip(p, vm):
    lim = (0, 0, p.W, p.H)
    pal = p._palette()
    bg, fg = tuple(p.window.background), tuple(p.window.foreground)
    shown_fill, hidden_fill, hover_fill = mix(bg, fg, 0.05), mix(bg, fg, 0.03), mix(bg, fg, 0.09)
    dragged = vm.drag["view"] if vm.drag is not None else None
    for view, rect in vm.tab_rects():
        x0, y0, x1, y1 = _px_rect(p, rect)
        slot = vm._arr.slot_of(view)
        if view is dragged:                                             # the tab being dragged leaves a dotted gap
            _dotted_rect(p, x0, y0 + 6, x1, y1 - 3, 8, mix(bg, fg, 0.35), 1.0, lim)
            continue
        selected = vm.is_main(view)
        if selected:
            xs, ys = _selected_tab(x0, y0, x1, y1)
            p.polygon(xs, ys, pal["panel"], 1.0, lim)
            color = pal["fg"]
        else:
            fill = hover_fill if vm.hover is view else (shown_fill if slot is not None else hidden_fill)
            p._fill(x0, y0 + 7, x1, y1 - 3, fill, 1.0, 8, lim)
            color = pal["fg"] if vm.hover is view else pal["dim"]
        _glyph(p, x0 + vm.TAB_PAD, (y0 + y1) / 2 - 3, slot, pal["accent"] if selected else color, lim)
        p.text(view.title, x0 + vm.TAB_PAD + vm.GLYPH_W, (y0 + y1) / 2 + 2, TEXT_SIZE, color, 1.0, lim,
               anchor=(0.0, 0.5), bold=selected)


def draw_drag(p, vm):
    """While a tab is dragged: gray dotted outlines on every possible drop, the accent colour (no fill) on the hot one."""
    d = vm.drag
    if d is None:
        return
    lim = (0, 0, p.W, p.H)
    pal = p._palette()
    bg, fg = tuple(p.window.background), tuple(p.window.foreground)
    gray = mix(bg, fg, 0.45)
    rects = dict(vm.zones())
    if vm._arr.slot_of(d["view"]) is not None:
        rects["strip"] = vm.strip
    zones_px = {name: _px_rect(p, rect) for name, rect in rects.items()}
    layer = getattr(vm, "_drag_layer", None)
    if layer is None or layer.key != DragLayer.key_of(p, zones_px):     # rebuilt only when the geometry changes (resize)
        layer = vm._drag_layer = DragLayer(p, zones_px)
    for name, (ys, xs) in layer.pix.items():
        color = pal["accent"] if d["hot"] == name else gray            # the hot outline only changes colour: no re-raster
        p.sparse((hash(layer.key), name, tuple(color)), layer.cov, ys, xs, color, 1.0)
    gx, gy = p.to_px(d["x"], d["y"])                                    # the ghost tab follows the cursor
    gx, gy = float(gx) - 10, float(gy) - 14
    w = vm.tab_width(d["view"])
    p._fill(gx, gy, gx + w, gy + 28, pal["panel"], 1.0, 8, lim)
    p._stroke(gx, gy, gx + w, gy + 28, pal["accent"], 1.4, 8, lim)
    _glyph(p, gx + vm.TAB_PAD, gy + 9.5, vm._arr.slot_of(d["view"]), pal["accent"], lim)
    p.text(d["view"].title, gx + vm.TAB_PAD + vm.GLYPH_W, gy + 15, TEXT_SIZE, pal["fg"], 1.0, lim, anchor=(0.0, 0.5), bold=True)
