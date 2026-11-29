"""CPU rasteriser: turns the scene (objects, widgets) into pixels in a BGRA buffer.

Every frame the painter *records* a display list per object (cheap), compares it with the previous frame
item by item, and re-rasterises only the dirty rectangles. A resize or a canvas swap redraws everything.
"""
import math
import time
import numpy as np
from ..core import _text
from ._widget_paint import CARD_R, WidgetPaint
from ..core.colors import parse_color
from ..d2.functions import Graph, Plot
from ..d2.polar import PolarAxes
from ._polar_paint import draw_polar
from ..d2.objects import Object, Arc, Arrow, Bezier, Box, Circle, Dot, Ellipse, Label, Line, Polygon, Rectangle, Text, Vector
from ..d2.systems import Axes, CARD_EDGE, CARD_PAD, LABEL_SIZE, TICK_LEN, TICK_SIZE, TITLE_SIZE
from ..d2.trace import Trace
from ..d3.scene3d import Scene3D, BUTTONS
from ..d2.dots import Dots, stamp
from ._views_paint import draw_drag, draw_strip

LEGEND_SIZE, FPS_SIZE = 12, 12
SMALL = 24      # polyline segments whose box fits in SMALL x SMALL pixels are rasterised in one batch


class _Rec:
    """Display list of one object: items, their signatures, and (lazily computed) pixel boxes."""
    __slots__ = ("key", "scene", "items", "sigs", "bbs", "deltas", "bbox")


_UNSET = object()


class _FrameCache:
    def __init__(self):
        self.size = self.bg = self.target = None
        self.objs = []
        self.stats = {}


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _touch(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _merge(rects):
    rects, out = list(rects), []
    while rects:
        r = rects.pop()
        changed = True
        while changed:
            changed = False
            for q in rects[:]:
                if _touch(r, q):
                    r = _union(r, q)
                    rects.remove(q)
                    changed = True
        out.append(r)
    return out


class Painter(WidgetPaint):
    FULL_REDRAW_FRACTION = 0.5

    def __init__(self, canvas, window):
        self.canvas, self.window = canvas, window
        self.buf = canvas.buffer
        self.ph, self.pw = self.buf.shape[:2]
        self.scale = float(getattr(window, "scale", 1.0)) or 1.0
        self.W, self.H = self.pw / self.scale, self.ph / self.scale
        self._items, self._sigs, self._bbs, self._deltas = [], [], [], []
        self.scene_changed = True

    # ------------------------------------------------------------------ frame driver
    def draw(self):
        """Redraw only what changed since the previous frame (dirty rectangles); returns True if pixels changed."""
        win = self.window
        win._ensure_layout()
        cache = getattr(win, "_frame_cache", None)
        if not isinstance(cache, _FrameCache):
            cache = win._frame_cache = _FrameCache()
        bg = tuple(win.background)
        target = self.buf
        recs = []

        def record(key, scene, fn, *args):
            self._items, self._sigs, self._bbs, self._deltas = [], [], [], []
            fn(*args)
            r = _Rec()
            r.key, r.scene, r.items, r.sigs, r.bbs, r.deltas = key, scene, self._items, self._sigs, self._bbs, self._deltas
            r.bbox = _UNSET
            recs.append(r)

        t0 = time.perf_counter()
        record(-3, False, self._graph_cards)                    # neutral cards behind the graphs (below every object)
        record(-5, False, self._view_strip)                     # the tab strip, flowing into the main card
        for o in win.draw_order():
            record(id(o), True, self._draw_object, o)
        record(-4, False, self._grid_buttons)                   # the Recenter pills sit above everything drawn in the grids
        record(-7, False, self._scene_buttons)                  # the Reset pill of the 3D scenes
        for key, fn in self._widget_items():
            record(key, False, fn)
        record(-6, False, self._view_drag)                      # while a tab is dragged: drop outlines and the ghost tab, on top of everything
        t_rec = time.perf_counter() - t0

        size = (self.pw, self.ph, self.scale)
        keys = [r.key for r in recs]
        full = (cache.target is not target or cache.size != size or cache.bg != bg or len(set(keys)) != len(keys))
        rects, scene = [], True
        if not full:
            res = self._diff(cache.objs, recs)
            if res is None:
                full = True
            else:
                rects, scene = res
                rects = _merge(rects)
                if sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects) > self.FULL_REDRAW_FRACTION * self.pw * self.ph:
                    full = True
        self.scene_changed = full or scene
        fill = (bg[2], bg[1], bg[0], 255)
        if full:
            target[:] = fill
            for r in recs:
                for item in r.items:
                    self._replay_item(item, None)
            n_rects, changed = 0, True
        else:
            changed = bool(rects)
            n_rects = len(rects)
            boxes = np.array([self._rec_bbox(r) or (1, 1, 0, 0) for r in recs], dtype=np.int64).reshape(-1, 4)
            for R in rects:
                target[R[1]:R[3], R[0]:R[2]] = fill
                hit = np.flatnonzero((boxes[:, 0] <= R[2]) & (boxes[:, 2] >= R[0]) & (boxes[:, 1] <= R[3]) & (boxes[:, 3] >= R[1]))
                for ri in hit:                              # only the records whose box touches this dirty rectangle
                    r = recs[ri]
                    for j, item in enumerate(r.items):
                        bb = self._bb(r, j)
                        if bb is not None and _touch(bb, R):
                            self._replay_item(item, R)
        cache.size, cache.bg, cache.target, cache.objs = size, bg, target, recs
        cache.stats = dict(n=len(recs), full=full, rects=n_rects, record_ms=t_rec * 1000,
                           area=sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects))
        self.buf = target
        return changed

    def _diff(self, old, new):
        """Dirty rectangles (device px) between two frames, or None if a full redraw is needed."""
        oldmap = {r.key: r for r in old}
        newkeys = {r.key for r in new}
        common = [r.key for r in old if r.key in newkeys]
        if common != [r.key for r in new if r.key in oldmap]:
            return None
        rects, scene = [], False
        for r in new:
            o = oldmap.get(r.key)
            if o is None:
                scene |= r.scene
                rects.extend(self._all_bbs(r))
            elif o.sigs == r.sigs:
                r.bbs, r.bbox = o.bbs, o.bbox                  # identical: reuse the boxes already computed
            else:
                scene |= r.scene
                for j in range(min(len(o.sigs), len(r.sigs))):  # reuse boxes of items that did not change
                    if o.sigs[j] == r.sigs[j]:
                        r.bbs[j] = o.bbs[j]
                self._diff_items(o, r, rects)
        for o in old:
            if o.key not in newkeys:
                scene |= o.scene
                rects.extend(self._all_bbs(o))
        return rects, scene

    def _diff_items(self, o, r, rects):
        for j in range(max(len(o.sigs), len(r.sigs))):
            so = o.sigs[j] if j < len(o.sigs) else None
            sn = r.sigs[j] if j < len(r.sigs) else None
            if so == sn:
                continue
            bo = self._bb(o, j) if j < len(o.items) else None
            bn = self._bb(r, j) if j < len(r.items) else None
            if (so and sn and so[0] == "sparse" and sn[0] == "sparse" and r.deltas[j] is not None
                    and so[1][0] == sn[1][0] and so[1][4:] == sn[1][4:]):
                rects.append(r.deltas[j])               # append-only growth: only the new part is dirty
                continue
            rects.extend(b for b in (bo, bn) if b)

    def _bb(self, r, j):
        b = r.bbs[j]
        if b is _UNSET:
            name, args = r.items[j]
            if name == "sparse":
                ys, xs = args[1], args[2]
                b = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None
            else:
                b = self._item_bbox(name, args)
            r.bbs[j] = b
        return b

    def _rec_bbox(self, r):
        if r.bbox is _UNSET:
            box = None
            for j in range(len(r.items)):
                b = self._bb(r, j)
                if b is not None:
                    box = b if box is None else _union(box, b)
            r.bbox = box
        return r.bbox

    def _all_bbs(self, r):
        return [b for b in (self._bb(r, j) for j in range(len(r.items))) if b]

    def _replay_item(self, item, R):
        name, args = item
        if name == "sparse":
            cov, ys, xs, color, alpha = args
            if R is not None:
                m = (xs >= R[0]) & (xs < R[2]) & (ys >= R[1]) & (ys < R[3])
                ys, xs = ys[m], xs[m]
            if len(ys):
                self._r_sparse(cov, ys, xs, color, alpha)
            return
        getattr(self, "_r_" + name)(*self._device(name, args, R))

    def _item_bbox(self, name, a):
        """Device-pixel box (x0, y0, x1, y1) that the item can touch, or None if it draws nothing."""
        s = self.scale
        if name == "frame":
            x, y, img, L = a
            x0, y0, x1, y1 = max(x, L[0]), max(y, L[1]), min(x + img.shape[1], L[2]), min(y + img.shape[0], L[3])
            return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None
        if name == "image":
            x, y, _rgb, cov, _al, L = a
            x0, y0, x1, y1 = max(x, L[0]), max(y, L[1]), min(x + cov.shape[1], L[2]), min(y + cov.shape[0], L[3])
            return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None
        if name == "disc":
            cx, cy, r = a[0] * s, a[1] * s, a[2] * s
            bb, lim = (cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2), a[5]
        elif name == "ring":
            cx, cy, r, t = a[0] * s, a[1] * s, a[2] * s, a[3] * s
            bb, lim = (cx - r - t - 2, cy - r - t - 2, cx + r + t + 2, cy + r + t + 2), a[6]
        elif name in ("polyline", "polygon"):
            xs, ys = np.asarray(a[0], float), np.asarray(a[1], float)
            fin = np.isfinite(xs) & np.isfinite(ys)
            if not fin.any():
                return None
            pad = (a[2] * s / 2 + 3) if name == "polyline" else 3
            bb = (xs[fin].min() * s - pad, ys[fin].min() * s - pad, xs[fin].max() * s + pad, ys[fin].max() * s + pad)
            lim = a[5] if name == "polyline" else a[4]
        elif name == "rrect":
            bb, lim = (a[0] * s - 2, a[1] * s - 2, a[2] * s + 2, a[3] * s + 2), a[7]
        elif name == "rstroke":
            pad = a[5] * s / 2 + 3
            bb, lim = (a[0] * s - pad, a[1] * s - pad, a[2] * s + pad, a[3] * s + pad), a[8]
        elif name == "text":
            st, x, y, size, _c, _a, lim, anchor, bold, rotate = a
            if not st:
                return None
            w, h = _text.measure(st, max(1, int(round(size * s))), bold)
            if rotate:
                w, h = h, w
            x0, y0 = x * s - anchor[0] * w, y * s - anchor[1] * h
            bb = (x0 - 2, y0 - 2, x0 + w + 2, y0 + h + 2)
        elif name == "cloud":
            x, y, r, _cols, _single, _al, lim = a
            fin = np.isfinite(x) & np.isfinite(y)
            if not fin.any():
                return None
            pad = float(r[fin].max()) * s + 2
            bb = (x[fin].min() * s - pad, y[fin].min() * s - pad, x[fin].max() * s + pad, y[fin].max() * s + pad)
        else:
            return (0, 0, self.pw, self.ph)
        L = self._px_lim(lim)
        x0, y0 = max(int(math.floor(bb[0])), L[0]), max(int(math.floor(bb[1])), L[1])
        x1, y1 = min(int(math.ceil(bb[2])), L[2]), min(int(math.ceil(bb[3])), L[3])
        return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None

    # ------------------------------------------------------------------ display-list recording (DIP -> device at replay)
    def _px_lim(self, lim):
        s = self.scale
        return (max(0, int(math.floor(lim[0] * s))), max(0, int(math.floor(lim[1] * s))),
                min(self.pw, int(math.ceil(lim[2] * s))), min(self.ph, int(math.ceil(lim[3] * s))))

    def _device(self, name, a, R=None):
        s = self.scale

        def L(lim):
            l = self._px_lim(lim)
            return l if R is None else (max(l[0], R[0]), max(l[1], R[1]), min(l[2], R[2]), min(l[3], R[3]))
        if name == "disc":
            cx, cy, r, col, al, lim = a
            return cx * s, cy * s, r * s, col, al, L(lim)
        if name == "ring":
            cx, cy, r, t, col, al, lim = a
            return cx * s, cy * s, r * s, t * s, col, al, L(lim)
        if name == "polyline":
            xs, ys, t, col, al, lim = a
            return np.asarray(xs, float) * s, np.asarray(ys, float) * s, t * s, col, al, L(lim)
        if name == "polygon":
            xs, ys, col, al, lim = a
            return np.asarray(xs, float) * s, np.asarray(ys, float) * s, col, al, L(lim)
        if name == "rrect":
            x0, y0, x1, y1, r, col, al, lim = a
            return x0 * s, y0 * s, x1 * s, y1 * s, r * s, col, al, L(lim)
        if name == "rstroke":
            x0, y0, x1, y1, r, t, col, al, lim = a
            return x0 * s, y0 * s, x1 * s, y1 * s, r * s, t * s, col, al, L(lim)
        if name == "text":
            st, x, y, size, col, al, lim, anchor, bold, rotate = a
            return st, x * s, y * s, max(1, int(round(size * s))), col, al, L(lim), anchor, bold, rotate
        if name == "cloud":
            x, y, r, cols, single, al, lim = a
            return x * s, y * s, r * s, cols, single, al, L(lim)
        if name == "frame":
            x, y, img, lim = a
            if R is not None:
                lim = (max(lim[0], R[0]), max(lim[1], R[1]), min(lim[2], R[2]), min(lim[3], R[3]))
            return x, y, img, lim
        if name == "image":
            x, y, rgb, cov, al, lim = a
            if R is not None:
                lim = (max(lim[0], R[0]), max(lim[1], R[1]), min(lim[2], R[2]), min(lim[3], R[3]))
            return x, y, rgb, cov, al, lim
        return a

    @staticmethod
    def _k(a):
        """Hashable fingerprint of one draw argument (fast paths for plain numbers: this runs for every item, every frame)."""
        t = type(a)
        if t is float or t is int or t is str or t is bool or a is None:
            return a
        if t is np.ndarray:
            return a.tobytes()
        if t is list or t is tuple:
            return tuple([x if (type(x) is float or type(x) is int) else Painter._k(x) for x in a])
        if isinstance(a, (np.floating, np.integer)):
            return a.item()
        return a

    def _emit(self, name, *args):
        self._items.append((name, args))
        self._sigs.append((name, tuple([self._k(a) for a in args])))
        self._bbs.append(_UNSET)
        self._deltas.append(None)

    def disc(self, *a): self._emit("disc", *a)
    def ring(self, *a): self._emit("ring", *a)
    def polyline(self, *a): self._emit("polyline", *a)
    def polygon(self, *a): self._emit("polygon", *a)
    def rrect(self, *a): self._emit("rrect", *a)
    def rstroke(self, *a): self._emit("rstroke", *a)

    def text(self, *a, anchor=(0.5, 0.5), bold=False, rotate=False):
        self._emit("text", *a, anchor, bold, rotate)

    def sparse(self, key, cov, ys, xs, color, alpha, delta=None):
        """Pre-rasterised pixels (a Trace). `delta` = device box of what grew since last frame (append-only)."""
        self._items.append(("sparse", (cov, ys, xs, color, alpha)))
        self._sigs.append(("sparse", key))
        self._bbs.append(_UNSET)
        self._deltas.append(delta)

    def frame(self, key, x, y, img, lim):
        """A finished picture (BGRA uint8, device pixels) copied to (x, y). It is fingerprinted by `key`, not by its
        pixels, so a 3D scene that did not change costs nothing to compare."""
        self._items.append(("frame", (x, y, img, lim)))
        self._sigs.append(("frame", key))
        self._bbs.append(_UNSET)
        self._deltas.append(None)

    def to_px(self, x, y):
        return np.asarray(x, float) + self.W / 2, self.H / 2 - np.asarray(y, float)

    def _clip_system(self, obj):
        """The Axes / Grid that clips this object (see Object._clip_system), or None."""
        return obj._clip_system()

    def _clip_of(self, obj):
        system = self._clip_system(obj)
        if system is not None:
            L, B, R, T = system.rect
            x0, y0 = self.to_px(L, T)
            x1, y1 = self.to_px(R, B)
            return (max(0, int(math.floor(x0))), max(0, int(math.floor(y0))),
                    min(self.W, int(math.ceil(x1))), min(self.H, int(math.ceil(y1))))
        return (0, 0, self.W, self.H)

    def _color(self, value):
        return parse_color(value) if value is not None else tuple(self.window.foreground)

    @staticmethod
    def _text_wh(s, size, bold=False, rotate=False):
        w, h = _text.measure(s, size, bold)
        return (h, w) if rotate else (w, h)

    # ------------------------------------------------------------------ rasterisers (device pixels)
    @staticmethod
    def _box(xs, ys, pad, lim):
        x0 = max(int(math.floor(np.min(xs) - pad)), lim[0]); x1 = min(int(math.ceil(np.max(xs) + pad)), lim[2])
        y0 = max(int(math.floor(np.min(ys) - pad)), lim[1]); y1 = min(int(math.ceil(np.max(ys) + pad)), lim[3])
        return x0, y0, x1, y1

    def _blend(self, x0, y0, cov, color, alpha, lim):
        h, w = cov.shape
        X0, Y0 = max(x0, lim[0]), max(y0, lim[1])
        X1, Y1 = min(x0 + w, lim[2]), min(y0 + h, lim[3])
        if X0 >= X1 or Y0 >= Y1:
            return
        part = cov[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
        region = self.buf[Y0:Y1, X0:X1]
        if alpha >= 1.0 and part.min() >= 1.0:
            region[:, :, :3] = color[::-1]
            return
        src = np.array(color[::-1], np.float32)
        mask = part > 0
        n = int(np.count_nonzero(mask))
        if n == 0:
            return
        if n * 3 < part.size:                                   # sparse (lines): touch covered pixels only
            ys, xs = np.nonzero(mask)
            c = (part[ys, xs] * alpha)[:, None]
            dst = region[ys, xs, :3].astype(np.float32)
            region[ys, xs, :3] = (dst * (1 - c) + src * c + 0.5).astype(np.uint8)
        else:                                                   # dense (fills, text): whole box
            c = part[:, :, None] * alpha
            dst = region[:, :, :3].astype(np.float32)
            region[:, :, :3] = (dst * (1 - c) + src * c + 0.5).astype(np.uint8)

    def _r_disc(self, cx, cy, r, color, alpha, lim):
        x0, y0, x1, y1 = self._box([cx], [cy], r + 1, lim)
        if x0 >= x1 or y0 >= y1:
            return
        px = (np.arange(x0, x1) + 0.5 - cx)[None, :]
        py = (np.arange(y0, y1) + 0.5 - cy)[:, None]
        self._blend(x0, y0, np.clip(r + 0.5 - np.hypot(px, py), 0, 1).astype(np.float32), color, alpha, lim)

    def _r_ring(self, cx, cy, r, t, color, alpha, lim):
        x0, y0, x1, y1 = self._box([cx], [cy], r + t + 1, lim)
        if x0 >= x1 or y0 >= y1:
            return
        px = (np.arange(x0, x1) + 0.5 - cx)[None, :]
        py = (np.arange(y0, y1) + 0.5 - cy)[:, None]
        d = np.hypot(px, py)
        self._blend(x0, y0, np.clip(t / 2 + 0.5 - np.abs(d - r), 0, 1).astype(np.float32), color, alpha, lim)

    def _segment(self, cov, ox, oy, ax, ay, bx, by, half):
        """Max-coverage of one capsule (round caps) into cov, whose origin is window pixel (ox, oy)."""
        h, w = cov.shape
        x0 = max(int(math.floor(min(ax, bx) - half - 1)) - ox, 0)
        x1 = min(int(math.ceil(max(ax, bx) + half + 1)) - ox, w)
        y0 = max(int(math.floor(min(ay, by) - half - 1)) - oy, 0)
        y1 = min(int(math.ceil(max(ay, by) + half + 1)) - oy, h)
        if x0 >= x1 or y0 >= y1:
            return
        px = (np.arange(x0, x1) + (ox + 0.5))[None, :]
        py = (np.arange(y0, y1) + (oy + 0.5))[:, None]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0, 1) if L2 > 0 else 0.0
        d = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
        sub = cov[y0:y1, x0:x1]
        np.maximum(sub, np.clip(half + 0.5 - d, 0, 1), out=sub)

    def _segment_clipped(self, cov, ax, ay, bx, by, half, lim):
        """Same as _segment but cov spans the whole window and the work is clipped to lim (used by Trace)."""
        h, w = cov.shape
        x0 = max(int(math.floor(min(ax, bx) - half - 1)), lim[0]); x1 = min(int(math.ceil(max(ax, bx) + half + 1)), lim[2], w)
        y0 = max(int(math.floor(min(ay, by) - half - 1)), lim[1]); y1 = min(int(math.ceil(max(ay, by) + half + 1)), lim[3], h)
        if x0 >= x1 or y0 >= y1:
            return
        px = (np.arange(x0, x1) + 0.5)[None, :]
        py = (np.arange(y0, y1) + 0.5)[:, None]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0, 1) if L2 > 0 else 0.0
        d = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
        sub = cov[y0:y1, x0:x1]
        np.maximum(sub, np.clip(half + 0.5 - d, 0, 1), out=sub)

    def _stroke_cov(self, cov, ox, oy, rx, ry, half):
        """Accumulate the coverage of one polyline into cov (origin at window pixel ox, oy)."""
        h, w = cov.shape
        ax, ay, bx, by = rx[:-1] - ox, ry[:-1] - oy, rx[1:] - ox, ry[1:] - oy
        ex, ey = np.abs(bx - ax), np.abs(by - ay)
        pad = half + 1.0
        small = (ex + 2 * pad <= SMALL) & (ey + 2 * pad <= SMALL)
        for i in np.flatnonzero(~small):                        # long segments: one at a time
            self._segment(cov, 0, 0, ax[i], ay[i], bx[i], by[i], half)
        idx = np.flatnonzero(small)
        if idx.size == 0:
            return
        K = int(math.ceil(max(ex[idx].max(), ey[idx].max()) + 2 * pad)) + 1
        chunk = max(1, 400000 // (K * K))
        off = np.arange(K)
        flat = cov.reshape(-1)
        for s in range(0, idx.size, chunk):                     # short segments: all at once, shape (N, K, K)
            j = idx[s:s + chunk]
            a_x, a_y, b_x, b_y = ax[j, None, None], ay[j, None, None], bx[j, None, None], by[j, None, None]
            gx = np.floor(np.minimum(a_x, b_x) - pad).astype(np.int64) + off[None, None, :]
            gy = np.floor(np.minimum(a_y, b_y) - pad).astype(np.int64) + off[None, :, None]
            px, py = gx + 0.5, gy + 0.5
            dx, dy = b_x - a_x, b_y - a_y
            L2 = dx * dx + dy * dy
            t = np.clip(((px - a_x) * dx + (py - a_y) * dy) / np.where(L2 > 0, L2, 1.0), 0, 1)
            d = np.hypot(px - (a_x + t * dx), py - (a_y + t * dy))
            val = np.clip(half + 0.5 - d, 0, 1)
            ok = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h) & (val > 0)
            np.maximum.at(flat, (gy * w + gx)[ok], val[ok])

    def _r_polyline(self, xs, ys, thickness, color, alpha, lim):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        ok = np.isfinite(xs) & np.isfinite(ys)
        runs = [np.arange(len(xs))] if ok.all() else [r[ok[r]] for r in np.split(np.arange(len(xs)), np.flatnonzero(~ok))]
        half = thickness / 2
        for run in runs:
            if len(run) < 2:
                continue
            rx, ry = xs[run], ys[run]
            x0, y0, x1, y1 = self._box(rx, ry, half + 2, lim)
            if x0 >= x1 or y0 >= y1:
                continue
            cov = np.zeros((y1 - y0, x1 - x0), np.float32)
            self._stroke_cov(cov, x0, y0, rx, ry, half)
            self._blend(x0, y0, cov, color, alpha, lim)

    def _r_polygon(self, xs, ys, color, alpha, lim, SY=4):
        """Even-odd fill: exact horizontal coverage, SY sub-scanlines per pixel row."""
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        x0, y0, x1, y1 = self._box(xs, ys, 1, lim)
        if x0 >= x1 or y0 >= y1:
            return
        w, h = x1 - x0, y1 - y0
        ax, ay, bx, by = xs, ys, np.roll(xs, -1), np.roll(ys, -1)
        keep = ay != by                                         # horizontal edges never cross a scanline
        ax, ay, bx, by = ax[keep], ay[keep], bx[keep], by[keep]
        if ax.size < 2:
            return
        Y = (y0 + (np.arange(h * SY) + 0.5) / SY)[:, None]
        cond = (ay > Y) != (by > Y)
        xint = np.where(cond, ax + (Y - ay) * (bx - ax) / np.where(cond, by - ay, 1.0), np.inf)
        xint.sort(axis=1)
        cols = (x0 + np.arange(w, dtype=float))[None, :]
        acc = np.zeros((h * SY, w), np.float32)
        for k in range(int(cond.sum(axis=1).max()) // 2):       # one pass per inside-span (1 for convex shapes)
            L, R = xint[:, 2 * k], xint[:, 2 * k + 1]
            live = np.isfinite(R)
            if not live.any():
                break
            Lc = np.where(live, L, 0.0)[:, None]
            Rc = np.where(live, R, 0.0)[:, None]
            acc += np.clip(Rc - cols, 0, 1) - np.clip(Lc - cols, 0, 1)
        cov = acc.reshape(h, SY, w).mean(axis=1)
        self._blend(x0, y0, np.clip(cov, 0, 1).astype(np.float32), color, alpha, lim)

    def _sdf_rrect(self, x0, y0, x1, y1, r, pad, lim):
        bx0, by0 = max(int(math.floor(x0 - pad)), lim[0]), max(int(math.floor(y0 - pad)), lim[1])
        bx1, by1 = min(int(math.ceil(x1 + pad)), lim[2]), min(int(math.ceil(y1 + pad)), lim[3])
        if bx0 >= bx1 or by0 >= by1:
            return None
        px = (np.arange(bx0, bx1) + 0.5)[None, :]
        py = (np.arange(by0, by1) + 0.5)[:, None]
        hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
        r = max(0.0, min(r, hx, hy))
        qx = np.abs(px - (x0 + x1) / 2) - (hx - r)
        qy = np.abs(py - (y0 + y1) / 2) - (hy - r)
        d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
        return bx0, by0, d

    def _solid(self, x0, y0, x1, y1, bgr, lim):
        x0, y0, x1, y1 = max(x0, lim[0]), max(y0, lim[1]), min(x1, lim[2]), min(y1, lim[3])
        if x0 < x1 and y0 < y1:
            self.buf[y0:y1, x0:x1, :3] = bgr

    def _r_rrect(self, x0, y0, x1, y1, r, color, alpha, lim):
        if r > 0 and alpha >= 1.0:
            # opaque rounded rectangle on the pixel grid: solid slices, anti-aliasing only in the four corner patches
            X0, Y0, X1, Y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
            if X1 - X0 >= 2 and Y1 - Y0 >= 2:
                r = min(r, (X1 - X0) / 2, (Y1 - Y0) / 2)
                ri = int(math.ceil(r))
                bgr = color[::-1]
                self._solid(X0 + ri, Y0, X1 - ri, Y1, bgr, lim)
                self._solid(X0, Y0 + ri, X0 + ri, Y1 - ri, bgr, lim)
                self._solid(X1 - ri, Y0 + ri, X1, Y1 - ri, bgr, lim)
                for sx, sy, cx, cy, left, top in ((X0, Y0, X0 + r, Y0 + r, True, True), (X1 - ri, Y0, X1 - r, Y0 + r, False, True),
                                                  (X0, Y1 - ri, X0 + r, Y1 - r, True, False), (X1 - ri, Y1 - ri, X1 - r, Y1 - r, False, False)):
                    if sx >= lim[2] or sx + ri <= lim[0] or sy >= lim[3] or sy + ri <= lim[1]:
                        continue
                    px = (np.arange(sx, sx + ri) + 0.5)[None, :]
                    py = (np.arange(sy, sy + ri) + 0.5)[:, None]
                    dx = np.maximum(cx - px, 0) if left else np.maximum(px - cx, 0)
                    dy = np.maximum(cy - py, 0) if top else np.maximum(py - cy, 0)
                    self._blend(sx, sy, np.clip(0.5 - (np.hypot(dx, dy) - r), 0, 1).astype(np.float32), color, 1.0, lim)
                return
        if r <= 0:
            bx0, by0 = max(int(math.floor(x0)), lim[0]), max(int(math.floor(y0)), lim[1])
            bx1, by1 = min(int(math.ceil(x1)), lim[2]), min(int(math.ceil(y1)), lim[3])
            if bx0 >= bx1 or by0 >= by1:
                return
            xs, ys = np.arange(bx0, bx1), np.arange(by0, by1)
            cx = np.clip(np.minimum(xs + 1, x1) - np.maximum(xs, x0), 0, 1)
            cy = np.clip(np.minimum(ys + 1, y1) - np.maximum(ys, y0), 0, 1)
            self._blend(bx0, by0, (cy[:, None] * cx[None, :]).astype(np.float32), color, alpha, lim)
            return
        res = self._sdf_rrect(x0, y0, x1, y1, r, 1, lim)
        if res is not None:
            bx, by, d = res
            self._blend(bx, by, np.clip(0.5 - d, 0, 1).astype(np.float32), color, alpha, lim)

    def _r_rstroke(self, x0, y0, x1, y1, r, thickness, color, alpha, lim):
        # snapped to the pixel grid like the fill, drawn inside the rectangle so the outer edges coincide
        X0, Y0, X1, Y1 = (round(v) for v in (x0, y0, x1, y1))
        k = thickness / 2
        res = self._sdf_rrect(X0 + k, Y0 + k, X1 - k, Y1 - k, max(r - k, 0.0), k + 1, lim)
        if res is not None:
            bx, by, d = res
            self._blend(bx, by, np.clip(k + 0.5 - np.abs(d), 0, 1).astype(np.float32), color, alpha, lim)

    def image(self, key, x, y, rgb, cov, alpha, lim):
        """A pre-rendered block (BGR float32 + coverage) at device pixel (x, y). `key` identifies its content."""
        L = self._px_lim(lim)
        self._items.append(("image", (x, y, rgb, cov, alpha, L)))
        self._sigs.append(("image", (key, x, y, alpha, L)))
        self._bbs.append(_UNSET)
        self._deltas.append(None)

    def _r_frame(self, x, y, img, lim):
        h, w = img.shape[:2]
        X0, Y0, X1, Y1 = max(x, lim[0]), max(y, lim[1]), min(x + w, lim[2]), min(y + h, lim[3])
        if X0 < X1 and Y0 < Y1:
            self.buf[Y0:Y1, X0:X1, :3] = img[Y0 - y:Y1 - y, X0 - x:X1 - x, :3]

    def _r_image(self, x, y, rgb, cov, alpha, lim):
        h, w = cov.shape
        X0, Y0, X1, Y1 = max(x, lim[0]), max(y, lim[1]), min(x + w, lim[2]), min(y + h, lim[3])
        if X0 >= X1 or Y0 >= Y1:
            return
        c = (cov[Y0 - y:Y1 - y, X0 - x:X1 - x] * alpha)[:, :, None]
        region = self.buf[Y0:Y1, X0:X1, :3]
        region[:] = (region.astype(np.float32) * (1 - c) + rgb[Y0 - y:Y1 - y, X0 - x:X1 - x] * c + 0.5).astype(np.uint8)

    def _r_text(self, s, x, y, size, color, alpha, lim, anchor, bold, rotate):
        if not s:
            return
        cov = _text.render(s, size, bold)
        if rotate:
            cov = np.rot90(cov)
        h, w = cov.shape
        self._blend(int(round(x - anchor[0] * w)), int(round(y - anchor[1] * h)), cov, color, alpha, lim)

    def _r_sparse(self, cov, ys, xs, color, alpha):
        c = (cov[ys, xs] * alpha)[:, None]
        dst = self.buf[ys, xs, :3].astype(np.float32)
        src = np.array(color[::-1], np.float32)
        self.buf[ys, xs, :3] = (dst * (1 - c) + src * c + 0.5).astype(np.uint8)

    # ------------------------------------------------------------------ composite primitives (DIP)
    def segment_dashed(self, ax, ay, bx, by, thickness, color, alpha, lim, dash=8, gap=5):
        L = math.hypot(bx - ax, by - ay)
        if L == 0:
            return
        ux, uy = (bx - ax) / L, (by - ay) / L
        s = 0.0
        while s < L:
            e = min(s + dash, L)
            self.polyline([ax + ux * s, ax + ux * e], [ay + uy * s, ay + uy * e], thickness, color, alpha, lim)
            s += dash + gap

    def arrow(self, ax, ay, bx, by, thickness, color, alpha, lim):
        L = math.hypot(bx - ax, by - ay)
        if L < 0.5:
            return
        ux, uy = (bx - ax) / L, (by - ay) / L
        head = min(max(8.0, 4.0 * thickness + 4.0), 0.6 * L)
        hw = head * 0.6
        cx, cy = bx - ux * head, by - uy * head
        self.polyline([ax, cx + ux], [ay, cy + uy], thickness, color, alpha, lim)
        self.polygon([bx, cx - uy * hw / 2, cx + uy * hw / 2], [by, cy + ux * hw / 2, cy - ux * hw / 2],
                     color, alpha, lim)

    # ------------------------------------------------------------------ objects -> display lists
    def _draw_object(self, o):
        a = o.opacity
        if isinstance(o, PolarAxes):
            return draw_polar(self, o, a)
        if isinstance(o, Axes):
            return self._axes(o, a)
        if isinstance(o, Scene3D):
            return self._scene3d(o, a)
        lim = self._clip_of(o)
        if isinstance(o, Dots):
            return self._dots(o, a, lim)
        if isinstance(o, Graph):
            return self._graph(o, a, lim)
        if isinstance(o, Plot):
            return self._plot(o, a, lim)
        if isinstance(o, Trace):
            return self._trace(o, a, lim)
        if isinstance(o, (Vector, Line)):
            return self._line_like(o, a, lim)
        if isinstance(o, Dot):
            return self._dot(o, a, lim)
        if isinstance(o, Circle):
            return self._circle(o, a, lim)
        if isinstance(o, (Rectangle, Ellipse)):
            return self._ellipse_rect(o, a, lim)
        if isinstance(o, Polygon):
            return self._polygon_obj(o, a, lim)
        if isinstance(o, Arc):
            return self._arc(o, a, lim)
        if isinstance(o, Bezier):
            return self._bezier(o, a, lim)
        if isinstance(o, (Text, Label)):
            x, y = self.to_px(*o.window_position())
            return self.text(o.text, float(x), float(y), o.size, self._color(o.color), a, lim)
        if isinstance(o, Box):
            return self._box_obj(o, a, lim)

    @staticmethod
    def _snap(v):
        return math.floor(float(v)) + 0.5

    @staticmethod
    def _fmt(v):
        return f"{v:.10g}"

    def _axes(self, ax, a):
        lim = (0, 0, self.W, self.H)
        color = self._color(ax.color)
        L, B, R, T = ax.rect
        (px0, py0), (px1, py1) = self.to_px(L, T), self.to_px(R, B)
        px0, px1, py0, py1 = (self._snap(v) for v in (px0, px1, py0, py1))
        xlo, ylo = ax._limits(0)[0], ax._limits(1)[0]
        xt, yt = ax.ticks(0), ax.ticks(1)
        gx = self.to_px(*ax.to_window_array(xt, np.full_like(xt, ylo)))[0]
        gy = self.to_px(*ax.to_window_array(np.full_like(yt, xlo), yt))[1]
        cx, cy = ax._axis_cross()                                      # where the axis lines meet (data units)
        ox = self._snap(self.to_px(*ax.to_window((cx, ylo)))[0])       # x of the vertical axis line, in pixels
        oy = self._snap(self.to_px(*ax.to_window((xlo, cy)))[1])       # y of the horizontal axis line, in pixels
        if ax.grid:
            for x in gx:
                self.polyline([self._snap(x)] * 2, [py0, py1], 1, color, 0.18 * a, lim)
            for y in gy:
                self.polyline([px0, px1], [self._snap(y)] * 2, 1, color, 0.18 * a, lim)
        if ax.outline:
            self.polyline([px0, px1, px1, px0, px0], [py0, py0, py1, py1, py0], 1, color, a, lim)
        if ax.axis:
            self.polyline([px0, px1], [oy, oy], 1.5, color, a, lim)
            self.polyline([ox, ox], [py1, py0], 1.5, color, a, lim)
            if ax._arrow_tips_on():
                self.polygon([px1, px1 - 9, px1 - 9], [oy, oy - 4, oy + 4], color, a, lim)
                self.polygon([ox, ox - 4, ox + 4], [py0, py0 + 9, py0 + 9], color, a, lim)
            if ax.show_ticks:
                x_out, y_out = oy >= py1 - 0.5, ox <= px0 + 0.5            # axis on the bottom / left edge: marks point outwards
                for x, v in zip(gx, xt):
                    if ax._crosses_inside(0) and abs(v) < 1e-9 * max(1.0, ax._step(0)):
                        continue                                            # the y axis passes here
                    self.polyline([self._snap(x)] * 2, [oy, oy + TICK_LEN] if x_out else [oy - 3, oy + 3], 1, color, a, lim)
                for y, v in zip(gy, yt):
                    if ax._crosses_inside(1) and abs(v) < 1e-9 * max(1.0, ax._step(1)):
                        continue                                            # the x axis passes here
                    self.polyline([ox - TICK_LEN, ox] if y_out else [ox - 3, ox + 3], [self._snap(y)] * 2, 1, color, a, lim)
        self._axes_text(ax, a, color, lim, gx, gy, xt, yt, px0, px1, py0, py1, ox, oy)
        if ax.legend:
            self._legend(ax, a, color, lim, px0, px1, py0, py1)

    def _axes_text(self, ax, a, color, lim, gx, gy, xt, yt, px0, px1, py0, py1, ox, oy):
        cx = (px0 + px1) / 2
        if ax.title:
            self.text(ax.title, cx, py0 - 8, TITLE_SIZE, color, a, lim, anchor=(0.5, 1.0), bold=True)
        if not ax.show_ticks:
            return
        xs = [self._fmt(v) for v in xt]
        ys = [self._fmt(v) for v in yt]
        x_out, y_out = oy >= py1 - 0.5, ox <= px0 + 0.5
        inside_x, inside_y = ax._crosses_inside(0), ax._crosses_inside(1)
        x_off = TICK_LEN + 3 if x_out else 7
        y_off = TICK_LEN + 4 if y_out else 7
        zx, zy = 1e-9 * max(1.0, ax._step(0)), 1e-9 * max(1.0, ax._step(1))
        for x, s, v in zip(gx, xs, xt):
            if inside_x and inside_y and abs(v) < zx:
                continue                                                    # one shared "0" is drawn at the origin
            self.text(s, float(x), oy + x_off, TICK_SIZE, color, a, lim, anchor=(0.5, 0.0))
        for y, s, v in zip(gy, ys, yt):
            if inside_y and not y_out and abs(v) < zy:
                continue                                                    # it would sit on the x axis line
            self.text(s, ox - y_off, float(y), TICK_SIZE, color, a, lim, anchor=(1.0, 0.5))
        if inside_x and inside_y:
            self.text(self._fmt(0), ox - 5, oy + 4, TICK_SIZE, color, a, lim, anchor=(1.0, 0.0))
        tick_h = max((self._text_wh(s, TICK_SIZE)[1] for s in xs), default=0)
        tick_w = max((self._text_wh(s, TICK_SIZE)[0] for s in ys), default=0)

        def full(label, unit):
            if label and unit:
                return f"{label} [{unit}]"
            return label or (f"[{unit}]" if unit else None)
        xl, yl = full(ax.x_label, ax.x_unit), full(ax.y_label, ax.y_unit)
        if ax.axis_position == "origin":                                    # names at the tips of the axes
            if xl:
                self.text(xl, px1 - 12, oy - 6, LABEL_SIZE, color, a, lim, anchor=(1.0, 1.0))
            if yl:
                self.text(yl, ox + 10, py0 + 4, LABEL_SIZE, color, a, lim, anchor=(0.0, 0.0))
        else:                                                               # names outside the plot, centred
            if xl:
                self.text(xl, cx, py1 + TICK_LEN + 3 + tick_h + 6, LABEL_SIZE, color, a, lim, anchor=(0.5, 0.0))
            if yl:
                self.text(yl, px0 - TICK_LEN - 4 - tick_w - 8, (py0 + py1) / 2, LABEL_SIZE, color, a, lim,
                          anchor=(1.0, 0.5), rotate=True)

    def _legend(self, ax, a, color, lim, px0, px1, py0, py1):
        entries = ax.legend_entries()
        if not entries:
            return
        pad, sw, gap, row_gap, margin = 6, 18, 6, 4, 8
        th = max(self._text_wh(lbl, LEGEND_SIZE)[1] for lbl, _ in entries)
        tw = max(self._text_wh(lbl, LEGEND_SIZE)[0] for lbl, _ in entries)
        bw = 2 * pad + sw + gap + tw
        bh = 2 * pad + len(entries) * th + (len(entries) - 1) * row_gap
        corner = ax.legend
        x0 = px1 - margin - bw if "right" in corner else px0 + margin
        y0 = py0 + margin if "upper" in corner else py1 - margin - bh
        self.polygon([x0, x0 + bw, x0 + bw, x0], [y0, y0, y0 + bh, y0 + bh], self._palette()["panel"], 0.85 * a, lim)
        self.polyline([x0, x0 + bw, x0 + bw, x0, x0], [y0, y0, y0 + bh, y0 + bh, y0], 1, color, 0.4 * a, lim)
        for i, (lbl, c) in enumerate(entries):
            y = y0 + pad + i * (th + row_gap) + th / 2
            self.polyline([x0 + pad, x0 + pad + sw], [y, y], 2, self._color(c), a, lim)
            self.text(lbl, x0 + pad + sw + gap, y, LEGEND_SIZE, color, a, lim, anchor=(0.0, 0.5))

    @staticmethod
    def _axis_label(label, unit):
        if label and unit:
            return f"{label} [{unit}]"
        return label or (f"[{unit}]" if unit else None)

    def _recenter_pill(self, rect, hover, label, lim):
        """The pill of a view-reset button, window rectangle (left, bottom, right, top): a target icon (ring, dot and four ticks) and
        a label. A 2D grid's "Recenter" and a 3D scene's "Reset" are drawn by this one function, so they look the same."""
        pal = self._palette()
        x0, y0 = self.to_px(rect[0], rect[3])
        x1, y1 = self.to_px(rect[2], rect[1])
        x0, y0, x1, y1 = float(x0), float(y0), float(x1), float(y1)
        self._fill(x0, y0, x1, y1, pal["press"] if hover else pal["hover"], 1.0, (y1 - y0) / 2, lim)
        cx, cy = x0 + 16, (y0 + y1) / 2
        self.ring(cx, cy, 5, 1.5, pal["fg"], 1.0, lim)                    # target icon: ring, dot and four ticks
        self.disc(cx, cy, 1.5, pal["fg"], 1.0, lim)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            self.polyline([cx + 5 * dx, cx + 8 * dx], [cy + 5 * dy, cy + 8 * dy], 1.5, pal["fg"], 1.0, lim)
        self.text(label, x0 + 30, cy, 12, pal["fg"], 1.0, lim, anchor=(0.0, 0.5))

    def _grid_buttons(self):
        """A "Recenter" pill in the corner of every Grid whose view was panned away from its home."""
        lim = (0, 0, self.W, self.H)
        for o in self.window.draw_order():
            rect = o._button_rect() if hasattr(o, "_button_rect") else None
            if rect is not None:
                self._recenter_pill(rect, o.hover_button, "Recenter", lim)

    def _scene3d(self, sc, a):
        """A Scene3D: its title, its picture (rendered at device resolution, again only when something changed), and on
        top of the picture the numbers and letters of its Axes3D, placed where the camera sees their points."""
        L, B, R, T = sc.rect
        (x0, y0), (x1, y1) = self.to_px(L, T), self.to_px(R, B)
        x0, y0, x1, y1 = float(x0), float(y0), float(x1), float(y1)
        pal = self._palette()
        if sc.title:
            self.text(sc.title, (x0 + x1) / 2, y0 - 8, TITLE_SIZE, pal["fg"], a, (0, 0, self.W, self.H), anchor=(0.5, 1.0), bold=True)
        s = self.scale
        ix, iy = int(round(x0 * s)), int(round(y0 * s))
        w, h = int(round(x1 * s)) - ix, int(round(y1 * s)) - iy
        if w < 2 or h < 2:
            return
        background = parse_color(sc.background) if sc.background is not None else pal["panel"]
        key, img = sc.render_frame(w, h, background, pal["fg"])
        self.frame(key, ix, iy, img, self._px_lim((0, 0, self.W, self.H)))
        specs = sc.label_specs()
        if specs:
            sx, sy, _d, visible = sc.camera.project(np.array([p for _t, p, _k, _c in specs]), w, h)
            box = (x0, y0, x1, y1)
            for (text, _p, kind, color), u, v, ok in zip(specs, sx, sy, visible):
                if ok and np.isfinite(u) and np.isfinite(v):
                    self.text(text, x0 + float(u) / s, y0 + float(v) / s, LABEL_SIZE if kind == "axis" else TICK_SIZE,
                              color if color is not None else pal["fg"], 1.0, box, anchor=(0.5, 0.5), bold=(kind == "axis"))

    def _scene_buttons(self):
        """The Reset pill in the bottom-right corner of every visible Scene3D whose camera was moved away from its home."""
        lim = (0, 0, self.W, self.H)
        hidden = self.window.views.hidden_ids()
        labels = {name: label for name, label, _w in BUTTONS}
        for sc in self.window._systems:
            if not isinstance(sc, Scene3D) or not sc.visible or id(sc) in hidden:
                continue
            for name, rect in sc._button_rects().items():
                self._recenter_pill(rect, sc._hover_button == name, labels[name], lim)

    def _view_strip(self):
        if self.window.views.active:
            draw_strip(self, self.window.views)

    def _view_drag(self):
        if self.window.views.active and self.window.views.drag is not None:
            draw_drag(self, self.window.views)

    def _graph_cards(self):
        """A neutral rounded card behind every visible Axes / NumberPlane (plot area + tick labels + axis labels + title)."""
        pal = self._palette()
        lim = (0, 0, self.W, self.H)
        for o in self.window.draw_order():
            if isinstance(o, (Axes, Scene3D)):
                x0, y0, x1, y1 = self._axes_card(o)
                self._fill(x0, y0, x1, y1, pal["panel"], o.opacity, CARD_R, lim)

    def _axes_card(self, ax, pad=CARD_PAD, edge=CARD_EDGE):
        """The card behind a plot: the cell a layout gave it, or its rectangle plus the room the system says it
        needs (Axes._insets) plus padding."""
        if ax._cell is not None:
            (x0, y0), (x1, y1) = self.to_px(ax._cell[0], ax._cell[3]), self.to_px(ax._cell[2], ax._cell[1])
            return float(x0), float(y0), float(x1), float(y1)
        L, B, R, T = ax.rect
        (x0, y0), (x1, y1) = self.to_px(L, T), self.to_px(R, B)
        left, top, right, bottom = ax._insets()
        return (max(float(x0) - left - pad, edge), max(float(y0) - top - pad, edge),
                min(float(x1) + right + pad, self.W - edge), min(float(y1) + bottom + pad, self.H - edge))

    def _graph(self, g, a, lim):
        if g.thickness <= 0:
            return
        px, py = self.to_px(*g.points())
        self.polyline(px, py, g.thickness, self._color(g.color), a, lim)

    def _plot(self, p, a, lim):
        px, py = self.to_px(*p.points())
        color = self._color(p.color)
        if p.thickness > 0:
            self.polyline(px, py, p.thickness, color, a, lim)
        for x, y in zip(px, py):
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            if p.marker == "dot":
                self.disc(x, y, 3, color, a, lim)
            elif p.marker == "square":
                self.polygon([x - 3, x + 3, x + 3, x - 3], [y - 3, y - 3, y + 3, y + 3], color, a, lim)
            elif p.marker == "cross":
                self.polyline([x - 3, x + 3], [y - 3, y + 3], 1.5, color, a, lim)
                self.polyline([x - 3, x + 3], [y + 3, y - 3], 1.5, color, a, lim)

    TRACE_BUDGET = 0.008         # seconds per frame spent rasterising a trace; a long trace finishes over the next frames
    TRACE_BATCH = 512            # segments rasterised per vectorised call

    def _raster_run(self, cov, rx, ry, half):
        """Add the segments of the polyline (rx, ry) to cov; non-finite points break the line. Returns the device box touched (or None)."""
        ok = np.isfinite(rx) & np.isfinite(ry)
        idx = np.arange(len(rx))
        runs = [idx] if ok.all() else [r[ok[r]] for r in np.split(idx, np.flatnonzero(~ok))]
        box = None
        for run in runs:
            if len(run) < 2:
                continue
            x, y = rx[run], ry[run]
            if np.abs(x).max() > 1e6 or np.abs(y).max() > 1e6:       # far off-screen: clip each segment on its own
                lim = (0, 0, cov.shape[1], cov.shape[0])
                for i in range(1, len(x)):
                    self._segment_clipped(cov, x[i - 1], y[i - 1], x[i], y[i], half, lim)
            else:
                self._stroke_cov(cov, 0, 0, x, y, half)               # all segments at once
            b = (float(x.min()) - half - 2, float(y.min()) - half - 2, float(x.max()) + half + 2, float(y.max()) + half + 2)
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
        return box

    def _trace(self, o, a, lim):
        """Incremental trace: coverage is accumulated once per new segment; each frame replays stored pixels.
        New segments are rasterised in vectorised batches, at most TRACE_BUDGET seconds per frame."""
        if o.thickness <= 0:
            return
        color = self._color(o.color)
        X, Y = o.points_window()
        px, py = self.to_px(X, Y)
        n = len(px)
        if o.head and n:
            hx, hy = self.to_px(*o._tracked_window())
            self.polyline([float(px[-1]), float(hx)], [float(py[-1]), float(hy)], o.thickness, color, a, lim)
        if n < 2:
            return
        s = self.scale
        sx, sy = px * s, py * s
        plim = self._px_lim(lim)
        half = o.thickness * s / 2
        states = self.window._trace_state
        st = states.get(id(o))
        geom = (plim, o.thickness, s, self.pw, self.ph)
        m = st["n"] if st else 0
        if (st is None or st["geom"] != geom or m > n
                or not (np.array_equal(st["sx"][:m], sx[:m]) and np.array_equal(st["sy"][:m], sy[:m]))):
            st = states[id(o)] = {"geom": geom, "n": 0, "gen": (st["gen"] + 1) if st else 0, "k": 0,
                                  "cov": np.zeros((self.ph, self.pw), np.float32),
                                  "seen": np.zeros((self.ph, self.pw), bool),
                                  "ys": np.empty(1024, np.int32), "xs": np.empty(1024, np.int32)}
        cov, seen = st["cov"], st["seen"]
        lo, delta = None, None
        done = max(st["n"], 1)                                      # points [0, done) are already in cov
        t_end = time.perf_counter() + self.TRACE_BUDGET
        while done < n:
            upto = min(n, done + self.TRACE_BATCH)
            b = self._raster_run(cov, sx[done - 1:upto], sy[done - 1:upto], half)
            if b is not None:
                lo = b if lo is None else (min(lo[0], b[0]), min(lo[1], b[1]), max(lo[2], b[2]), max(lo[3], b[3]))
            done = upto
            if time.perf_counter() > t_end:
                break
        if done < n:
            self.window.dirty = True                                # the rest of the trace is drawn over the next frames
        if lo is not None:
            x0_, y0_ = max(int(math.floor(lo[0])), plim[0]), max(int(math.floor(lo[1])), plim[1])
            x1_, y1_ = min(int(math.ceil(lo[2])), plim[2]), min(int(math.ceil(lo[3])), plim[3])
            if x0_ < x1_ and y0_ < y1_:
                delta = (x0_, y0_, x1_, y1_)                       # what grew this frame: the only dirty part
                sub_seen = seen[y0_:y1_, x0_:x1_]
                newly = (cov[y0_:y1_, x0_:x1_] > 0) & ~sub_seen
                ys_, xs_ = np.nonzero(newly)
                sub_seen |= newly
                k, add = st["k"], len(ys_)
                if k + add > len(st["ys"]):
                    cap = max(2 * len(st["ys"]), k + add)
                    st["ys"] = np.resize(st["ys"], cap)
                    st["xs"] = np.resize(st["xs"], cap)
                st["ys"][k:k + add], st["xs"][k:k + add] = ys_ + y0_, xs_ + x0_
                st["k"] = k + add
        st["n"], st["sx"], st["sy"] = done, sx, sy
        if st["k"]:
            k = st["k"]
            self.sparse((st["gen"], done, float(sx[done - 1]), float(sy[done - 1]), color, a, plim),
                        cov, st["ys"][:k], st["xs"][:k], color, a, delta=delta)

    def _bezier(self, o, a, lim):
        if o.thickness <= 0:
            return
        X, Y = o.points_window()
        px, py = self.to_px(X, Y)
        self.polyline(px, py, o.thickness, self._color(o.color), a, lim)

    def _line_like(self, o, a, lim):
        (x0, y0), (x1, y1) = o.endpoints_window()
        (px0, py0), (px1, py1) = self.to_px(x0, y0), self.to_px(x1, y1)
        color = self._color(o.color)
        px0, py0, px1, py1 = float(px0), float(py0), float(px1), float(py1)
        if isinstance(o, (Vector, Arrow)):
            self.arrow(px0, py0, px1, py1, o.thickness, color, a, lim)
        elif getattr(o, "dashed", False):
            self.segment_dashed(px0, py0, px1, py1, o.thickness, color, a, lim)
        else:
            self.polyline([px0, px1], [py0, py1], o.thickness, color, a, lim)

    def _dots(self, o, a, lim):
        """A Dots object: one item holding every position (see dots.py). The outline colour of Dot is not supported."""
        n = len(o.positions)
        if n == 0:
            return
        X, Y = o._window_xy()
        x, y = self.to_px(X, Y)
        rad = o.radius if isinstance(o.radius, np.ndarray) else np.full(n, float(o.radius))
        if isinstance(o.fill, np.ndarray):
            cols, single = np.ascontiguousarray(o.fill[:, ::-1], dtype=np.float64), False       # RGB -> BGR, the buffer order
        else:
            cols, single = np.array([self._color(o.fill if o.fill is not None else o.color)[::-1]], dtype=np.float64), True
        self._emit("cloud", np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64), rad, cols, single, a, lim)

    def _r_cloud(self, x, y, r, cols, single, alpha, lim):
        stamp(self.buf, x, y, r, cols, single, alpha, lim)

    def _dot(self, o, a, lim):
        cx, cy = (float(v) for v in self.to_px(*o.window_position()))
        fill = self._color(o.fill if o.fill is not None else o.color)
        if o.radius > 0:
            self.disc(cx, cy, o.radius, fill, a, lim)
        if o.fill is not None and o.color is not None and parse_color(o.fill) != parse_color(o.color):
            self.ring(cx, cy, o.radius, 1, self._color(o.color), a, lim)

    def _circle(self, o, a, lim):
        cx, cy = (float(v) for v in self.to_px(*o.window_position()))
        if o.fill is not None:
            self.disc(cx, cy, o.radius, self._color(o.fill), a, lim)
        if o.thickness > 0:
            self.ring(cx, cy, o.radius, o.thickness, self._color(o.color), a, lim)

    def _outline(self, xs, ys, o, a, lim, closed=True):
        if getattr(o, "fill", None) is not None and closed:
            self.polygon(xs, ys, self._color(o.fill), a, lim)
        if o.thickness > 0:
            xs2 = list(xs) + ([xs[0]] if closed else [])
            ys2 = list(ys) + ([ys[0]] if closed else [])
            self.polyline(xs2, ys2, o.thickness, self._color(o.color), a, lim)

    @staticmethod
    def _rounded_rect(x0, y0, x1, y1, r):
        r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
        if r <= 0:
            return [x0, x1, x1, x0], [y0, y0, y1, y1]
        xs, ys = [], []
        for (cx, cy), (a0, a1) in (((x0 + r, y0 + r), (math.pi, 1.5 * math.pi)),
                                   ((x1 - r, y0 + r), (1.5 * math.pi, 2 * math.pi)),
                                   ((x1 - r, y1 - r), (0, 0.5 * math.pi)),
                                   ((x0 + r, y1 - r), (0.5 * math.pi, math.pi))):
            for t in np.linspace(a0, a1, 9):
                xs.append(cx + r * math.cos(t))
                ys.append(cy + r * math.sin(t))
        return xs, ys

    def _ellipse_rect(self, o, a, lim):
        cx, cy = (float(v) for v in self.to_px(*o.window_position()))
        w, h = o.width / 2, o.height / 2
        if isinstance(o, Rectangle):
            xs, ys = self._rounded_rect(cx - w, cy - h, cx + w, cy + h, o.corner_radius)
        else:
            t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            xs, ys = cx + w * np.cos(t), cy + h * np.sin(t)
        self._outline(xs, ys, o, a, lim)

    def _polygon_obj(self, o, a, lim):
        pts = np.array(o.points_window())
        px, py = self.to_px(pts[:, 0], pts[:, 1])
        self._outline(list(px), list(py), o, a, lim, closed=o.closed)

    def _arc(self, o, a, lim):
        px, py = self.to_px(*o.points_window())
        self.polyline(px, py, o.thickness, self._color(o.color), a, lim)

    def _box_obj(self, o, a, lim):
        cx, cy = (float(v) for v in self.to_px(*o._anchor_window()))
        w, h = (v / 2 for v in o._size())
        self.polyline([cx - w, cx + w, cx + w, cx - w, cx - w], [cy - h, cy - h, cy + h, cy + h, cy - h],
                      o.thickness, self._color(o.color), a, lim)
        self._draw_object(o.child)