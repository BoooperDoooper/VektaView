"""Dots: many dots in ONE object, drawn by a compiled kernel.

Why this exists. A scene of 10,000 `Dot` objects costs about 11 microseconds per dot per frame on a fast PC, in Python
code that records each dot, fingerprints it and compares it with last frame, before a single pixel is drawn. `Dots`
keeps the positions in one (N, 2) numpy array, so recording is a few array operations whatever N is, and the pixels are
written by one compiled loop that spreads the work over all CPU cores.

    cloud = vv.Dots(np.random.uniform(-1, 1, (10_000, 2)), radius=2, fill="cyan").to_axes(axes)
    ...
    cloud.positions = cloud.positions + velocity * dt          # one assignment per frame, vectorised maths

Rules of thumb
  * Assign a new array (or call cloud.touch() after changing one in place) so the window knows to redraw.
  * `radius` is one number or an (N,) array; `fill` is one colour, or an (N, 3) array of RGB values 0..255.
  * The dots are drawn in array order, each one blended over the previous ones, exactly like N separate Dot objects.
  * The loop is compiled with numba when it is installed (the first run compiles it, which takes a few seconds; later
    runs load it from a cache). Without numba, or with the environment variable VEKTAVIEW_NO_NUMBA=1, a vectorised
    numpy fallback draws the same picture several times slower. vv.dots_threads(n) limits the number of threads.
  * Cost grows with the pixels covered, not only with the number of dots: 100,000 dots of radius 4 cover the plot
    several times over. Large radii and high display scaling (125 %, 150 %) multiply the drawing time.
  * The outline colour of `Dot` (fill and color together) is not supported: `color` is only the fill's fallback.
"""
import math
import os

import numpy as np

from ..core.colors import parse_color
from .objects import Object, _num

try:
    if os.environ.get("VEKTAVIEW_NO_NUMBA"):
        raise ImportError("disabled by VEKTAVIEW_NO_NUMBA")
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:                                              # numba is optional
    HAVE_NUMBA = False
    prange = range

BAND_HEIGHT = 32                  # device pixel rows per band: bands are the unit of work shared between threads


def _draw_dot(buf, px, py, ri, b, g, rr, alpha, x0, x1, ylo, yhi):
    """Blend one anti-aliased disc into the rows [ylo, yhi) of buf (BGRA uint8), columns [x0, x1).
    Pixel (x, y) is covered by clip(r + 0.5 - distance to the centre, 0, 1): the formula the painter uses for a Dot.
    Pixels well inside the disc (coverage exactly 1) are written without a square root or a blend."""
    K = int(math.ceil(ri)) + 1
    ix = int(math.floor(px))
    iy = int(math.floor(py))
    full = alpha >= 1.0
    outer = ri + 0.5
    inner = ri - 0.5
    inner2 = inner * inner * (1.0 - 1e-9) if inner > 0.0 else -1.0
    xlo0 = max(ix - K, x0)
    xhi0 = min(ix + K + 1, x1)
    for yy in range(max(iy - K, ylo), min(iy + K + 1, yhi)):
        dy = yy + 0.5 - py
        w2 = outer * outer - dy * dy
        if w2 <= 0.0:
            continue
        w = math.sqrt(w2)                                          # the disc spans only [px - w, px + w] on this row
        xa = max(int(math.floor(px - w - 0.5)), xlo0)
        xb = min(int(math.ceil(px + w - 0.5)) + 1, xhi0)
        for xx in range(xa, xb):
            dx = xx + 0.5 - px
            d2 = dx * dx + dy * dy
            if full and d2 <= inner2:
                buf[yy, xx, 0] = np.uint8(b + 0.5)
                buf[yy, xx, 1] = np.uint8(g + 0.5)
                buf[yy, xx, 2] = np.uint8(rr + 0.5)
                continue
            c = outer - math.sqrt(d2)
            if c <= 0.0:
                continue
            if c > 1.0:
                c = 1.0
            c *= alpha
            ic = 1.0 - c
            buf[yy, xx, 0] = np.uint8(buf[yy, xx, 0] * ic + b * c + 0.5)
            buf[yy, xx, 1] = np.uint8(buf[yy, xx, 1] * ic + g * c + 0.5)
            buf[yy, xx, 2] = np.uint8(buf[yy, xx, 2] * ic + rr * c + 0.5)


def _stamp_binned(buf, x, y, r, cols, single, alpha, x0, y0, x1, y1, bh):
    """Draw all dots, clipped to [x0, x1) x [y0, y1). The clip rectangle is cut into horizontal bands of `bh` rows.
    Each dot is first filed under the bands it touches (in array order), then the bands are drawn independently,
    possibly on different threads. Within a band the dots are still drawn in array order, and bands never share a
    pixel, so the picture is identical to drawing the dots one after another."""
    n = x.shape[0]
    bands = (y1 - y0 + bh - 1) // bh
    first = np.empty(n, np.int64)
    last = np.empty(n, np.int64)
    counts = np.zeros(bands + 1, np.int64)
    for i in range(n):
        first[i] = -1
        px = x[i]
        py = y[i]
        ri = r[i]
        if not (math.isfinite(px) and math.isfinite(py)) or abs(px) > 1e9 or abs(py) > 1e9 or ri <= 0.0:
            continue
        K = int(math.ceil(ri)) + 1
        ix = int(math.floor(px))
        iy = int(math.floor(py))
        if ix + K < x0 or ix - K >= x1 or iy + K < y0 or iy - K >= y1:
            continue
        b0 = (max(iy - K, y0) - y0) // bh
        b1 = (min(iy + K + 1, y1) - 1 - y0) // bh
        first[i] = b0
        last[i] = b1
        for b in range(b0, b1 + 1):
            counts[b + 1] += 1
    for b in range(bands):
        counts[b + 1] += counts[b]
    where = counts[:-1].copy()
    order = np.empty(counts[bands], np.int64)
    for i in range(n):
        if first[i] >= 0:
            for b in range(first[i], last[i] + 1):
                order[where[b]] = i
                where[b] += 1
    for b in prange(bands):
        ylo = y0 + b * bh
        yhi = min(ylo + bh, y1)
        for k in range(counts[b], counts[b + 1]):
            i = order[k]
            ci = 0 if single else i
            _draw_dot_jit(buf, x[i], y[i], r[i], cols[ci, 0], cols[ci, 1], cols[ci, 2], alpha, x0, x1, ylo, yhi)


_compiled = None
_draw_dot_jit = None


def _kernel():
    """The compiled kernel (compiled on first use, then cached on disk), or None when numba is not available."""
    global _compiled, _draw_dot_jit, HAVE_NUMBA
    if not HAVE_NUMBA:
        return None
    if _compiled is None:
        for cache in (True, False):                                # no writable cache folder: compile without a cache
            for parallel in (True, False):                         # no threading layer: compile for one thread
                try:
                    _draw_dot_jit = njit(cache=cache, nogil=True, fastmath=True)(_draw_dot)
                    k = njit(cache=cache, parallel=parallel, nogil=True, fastmath=True)(_stamp_binned)
                    k(np.zeros((4, 4, 4), np.uint8), np.zeros(1), np.zeros(1), np.ones(1), np.zeros((1, 3)), True, 1.0, 0, 0, 4, 4, BAND_HEIGHT)
                    _compiled = k
                    return k
                except Exception:
                    continue
        HAVE_NUMBA = False
        return None
    return _compiled


def set_threads(n):
    """Limit the number of threads the dot kernel may use (default: all cores)."""
    if HAVE_NUMBA:
        import numba
        numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))


def warm_up():
    """Compile the kernel now (a few seconds the first time, milliseconds from the cache afterwards)."""
    return _kernel() is not None


def backend():
    """'numba' or 'numpy': what Dots uses to draw."""
    return "numba" if _kernel() is not None else "numpy"


def _stamp_numpy(buf, x, y, r, cols, single, alpha, x0, y0, x1, y1, chunk=4000):
    """Fallback: the same coverage formula, vectorised over chunks of dots; overlapping dots are blended in order."""
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) < 1e9) & (np.abs(y) < 1e9) & (r > 0)
    for s in range(0, len(x), chunk):
        sl = slice(s, s + chunk)
        m = ok[sl]
        if not m.any():
            continue
        cx, cy, rad = x[sl][m], y[sl][m], r[sl][m]
        col = cols[0:1] if single else cols[sl][m]
        K = int(math.ceil(rad.max())) + 1
        off = np.arange(-K, K + 1)
        gx = np.floor(cx).astype(np.int64)[:, None, None] + off[None, None, :]
        gy = np.floor(cy).astype(np.int64)[:, None, None] + off[None, :, None]
        gx, gy = np.broadcast_arrays(gx, gy)
        d = np.hypot(gx + 0.5 - cx[:, None, None], gy + 0.5 - cy[:, None, None])
        cov = np.clip(rad[:, None, None] + 0.5 - d, 0, 1) * alpha
        keep = (cov > 0) & (gx >= x0) & (gx < x1) & (gy >= y0) & (gy < y1)
        if not keep.any():
            continue
        yy, xx, c = gy[keep], gx[keep], cov[keep][:, None]
        who = np.broadcast_to(np.arange(len(cx))[:, None, None], cov.shape)[keep]
        src = (col[0] if single else col[who]).astype(np.float64)
        # Pixels covered by several dots are blended in dot order: round k handles the k-th dot over each pixel.
        key = yy * buf.shape[1] + xx
        order = np.argsort(key, kind="stable")
        ks = key[order]
        first = np.flatnonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))
        rank = np.arange(len(ks)) - np.repeat(first, np.diff(np.append(first, len(ks))))
        for k in range(int(rank.max()) + 1):
            sel = order[rank == k]
            ys_, xs_, c_ = yy[sel], xx[sel], c[sel]
            dst = buf[ys_, xs_, :3].astype(np.float64)
            buf[ys_, xs_, :3] = (dst * (1 - c_) + (src[sel] if not single else src) * c_ + 0.5).astype(np.uint8)


def stamp(buf, x, y, r, cols, single, alpha, lim):
    """Draw the dots (device pixels) into buf, clipped to lim = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = (int(v) for v in lim)
    if x1 <= x0 or y1 <= y0 or len(x) == 0:
        return
    k = _kernel()
    if k is not None:
        k(buf, x, y, r, cols, bool(single), float(alpha), x0, y0, x1, y1, BAND_HEIGHT)
    else:
        _stamp_numpy(buf, x, y, r, cols, single, float(alpha), x0, y0, x1, y1)


def dots_threads(n):
    """Limit the number of CPU threads used to draw Dots (default: all cores)."""
    set_threads(n)


class Dots(Object):
    """N dots drawn as one object (see the module docstring)."""

    _PARAMS = Object._PARAMS + ("positions", "radius", "fill", "color")
    _ANCHOR = None
    _COLORS = ("color",)
    _warmed = False

    def __init__(self, positions, radius=2, fill=None, color=None, **common):
        self.positions, self.radius, self.fill, self.color = positions, radius, fill, color
        if not Dots._warmed:
            Dots._warmed = True
            warm_up()                                       # compile before the first frame, not during it
        super().__init__(**common)

    # ---- validation -------------------------------------------------------------------
    def _validate_extra(self):
        p = self.positions
        if not (isinstance(p, np.ndarray) and p.dtype == np.float64 and p.flags.c_contiguous):
            try:
                p = np.ascontiguousarray(p, dtype=np.float64)
            except (TypeError, ValueError):
                p = None
            self._req(p is not None, "positions must be numbers", "pass e.g. np.zeros((1000, 2)) or a list of (x, y) pairs")
            object.__setattr__(self, "positions", p)
        self._req(p.ndim == 2 and p.shape[1] == 2, f"positions must be an array of shape (N, 2) (got {p.shape})",
                  "pass e.g. np.zeros((1000, 2)) or a list of (x, y) pairs")
        self._req(bool(np.isfinite(p).all()), "positions must be finite numbers", "remove NaN and infinity from the array")
        n = len(p)
        r = self.radius
        if isinstance(r, (np.ndarray, list, tuple)):
            r = np.ascontiguousarray(r, dtype=np.float64)
            self._req(r.shape == (n,), f"radius must be one number or an array of length {n} (got shape {r.shape})",
                      "pass e.g. radius=2 or one radius per dot")
            self._req(bool(np.isfinite(r).all() and (r >= 0).all()), "radius values must be >= 0", "pass DIP values")
            object.__setattr__(self, "radius", r)
        else:
            self._req(_num(r) and r >= 0, f"radius must be >= 0 (got {r!r})", "pass a DIP value")
        f = self.fill
        if f is not None and not isinstance(f, str):
            try:
                f = np.ascontiguousarray(f, dtype=np.float64)
            except (TypeError, ValueError):
                f = None
            self._req(f is not None and f.shape == (n, 3) and bool(np.isfinite(f).all()) and f.min() >= 0 and f.max() <= 255,
                      f"fill must be one colour or an array of shape ({n}, 3) with values 0..255", "pass e.g. fill='cyan'")
            object.__setattr__(self, "fill", f)
        elif isinstance(f, str):
            parse_color(f, self._name())

    # ---- use -------------------------------------------------------------------------------
    def touch(self):
        """Call after changing `positions` (or the other arrays) in place, so the window redraws."""
        self.window.dirty = True

    def __len__(self):
        return len(self.positions)

    def _window_xy(self):
        p = self.positions
        return self._system.to_window_array(p[:, 0], p[:, 1])

    def _anchor_window(self):                              # the centroid: what Labels, Arrows... would follow
        if not len(self.positions):
            return self._system.to_window((0.0, 0.0))
        c = self.positions.mean(axis=0)
        return self._system.to_window((float(c[0]), float(c[1])))

    def contains(self, x, y):
        """Is the window point (x, y) on one of the dots (or within 3 DIP of one)? The index is kept in hit_index."""
        if not len(self.positions):
            return False
        X, Y = self._window_xy()
        d = np.hypot(X - x, Y - y)
        i = int(np.argmin(d))
        rad = self.radius[i] if isinstance(self.radius, np.ndarray) else self.radius
        if d[i] <= max(rad, 3.0):
            self.__dict__["_hit_index"] = i
            return True
        return False

    @property
    def hit_index(self):
        """Index of the dot found by the last successful hit test (what a click or hover handler wants to know)."""
        return self.__dict__.get("_hit_index")

    def nearest(self, x, y):
        """Index of the dot nearest to the window point (x, y), and its distance in DIP."""
        X, Y = self._window_xy()
        d = np.hypot(X - x, Y - y)
        i = int(np.argmin(d))
        return i, float(d[i])
