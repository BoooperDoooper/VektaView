"""Renderer3D: a software 3D renderer (numba kernels) for points, lines and triangle meshes.

Why software first. It draws into the same CPU canvas the 2D scene uses, so a 3D view sits inside the existing window,
tab strip and diffing with no new native code, and every pixel can be tested. The class hides the kernels behind a small
interface (begin / draw_points / draw_lines / draw_mesh / image), so a GPU backend can replace it later without touching
Scene3D, the camera or the objects.

Pipeline, for every kind of primitive
  1. GEOMETRY STAGE (serial, O(primitives)): transform to view space, clip against the near plane, project to pixels,
     shade; output screen-space primitives and the pixel rows each one covers.
  2. BINNING: file every primitive under the 32-row bands of the image it touches (in submission order).
  3. RASTER STAGE (parallel over bands): each band is drawn independently, possibly on another thread; bands never share
     a pixel, and inside a band primitives are drawn in submission order.
Depth: a float32 buffer holds the view-space distance d in front of the camera (smaller = nearer). Perspective depth is
interpolated as 1/d, which is exactly linear in screen space (so the z-buffer is perspective-correct).
Draw order of kinds: triangles, then lines, then points (so lines and points are hidden by surfaces in front of them).
Anti-aliasing: lines and points have analytic coverage; triangle edges do not, so `supersample=2` renders at twice the
resolution and averages 2 x 2 blocks (4x the work).
"""
import math
import os
import time

import numpy as np

from ..core.errors import fail

try:
    if os.environ.get("VEKTAVIEW_NO_NUMBA"):
        raise ImportError("disabled by VEKTAVIEW_NO_NUMBA")
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False
    prange = range

BAND = 32                                                         # pixel rows per band (the unit of parallel work)
FAR_DEPTH = np.float32(3.0e38)


# =============================================================================== kernels (plain Python, compiled lazily)
def _bin_rows(ylo, yhi, n, height, bh):
    """File primitives 0..n-1 under every band they touch, keeping submission order inside each band."""
    bands = (height + bh - 1) // bh
    counts = np.zeros(bands + 1, np.int64)
    for i in range(n):
        for b in range(ylo[i] // bh, yhi[i] // bh + 1):
            counts[b + 1] += 1
    for b in range(bands):
        counts[b + 1] += counts[b]
    where = counts[:-1].copy()
    order = np.empty(counts[bands], np.int64)
    for i in range(n):
        for b in range(ylo[i] // bh, yhi[i] // bh + 1):
            order[where[b]] = i
            where[b] += 1
    return counts, order


def _geom_points(P, pos, basis, ortho, scale, cx, cy, near, rad, width, height, out, out_r, out_idx, ylo, yhi):
    """World points -> screen points (sx, sy, d) with a pixel radius. Returns how many are visible."""
    n = 0
    for i in range(P.shape[0]):
        dx, dy, dz = P[i, 0] - pos[0], P[i, 1] - pos[1], P[i, 2] - pos[2]
        d = dx * basis[2, 0] + dy * basis[2, 1] + dz * basis[2, 2]
        if not (d >= near):
            continue
        x = dx * basis[0, 0] + dy * basis[0, 1] + dz * basis[0, 2]
        y = dx * basis[1, 0] + dy * basis[1, 1] + dz * basis[1, 2]
        if ortho:
            sx, sy = cx + x * scale, cy - y * scale
        else:
            sx, sy = cx + x / d * scale, cy - y / d * scale
        r = rad[i] if rad.shape[0] > 1 else rad[0]
        if not (math.isfinite(sx) and math.isfinite(sy)) or r <= 0.0:
            continue
        y0 = int(math.floor(sy - r - 1))
        y1 = int(math.ceil(sy + r + 1))
        x0 = int(math.floor(sx - r - 1))
        x1 = int(math.ceil(sx + r + 1))
        if y1 < 0 or y0 >= height or x1 < 0 or x0 >= width:
            continue
        out[n, 0], out[n, 1], out[n, 2], out_r[n], out_idx[n] = sx, sy, d, r, i
        ylo[n], yhi[n] = max(y0, 0), min(y1, height - 1)
        n += 1
    return n


def _raster_points(buf, depth, pts, prad, pidx, cols, single, alpha, counts, order, bh, height, width):
    bands = counts.shape[0] - 1
    for b in prange(bands):
        band_lo = b * bh
        band_hi = min(band_lo + bh, height)
        for k in range(counts[b], counts[b + 1]):
            j = order[k]
            sx, sy, d, r = pts[j, 0], pts[j, 1], pts[j, 2], prad[j]
            ci = 0 if single else pidx[j]
            cb, cg, cr = cols[ci, 2], cols[ci, 1], cols[ci, 0]
            for yy in range(max(int(math.floor(sy - r - 1)), band_lo), min(int(math.ceil(sy + r + 1)) + 1, band_hi)):
                dy = yy + 0.5 - sy
                for xx in range(max(int(math.floor(sx - r - 1)), 0), min(int(math.ceil(sx + r + 1)) + 1, width)):
                    dxp = xx + 0.5 - sx
                    c = r + 0.5 - math.sqrt(dxp * dxp + dy * dy)
                    if c <= 0.0 or d > depth[yy, xx]:
                        continue
                    if c > 1.0:
                        c = 1.0
                    c *= alpha
                    ic = 1.0 - c
                    buf[yy, xx, 0] = np.uint8(buf[yy, xx, 0] * ic + cb * c + 0.5)
                    buf[yy, xx, 1] = np.uint8(buf[yy, xx, 1] * ic + cg * c + 0.5)
                    buf[yy, xx, 2] = np.uint8(buf[yy, xx, 2] * ic + cr * c + 0.5)
                    if c >= 0.5:
                        depth[yy, xx] = d


def _geom_lines(A, B, pos, basis, ortho, scale, cx, cy, near, wpx, width, height, out, out_idx, ylo, yhi):
    """World segments -> screen segments, clipped at the near plane. Returns how many remain."""
    n = 0
    pad = wpx / 2.0 + 1.0
    for i in range(A.shape[0]):
        ax, ay, az = A[i, 0] - pos[0], A[i, 1] - pos[1], A[i, 2] - pos[2]
        bx, by, bz = B[i, 0] - pos[0], B[i, 1] - pos[1], B[i, 2] - pos[2]
        x0 = ax * basis[0, 0] + ay * basis[0, 1] + az * basis[0, 2]
        y0 = ax * basis[1, 0] + ay * basis[1, 1] + az * basis[1, 2]
        d0 = ax * basis[2, 0] + ay * basis[2, 1] + az * basis[2, 2]
        x1 = bx * basis[0, 0] + by * basis[0, 1] + bz * basis[0, 2]
        y1 = bx * basis[1, 0] + by * basis[1, 1] + bz * basis[1, 2]
        d1 = bx * basis[2, 0] + by * basis[2, 1] + bz * basis[2, 2]
        if d0 < near and d1 < near:
            continue
        if d0 < near:                                              # slide the near end of the segment to the near plane
            t = (near - d0) / (d1 - d0)
            x0, y0, d0 = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, near
        elif d1 < near:
            t = (near - d1) / (d0 - d1)
            x1, y1, d1 = x1 + (x0 - x1) * t, y1 + (y0 - y1) * t, near
        if ortho:
            s0x, s0y, s1x, s1y = cx + x0 * scale, cy - y0 * scale, cx + x1 * scale, cy - y1 * scale
        else:
            s0x, s0y, s1x, s1y = cx + x0 / d0 * scale, cy - y0 / d0 * scale, cx + x1 / d1 * scale, cy - y1 / d1 * scale
        if not (math.isfinite(s0x) and math.isfinite(s0y) and math.isfinite(s1x) and math.isfinite(s1y)):
            continue
        yl, yh = int(math.floor(min(s0y, s1y) - pad)), int(math.ceil(max(s0y, s1y) + pad))
        xl, xh = min(s0x, s1x) - pad, max(s0x, s1x) + pad
        if yh < 0 or yl >= height or xh < 0 or xl >= width:
            continue
        out[n, 0, 0], out[n, 0, 1], out[n, 0, 2] = s0x, s0y, d0
        out[n, 1, 0], out[n, 1, 1], out[n, 1, 2] = s1x, s1y, d1
        out_idx[n] = i
        ylo[n], yhi[n] = max(yl, 0), min(yh, height - 1)
        n += 1
    return n


def _raster_lines(buf, depth, segs, sidx, cols, single, alpha, wpx, bias, ortho, counts, order, bh, height, width):
    bands = counts.shape[0] - 1
    half = wpx / 2.0
    pad = half + 1.0
    for b in prange(bands):
        band_lo = b * bh
        band_hi = min(band_lo + bh, height)
        for k in range(counts[b], counts[b + 1]):
            j = order[k]
            ax, ay, ad = segs[j, 0, 0], segs[j, 0, 1], segs[j, 0, 2]
            bx, by, bd = segs[j, 1, 0], segs[j, 1, 1], segs[j, 1, 2]
            ci = 0 if single else sidx[j]
            cb, cg, cr = cols[ci, 2], cols[ci, 1], cols[ci, 0]
            ddx, ddy = bx - ax, by - ay
            L2 = ddx * ddx + ddy * ddy
            for yy in range(max(int(math.floor(min(ay, by) - pad)), band_lo), min(int(math.ceil(max(ay, by) + pad)) + 1, band_hi)):
                yc = yy + 0.5
                # the part of the segment that can touch this row: |y(t) - yc| <= pad
                if abs(ddy) < 1e-12:
                    if abs(ay - yc) > pad:
                        continue
                    t0, t1 = 0.0, 1.0
                else:
                    ta, tb = (yc - pad - ay) / ddy, (yc + pad - ay) / ddy
                    t0, t1 = max(min(ta, tb), 0.0), min(max(ta, tb), 1.0)
                    if t0 > t1:
                        continue
                xa, xb = ax + ddx * t0, ax + ddx * t1
                xs = max(int(math.floor(min(xa, xb) - pad)), 0)
                xe = min(int(math.ceil(max(xa, xb) + pad)) + 1, width)
                for xx in range(xs, xe):
                    px, py = xx + 0.5, yc
                    if L2 > 1e-12:
                        t = ((px - ax) * ddx + (py - ay) * ddy) / L2
                        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                    else:
                        t = 0.0
                    ex, ey = px - (ax + t * ddx), py - (ay + t * ddy)
                    c = half + 0.5 - math.sqrt(ex * ex + ey * ey)
                    if c <= 0.0:
                        continue
                    if ortho:
                        d = ad + (bd - ad) * t
                    else:
                        d = 1.0 / ((1.0 - t) / ad + t / bd)
                    if d > depth[yy, xx] * (1.0 + bias):
                        continue
                    if c > 1.0:
                        c = 1.0
                    c *= alpha
                    ic = 1.0 - c
                    buf[yy, xx, 0] = np.uint8(buf[yy, xx, 0] * ic + cb * c + 0.5)
                    buf[yy, xx, 1] = np.uint8(buf[yy, xx, 1] * ic + cg * c + 0.5)
                    buf[yy, xx, 2] = np.uint8(buf[yy, xx, 2] * ic + cr * c + 0.5)
                    if c >= 0.5 and d < depth[yy, xx]:
                        depth[yy, xx] = d


def _geom_tris(V, F, fcol, single, pos, basis, ortho, scale, cx, cy, near, light, ambient, cull, width, height,
               out, out_col, ylo, yhi):
    """World triangles -> shaded screen triangles. A triangle that crosses the near plane is cut and may become two.
    Shading is flat Lambert with a two-sided normal: ambient + (1 - ambient) * |n . L|, L pointing towards the light."""
    n = 0
    poly = np.empty((4, 3))
    for i in range(F.shape[0]):
        i0, i1, i2 = F[i, 0], F[i, 1], F[i, 2]
        e1x, e1y, e1z = V[i1, 0] - V[i0, 0], V[i1, 1] - V[i0, 1], V[i1, 2] - V[i0, 2]
        e2x, e2y, e2z = V[i2, 0] - V[i0, 0], V[i2, 1] - V[i0, 1], V[i2, 2] - V[i0, 2]
        nx, ny, nz = e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        if ln < 1e-14:
            continue
        nx, ny, nz = nx / ln, ny / ln, nz / ln
        if cull and nx * (pos[0] - V[i0, 0]) + ny * (pos[1] - V[i0, 1]) + nz * (pos[2] - V[i0, 2]) <= 0.0:
            continue
        shade = ambient + (1.0 - ambient) * abs(nx * light[0] + ny * light[1] + nz * light[2])
        # view-space vertices, cut against the near plane (Sutherland-Hodgman, one plane)
        m = 0
        prev = F[i, 2]
        px = V[prev, 0] - pos[0]; py = V[prev, 1] - pos[1]; pz = V[prev, 2] - pos[2]
        pvx = px * basis[0, 0] + py * basis[0, 1] + pz * basis[0, 2]
        pvy = px * basis[1, 0] + py * basis[1, 1] + pz * basis[1, 2]
        pvd = px * basis[2, 0] + py * basis[2, 1] + pz * basis[2, 2]
        for kk in range(3):
            cur = F[i, kk]
            qx = V[cur, 0] - pos[0]; qy = V[cur, 1] - pos[1]; qz = V[cur, 2] - pos[2]
            cvx = qx * basis[0, 0] + qy * basis[0, 1] + qz * basis[0, 2]
            cvy = qx * basis[1, 0] + qy * basis[1, 1] + qz * basis[1, 2]
            cvd = qx * basis[2, 0] + qy * basis[2, 1] + qz * basis[2, 2]
            cin, pin = cvd >= near, pvd >= near
            if cin != pin:
                t = (near - pvd) / (cvd - pvd)
                poly[m, 0], poly[m, 1], poly[m, 2] = pvx + (cvx - pvx) * t, pvy + (cvy - pvy) * t, near
                m += 1
            if cin:
                poly[m, 0], poly[m, 1], poly[m, 2] = cvx, cvy, cvd
                m += 1
            pvx, pvy, pvd = cvx, cvy, cvd
        if m < 3:
            continue
        ci = 0 if single else i
        for t3 in range(1, m - 1):                                  # fan: (0, t3, t3 + 1)
            ok = True
            miny, maxy = 1e300, -1e300
            for v in range(3):
                src = 0 if v == 0 else (t3 if v == 1 else t3 + 1)
                vx, vy, vd = poly[src, 0], poly[src, 1], poly[src, 2]
                if ortho:
                    sx, sy = cx + vx * scale, cy - vy * scale
                else:
                    sx, sy = cx + vx / vd * scale, cy - vy / vd * scale
                if not (math.isfinite(sx) and math.isfinite(sy)):
                    ok = False
                out[n, v, 0], out[n, v, 1], out[n, v, 2] = sx, sy, vd
                miny, maxy = min(miny, sy), max(maxy, sy)
            if not ok or maxy < 0 or miny >= height:
                continue
            out_col[n, 0] = min(fcol[ci, 0] * shade, 255.0)
            out_col[n, 1] = min(fcol[ci, 1] * shade, 255.0)
            out_col[n, 2] = min(fcol[ci, 2] * shade, 255.0)
            ylo[n], yhi[n] = max(int(math.floor(miny)), 0), min(int(math.ceil(maxy)), height - 1)
            n += 1
    return n


def _raster_tris(buf, depth, tris, tcol, ortho, counts, order, bh, height, width):
    bands = counts.shape[0] - 1
    for b in prange(bands):
        band_lo = b * bh
        band_hi = min(band_lo + bh, height)
        for k in range(counts[b], counts[b + 1]):
            j = order[k]
            x0, y0, d0 = tris[j, 0, 0], tris[j, 0, 1], tris[j, 0, 2]
            x1, y1, d1 = tris[j, 1, 0], tris[j, 1, 1], tris[j, 1, 2]
            x2, y2, d2 = tris[j, 2, 0], tris[j, 2, 1], tris[j, 2, 2]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-12:
                continue
            cb, cg, cr = np.uint8(tcol[j, 2] + 0.5), np.uint8(tcol[j, 1] + 0.5), np.uint8(tcol[j, 0] + 0.5)
            i0, i1, i2 = 1.0 / d0, 1.0 / d1, 1.0 / d2
            for yy in range(max(int(math.floor(min(y0, y1, y2))), band_lo), min(int(math.ceil(max(y0, y1, y2))) + 1, band_hi)):
                yc = yy + 0.5
                xl, xr = 1e300, -1e300                              # where the scanline crosses the triangle's edges
                for e in range(3):
                    ax, ay = (x0, y0) if e == 0 else ((x1, y1) if e == 1 else (x2, y2))
                    bx, by = (x1, y1) if e == 0 else ((x2, y2) if e == 1 else (x0, y0))
                    if (ay <= yc < by) or (by <= yc < ay):
                        xc = ax + (yc - ay) * (bx - ax) / (by - ay)
                        xl, xr = min(xl, xc), max(xr, xc)
                if xl > xr:
                    continue
                for xx in range(max(int(math.floor(xl)) - 1, 0), min(int(math.ceil(xr)) + 2, width)):
                    px = xx + 0.5
                    w0 = ((x1 - px) * (y2 - yc) - (x2 - px) * (y1 - yc)) / area
                    w1 = ((x2 - px) * (y0 - yc) - (x0 - px) * (y2 - yc)) / area
                    w2 = 1.0 - w0 - w1
                    if w0 < -1e-9 or w1 < -1e-9 or w2 < -1e-9:
                        continue
                    if ortho:
                        d = w0 * d0 + w1 * d1 + w2 * d2
                    else:
                        d = 1.0 / (w0 * i0 + w1 * i1 + w2 * i2)
                    if d < depth[yy, xx]:
                        depth[yy, xx] = d
                        buf[yy, xx, 0], buf[yy, xx, 1], buf[yy, xx, 2] = cb, cg, cr



def _downsample(buf, out, s):
    """Average every s x s block of buf (BGRA uint8) into out (integer division, like numpy)."""
    h, w = out.shape[0], out.shape[1]
    n = s * s
    for y in prange(h):
        for x in range(w):
            r0 = 0
            r1 = 0
            r2 = 0
            for j in range(s):
                for i in range(s):
                    r0 += buf[y * s + j, x * s + i, 0]
                    r1 += buf[y * s + j, x * s + i, 1]
                    r2 += buf[y * s + j, x * s + i, 2]
            out[y, x, 0] = r0 // n
            out[y, x, 1] = r1 // n
            out[y, x, 2] = r2 // n
            out[y, x, 3] = 255


_K = {}


def _kernels():
    """The compiled kernels (compiled on first use, cached on disk afterwards)."""
    if not _K:
        if not HAVE_NUMBA:
            fail("Renderer3D", "3D drawing needs numba, which is not installed (or VEKTAVIEW_NO_NUMBA is set)",
                 "run `pip install numba`")
        for cache in (True, False):
            try:
                opts = dict(cache=cache, nogil=True, fastmath=True)
                _K.update(bin=njit(**opts)(_bin_rows), gpoints=njit(**opts)(_geom_points), glines=njit(**opts)(_geom_lines),
                          gtris=njit(**opts)(_geom_tris))
                par = dict(opts, parallel=True)
                _K.update(down=njit(**par)(_downsample), rpoints=njit(**par)(_raster_points), rlines=njit(**par)(_raster_lines), rtris=njit(**par)(_raster_tris))
                break
            except Exception:
                _K.clear()
                if not cache:
                    raise
    return _K


# =============================================================================== the Python side
def _colors(color, n, who):
    """One colour (r, g, b) or an (n, 3) array of 0..255 -> (float64 array, single flag)."""
    a = np.asarray(color, dtype=np.float64)
    if a.shape == (3,):
        return np.ascontiguousarray(a.reshape(1, 3)), True
    if a.shape == (n, 3):
        return np.ascontiguousarray(a), False
    fail(who, f"colour must be one (r, g, b) or an array of shape ({n}, 3) (got shape {a.shape})", "values are 0..255")


class Renderer3D:
    """Draws one frame of 3D primitives into an (height, width, 4) BGRA uint8 image (the CpuCanvas order)."""

    def __init__(self, width, height, supersample=1, background=(16, 24, 32)):
        if supersample not in (1, 2, 3):
            fail("Renderer3D", f"supersample must be 1, 2 or 3 (got {supersample!r})", "2 means 2 x 2 samples per pixel")
        self.supersample, self.background = supersample, tuple(background)
        self.stats = {}
        self.resize(width, height)

    def resize(self, width, height):
        self.width, self.height = int(width), int(height)
        s = self.supersample
        self._w, self._h = self.width * s, self.height * s            # the working resolution
        self._buf = np.zeros((self._h, self._w, 4), np.uint8)
        self._depth = np.empty((self._h, self._w), np.float32)
        self._out = np.zeros((self.height, self.width, 4), np.uint8) if s > 1 else None

    def begin(self, background=None):
        """Clear the colour and depth buffers."""
        bg = tuple(background) if background is not None else self.background
        self._buf[:, :, 0], self._buf[:, :, 1], self._buf[:, :, 2], self._buf[:, :, 3] = bg[2], bg[1], bg[0], 255
        self._depth.fill(FAR_DEPTH)
        self.stats = {"points": 0, "lines": 0, "triangles": 0, "ms": {}}

    def image(self):
        """The finished frame (BGRA uint8). With supersampling, the average of each block of samples."""
        s = self.supersample
        if s == 1:
            return self._buf
        _kernels()["down"](self._buf, self._out, s)
        return self._out

    # ---- drawing ------------------------------------------------------------------------------------------------------
    def _cam(self, camera):
        p = camera.params(self._w, self._h)
        return p["pos"], p["basis"], p["ortho"], p["scale"], p["cx"], p["cy"], p["near"]

    def draw_mesh(self, camera, vertices, faces, color=(180, 190, 210), ambient=0.3, light=None, cull_back=False):
        """Triangles (faces index into vertices) with flat Lambert shading. `light` is the world direction TOWARDS the
        light (default: a headlight, i.e. towards the camera)."""
        K = _kernels()
        t0 = time.perf_counter()
        V = np.ascontiguousarray(vertices, dtype=np.float64)
        F = np.ascontiguousarray(faces, dtype=np.int64)
        if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3:
            fail("draw_mesh", "vertices must have shape (V, 3) and faces shape (F, 3)", "faces hold vertex indices")
        if len(F) and (F.min() < 0 or F.max() >= len(V)):
            fail("draw_mesh", "a face refers to a vertex that does not exist", "indices must be in 0..V-1")
        cols, single = _colors(color, len(F), "draw_mesh")
        pos, basis, ortho, scale, cx, cy, near = self._cam(camera)
        L = -basis[2] if light is None else np.asarray(light, float) / np.linalg.norm(light)
        out = np.empty((2 * len(F), 3, 3)); ocol = np.empty((2 * len(F), 3))
        ylo = np.empty(2 * len(F), np.int64); yhi = np.empty(2 * len(F), np.int64)
        n = K["gtris"](V, F, cols, single, pos, basis, ortho, scale, cx, cy, near, np.ascontiguousarray(L), float(ambient),
                       bool(cull_back), self._w, self._h, out, ocol, ylo, yhi)
        t1 = time.perf_counter()
        counts, order = K["bin"](ylo, yhi, n, self._h, BAND)
        K["rtris"](self._buf, self._depth, out, ocol, ortho, counts, order, BAND, self._h, self._w)
        t2 = time.perf_counter()
        self.stats["triangles"] += n
        self.stats["ms"]["triangles"] = self.stats["ms"].get("triangles", 0) + (t2 - t0) * 1000
        self.stats["ms"]["triangles geometry"] = self.stats["ms"].get("triangles geometry", 0) + (t1 - t0) * 1000

    def draw_lines(self, camera, a, b, color=(235, 235, 235), width=1.5, opacity=1.0, depth_bias=1e-4):
        """Segments from a[i] to b[i], `width` pixels wide (at the working resolution)."""
        K = _kernels()
        t0 = time.perf_counter()
        A = np.ascontiguousarray(a, dtype=np.float64).reshape(-1, 3)
        B = np.ascontiguousarray(b, dtype=np.float64).reshape(-1, 3)
        if A.shape != B.shape:
            fail("draw_lines", f"a and b must have the same shape (got {A.shape} and {B.shape})", "one end point per segment")
        cols, single = _colors(color, len(A), "draw_lines")
        pos, basis, ortho, scale, cx, cy, near = self._cam(camera)
        wpx = float(width) * self.supersample
        out = np.empty((len(A), 2, 3)); idx = np.empty(len(A), np.int64)
        ylo = np.empty(len(A), np.int64); yhi = np.empty(len(A), np.int64)
        n = K["glines"](A, B, pos, basis, ortho, scale, cx, cy, near, wpx, self._w, self._h, out, idx, ylo, yhi)
        counts, order = K["bin"](ylo, yhi, n, self._h, BAND)
        K["rlines"](self._buf, self._depth, out, idx, cols, single, float(opacity), wpx, float(depth_bias), ortho, counts, order, BAND, self._h, self._w)
        self.stats["lines"] += n
        self.stats["ms"]["lines"] = self.stats["ms"].get("lines", 0) + (time.perf_counter() - t0) * 1000

    def draw_points(self, camera, P, color=(0, 220, 220), radius=2.0, opacity=1.0):
        """Points drawn as discs of `radius` pixels (a number, or one per point), whatever their distance."""
        K = _kernels()
        t0 = time.perf_counter()
        Pw = np.ascontiguousarray(P, dtype=np.float64).reshape(-1, 3)
        cols, single = _colors(color, len(Pw), "draw_points")
        rad = np.ascontiguousarray(np.atleast_1d(np.asarray(radius, float)) * self.supersample)
        if rad.shape[0] not in (1, len(Pw)):
            fail("draw_points", f"radius must be one number or {len(Pw)} numbers (got {rad.shape[0]})", "one radius per point")
        pos, basis, ortho, scale, cx, cy, near = self._cam(camera)
        out = np.empty((len(Pw), 3)); orad = np.empty(len(Pw)); idx = np.empty(len(Pw), np.int64)
        ylo = np.empty(len(Pw), np.int64); yhi = np.empty(len(Pw), np.int64)
        n = K["gpoints"](Pw, pos, basis, ortho, scale, cx, cy, near, rad, self._w, self._h, out, orad, idx, ylo, yhi)
        counts, order = K["bin"](ylo, yhi, n, self._h, BAND)
        K["rpoints"](self._buf, self._depth, out, orad, idx, cols, single, float(opacity), counts, order, BAND, self._h, self._w)
        self.stats["points"] += n
        self.stats["ms"]["points"] = self.stats["ms"].get("points", 0) + (time.perf_counter() - t0) * 1000


def warm_up():
    """Compile every kernel (a few seconds the first time, from the cache afterwards)."""
    from .camera3d import Camera3D
    r = Renderer3D(16, 16)
    cam = Camera3D()
    r.begin()
    r.draw_mesh(cam, [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    r.draw_lines(cam, [[0, 0, 0]], [[1, 1, 1]])
    r.draw_points(cam, [[0, 0, 0]])
    return True
