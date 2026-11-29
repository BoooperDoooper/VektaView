"""Polygons and surfaces in 3D: vv.Polygon (shared with 2D), Polygon3D, Surface3D and ParametricSurface3D.

    scene = vv.Scene3D()
    axes = vv.Axes3D(x_range=(-3, 3, 1), y_range=(-3, 3, 1), z_range=(-1, 2, 1))

    wave = vv.Surface3D(lambda x, y: np.sin(x) * np.cos(y), x_range=(-3, 3), y_range=(-3, 3),
                        resolution=60, colormap="viridis", wireframe="gray").to_axes(axes)
    torus = vv.ParametricSurface3D(lambda u, v: ((2 + 0.6 * np.cos(v)) * np.cos(u), (2 + 0.6 * np.cos(v)) * np.sin(u), 0.6 * np.sin(v)),
                                   u_range=(0, 2 * np.pi), v_range=(0, 2 * np.pi), color="orange")
    star = vv.Polygon([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], fill="cyan", color="white").to_axes(axes)   # 3 numbers: a 3D polygon
    flat = vv.Polygon([(0, 0), (1, 0), (1, 1)], fill="cyan")                                                    # 2 numbers: the usual 2D polygon

vv.Polygon(points, fill=None, color=None, thickness=1.5, closed=True)
    The same call as in 2D: `color` is the outline, `fill` the face. With (x, y, z) points it is a Polygon3D. A point may be
    a 3D object, and is then followed live. The face of a planar polygon is cut into triangles ("ear clipping"), so a concave
    outline such as a star is filled correctly; points that are not in one plane give a faceted face. A polygon whose edges
    cross, or whose points lie on one line, cannot be filled (error). If a followed polygon later becomes unfillable, only
    its outline is drawn.

vv.Surface3D(function, x_range, y_range, resolution=40, color=None, colormap=None, color_range=None, wireframe=None)
    z = function(x, y) over the rectangle x_range x y_range. The function gets two 2D arrays and returns z of the same shape
    (numpy expressions do; a function written for single numbers, such as math.sin, is called point by point instead).
    Points where z is not a finite number (1/x at 0, log of a negative...) become holes. `resolution` is the number of grid
    points: one integer, or (nx, ny).

vv.ParametricSurface3D(function, u_range, v_range, resolution=40, ...)
    (x, y, z) = function(u, v), each of the same shape (or a number): spheres, tori, ribbons, anything with two parameters.

Colour: `color` is one colour; `colormap` ("viridis", "plasma", "coolwarm", "rainbow", or a function of an array of numbers in
[0, 1] that returns an (N, 3) array of 0..255) colours every triangle by its mean height z, from the lowest to the highest
point (or from `color_range=(low, high)`, which keeps the colours steady while the surface moves). `wireframe` draws the
grid lines in a colour.

Animation: assign a new function (wave.function = ...) or change what the function reads and call wave.refresh(): the grid is
evaluated again and the scene redraws. Shading is flat, one triangle at a time, so a coarse grid looks faceted.
"""
import functools
import math

import numpy as np

from ..core.errors import fail
from ..d2.objects import Polygon as _Polygon2D
from ..d2.objects import _num
from .objects3d import DEFAULT_SOLID, Object3D, _basis, _dim, _Dimensional, _rgb

OUTLINE_BIAS = 5e-3                    # relative depth tolerance of outlines and wireframes: they lie exactly on their surface
MAX_CONCAVE_FILL = 300                 # ear clipping is quadratic: a concave polygon with more points than this is not filled
MAX_GRID = 400                         # grid points per side of a surface (160,000 vertices at most)

COLORMAPS = {
    "viridis": [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)],
    "plasma": [(13, 8, 135), (126, 3, 168), (204, 71, 120), (248, 149, 64), (240, 249, 33)],
    "coolwarm": [(59, 76, 192), (141, 176, 254), (221, 221, 221), (244, 154, 123), (180, 4, 38)],
    "rainbow": [(0, 0, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0), (255, 0, 0)],
}


# ================================================================================================ triangulating a polygon
def triangulate_polygon(P):
    """Triangles (m, 3) of vertex indices that fill the polygon with vertices P (n, 3) in order. Raises ValueError, with a
    plain message, if the points have no area, if the edges cross, or if a concave outline is too long to fill."""
    P = np.asarray(P, dtype=np.float64)
    n = len(P)
    normal = np.cross(P, np.roll(P, -1, axis=0)).sum(axis=0)                  # Newell: its length is twice the area
    size = float(np.ptp(P, axis=0).max())
    twice_area = float(np.linalg.norm(normal))
    if n < 3 or size == 0 or twice_area <= 1e-12 * size * size:
        raise ValueError("the points have no area (they lie on one line, or the outline crosses itself and cancels out)")
    u, v, _w = _basis(normal)
    xy = np.column_stack([(P - P[0]) @ u, (P - P[0]) @ v])                   # the polygon in its own plane, counter-clockwise
    eps = 1e-12 * size * size
    d = np.roll(xy, -1, axis=0) - xy
    nxt = np.roll(d, -1, axis=0)
    turn = d[:, 0] * nxt[:, 1] - d[:, 1] * nxt[:, 0]
    if (turn >= -eps).all():                                                   # every corner turns the same way: convex...
        if abs(np.arctan2(turn, (d * nxt).sum(axis=1)).sum() - 2 * math.pi) > 1e-6:
            raise ValueError("the outline crosses itself (it goes around more than once)")        # ...unless it winds twice, like a pentagram
        return np.array([[0, i, i + 1] for i in range(1, n - 1)], dtype=np.int64)
    if n > MAX_CONCAVE_FILL:
        raise ValueError(f"a concave polygon with more than {MAX_CONCAVE_FILL} points cannot be filled")
    if _self_intersects(xy, eps):
        raise ValueError("the edges of the polygon cross each other")
    remaining, tris = list(range(n)), []
    while len(remaining) > 3:
        for k in range(len(remaining)):
            i0, i1, i2 = remaining[k - 1], remaining[k], remaining[(k + 1) % len(remaining)]
            a, b, c = xy[i0], xy[i1], xy[i2]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if abs(cross) <= eps:                                              # a point on a straight edge: drop it
                remaining.pop(k)
                break
            if cross < 0:                                                      # a reflex corner is no ear
                continue
            if any(_inside(xy[j], a, b, c, eps) for j in remaining if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            remaining.pop(k)
            break
        else:
            raise ValueError("the edges of the polygon cross each other")
    if len(remaining) == 3:
        tris.append(tuple(remaining))
    return np.array(tris, dtype=np.int64)


def _self_intersects(xy, eps):
    """Do two edges that are not neighbours cross each other (a proper crossing, not a touch)? Quadratic: used for short outlines."""
    n = len(xy)
    a, b = xy[:, None, :], np.roll(xy, -1, axis=0)[:, None, :]
    c, d = xy[None, :, :], np.roll(xy, -1, axis=0)[None, :, :]

    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    crossing = (orient(a, b, c) * orient(a, b, d) < -eps * eps) & (orient(c, d, a) * orient(c, d, b) < -eps * eps)
    i = np.arange(n)
    gap = np.abs(i[:, None] - i[None, :])
    neighbours = (gap <= 1) | (gap == n - 1)
    return bool((crossing & ~neighbours).any())


def _inside(p, a, b, c, eps):
    s1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    s2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
    s3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
    return s1 >= -eps and s2 >= -eps and s3 >= -eps


# ================================================================================================ Polygon3D
class Polygon3D(Object3D):
    """Polygon(points, fill=None, color=None, thickness=1.5, closed=True) with (x, y, z) points (or 3D objects to follow)."""
    _PARAMS = Object3D._PARAMS + ("points", "fill", "color", "thickness", "closed")

    def __init__(self, points, fill=None, color=None, thickness=1.5, closed=True, **common):
        if isinstance(points, np.ndarray) and points.ndim == 2:
            points = [tuple(float(v) for v in row) for row in points]
        self.points, self.fill, self.color, self.thickness, self.closed = points, fill, color, thickness, closed
        super().__init__(**common)

    def _refs(self):
        return [p for p in self.points if isinstance(p, Object3D)] if isinstance(self.points, (list, tuple)) else []

    def _validate_extra(self):
        pts = self.points
        self._req(isinstance(pts, (list, tuple)) and len(pts) >= 2, "points needs a list of at least 2 points", "pass e.g. [(0, 0, 0), (1, 0, 0), (1, 1, 0)]")
        for p in pts:
            self._check_point(p, "points")
        self._req(isinstance(self.closed, bool), "closed must be True or False", "pass closed=True")
        self._req(_num(self.thickness) and self.thickness >= 0, f"thickness must be >= 0 (got {self.thickness!r})", "pass e.g. thickness=1.5 (pixels)")
        _rgb(self.color, self._name())
        _rgb(self.fill, self._name())
        if self.fill is not None:
            self._req(self.closed, "a polygon with a fill must be closed", "pass closed=True, or drop the fill")
            self._req(len(pts) >= 3, "a polygon with a fill needs at least 3 points", "give 3 or more points, or drop the fill")
            self._req(self.opacity == 1, "a filled polygon is drawn opaque for now: opacity must stay 1", "drop the fill to make the outline see-through")
            try:
                triangulate_polygon(self._world_points())
            except ValueError as e:
                fail(self._name(), f"this polygon cannot be filled: {e}", "check the order of the points, or drop the fill")

    def _world_points(self):
        return np.array([self._world(p) for p in self.points], dtype=np.float64).reshape(-1, 3)

    def world_position(self):
        return self._world_points().mean(axis=0)

    def _build(self, background, foreground):
        P = self._world_points()
        out = []
        if self.fill is not None:
            try:
                tris = triangulate_polygon(P)
            except ValueError:                                                   # a followed point moved and made it unfillable
                tris = np.empty((0, 3), np.int64)
            if len(tris):
                out.append(("mesh", P.copy(), tris, _rgb(self.fill, self._name()), 0.3))
        if self.thickness > 0:
            a, b = (P, np.roll(P, -1, axis=0)) if self.closed else (P[:-1], P[1:])
            colour = _rgb(self.color, self._name()) or tuple(float(v) for v in foreground)
            out.append(("lines", a, b, colour, float(self.thickness), float(self.opacity), OUTLINE_BIAS))
        return out


class _PointListDimensional(_Dimensional):
    """vv.Polygon: the coordinates of the points in the list pick the 2D or the 3D class."""

    def __call__(cls, *args, **kwargs):
        points = args[0] if args else kwargs.get("points")
        dims = set()
        if isinstance(points, np.ndarray) and points.ndim == 2 and points.shape[1] in (2, 3):
            dims = {points.shape[1]}
        elif isinstance(points, (list, tuple)):
            dims = {d for d in (_dim(p) for p in points) if d is not None}
        if len(dims) > 1:
            fail(cls.__name__, "the points of one polygon must all have the same number of coordinates",
                 "use (x, y) for all of them, or (x, y, z) for all of them")
        return (cls._d3 if 3 in dims else cls._d2)(*args, **kwargs)


class Polygon(metaclass=_PointListDimensional):
    """Polygon(points, ...): (x, y) points make the 2D polygon, (x, y, z) points a 3D polygon (see Polygon3D)."""
    _d2, _d3, _points = _Polygon2D, Polygon3D, ("points",)


# ================================================================================================ surfaces
@functools.lru_cache(maxsize=32)
def _quad_faces(nx, ny):
    """Two triangles for every cell of an nx x ny grid whose vertex (i, j) has index i * ny + j."""
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    a, b, c, d = (i * ny + j).ravel(), ((i + 1) * ny + j).ravel(), ((i + 1) * ny + j + 1).ravel(), (i * ny + j + 1).ravel()
    faces = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)
    faces.setflags(write=False)
    return faces


def colormap_colors(colormap, t):
    """Colours (N, 3) of 0..255 for numbers t in [0, 1] from a colormap name or function."""
    if callable(colormap):
        out = np.asarray(colormap(t), dtype=np.float64)
        if out.shape != (len(t), 3) or not np.isfinite(out).all():
            fail("Surface", f"the colormap function must return an array of shape ({len(t)}, 3) of colours", "return r, g, b between 0 and 255 for every number")
        return np.clip(out, 0, 255)
    pts = np.asarray(COLORMAPS[colormap], dtype=np.float64)
    xs = np.linspace(0, 1, len(pts))
    return np.column_stack([np.interp(t, xs, pts[:, c]) for c in range(3)])


def _range2(value, name, who):
    ok = isinstance(value, (tuple, list)) and len(value) == 2 and all(_num(v) for v in value) and value[0] < value[1]
    if not ok:
        fail(who, f"{name} must be (low, high) with low < high (got {value!r})", f"pass e.g. {name}=(-3, 3)")
    return float(value[0]), float(value[1])


class _GridSurface(Object3D):
    """A surface sampled on a regular grid of two parameters: evaluated when it is created or changed, drawn as triangles."""
    _SOLID = True
    _PARAMS = Object3D._PARAMS + ("function", "resolution", "color", "colormap", "color_range", "wireframe")
    _RANGES = ()                                         # the names of the two parameter ranges

    def _grid_size(self):
        r = self.resolution
        nx, ny = (r, r) if isinstance(r, int) and not isinstance(r, bool) else r if isinstance(r, (tuple, list)) and len(r) == 2 else (None, None)
        ok = all(isinstance(v, int) and not isinstance(v, bool) and 2 <= v <= MAX_GRID for v in (nx, ny))
        self._req(ok, f"resolution must be an integer, or two integers, from 2 to {MAX_GRID} (got {r!r})", "pass e.g. resolution=40 or resolution=(60, 30)")
        return nx, ny

    def _validate_extra(self):
        self._req(callable(self.function), f"function must be callable (got {self.function!r})", "pass e.g. lambda x, y: x ** 2 + y ** 2")
        _rgb(self.color, self._name())
        _rgb(self.wireframe, self._name())
        cm = self.colormap
        self._req(cm is None or callable(cm) or cm in COLORMAPS, f"unknown colormap {cm!r}", f"use one of {', '.join(COLORMAPS)}, a function, or None")
        cr = self.color_range
        self._req(cr is None or (isinstance(cr, (tuple, list)) and len(cr) == 2 and all(_num(v) for v in cr) and cr[0] < cr[1]),
                  f"color_range must be None or (low, high) with low < high (got {cr!r})", "pass e.g. color_range=(-1, 1)")
        nx, ny = self._grid_size()
        self.__dict__["_vertices"] = self._evaluate(nx, ny)                     # (nx * ny, 3) in the coordinates of the axes

    def refresh(self):
        """Evaluate the function again (call it after changing what the function reads) and redraw."""
        self._changed()

    def _call(self, *arrays):
        """Call the function on the grid. Numbers that are not finite (1/0, log of a negative) are expected: they become holes."""
        with np.errstate(all="ignore"):
            try:
                return self.function(*arrays)
            except (TypeError, ValueError, AttributeError):                      # written for single numbers: call it point by point
                try:
                    return np.vectorize(self.function, otypes=[float] * self._outputs)(*arrays)
                except Exception as e:
                    fail(self._name(), f"the function raised {type(e).__name__}: {e}", self._hint)
            except Exception as e:
                fail(self._name(), f"the function raised {type(e).__name__}: {e}", self._hint)

    def world_position(self):
        P = self._world(self._vertices)
        ok = np.isfinite(P).all(axis=1)
        return P[ok].mean(axis=0) if ok.any() else np.zeros(3)

    def _build(self, background, foreground):
        nx, ny = self._grid_size()
        P = np.array(self._world(self._vertices), dtype=np.float64)
        ok = np.isfinite(P).all(axis=1)
        faces = _quad_faces(nx, ny)
        faces = faces[ok[faces].all(axis=1)]
        P[~ok] = 0.0
        out = []
        if len(faces):
            if self.colormap is not None:
                z = P[faces, 2].mean(axis=1)
                lo, hi = self.color_range if self.color_range is not None else (float(P[ok, 2].min()), float(P[ok, 2].max()))
                t = np.clip((z - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(z), 0.5)
                colour = colormap_colors(self.colormap, t)
            else:
                colour = _rgb(self.color, self._name()) or DEFAULT_SOLID
            out.append(("mesh", P, faces, colour, 0.3))
        if self.wireframe is not None:
            idx = np.arange(nx * ny).reshape(nx, ny)
            a = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
            b = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
            keep = ok[a] & ok[b]
            if keep.any():
                out.append(("lines", P[a[keep]], P[b[keep]], _rgb(self.wireframe, self._name()), 1.0, 1.0, OUTLINE_BIAS))
        return out


class Surface3D(_GridSurface):
    """Surface3D(function, x_range, y_range, resolution=40, color=None, colormap=None, color_range=None, wireframe=None)."""
    _PARAMS = _GridSurface._PARAMS + ("x_range", "y_range")
    _outputs = 1
    _hint = "it must accept two arrays x and y and return z of the same shape, e.g. lambda x, y: np.sin(x) * y"

    def __init__(self, function, x_range, y_range, resolution=40, color=None, colormap=None, color_range=None, wireframe=None, **common):
        self.function, self.x_range, self.y_range, self.resolution = function, x_range, y_range, resolution
        self.color, self.colormap, self.color_range, self.wireframe = color, colormap, color_range, wireframe
        super().__init__(**common)

    def _evaluate(self, nx, ny):
        x0, x1 = _range2(self.x_range, "x_range", self._name())
        y0, y1 = _range2(self.y_range, "y_range", self._name())
        X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny), indexing="ij")
        Z = self._call(X, Y)
        try:
            Z = np.broadcast_to(np.asarray(Z, dtype=np.float64), X.shape)
        except (TypeError, ValueError):
            fail(self._name(), f"the function must return z with the shape of x and y {X.shape} (got {np.shape(Z)})", self._hint)
        return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


class ParametricSurface3D(_GridSurface):
    """ParametricSurface3D(function, u_range, v_range, resolution=40, color=None, colormap=None, color_range=None, wireframe=None)."""
    _PARAMS = _GridSurface._PARAMS + ("u_range", "v_range")
    _outputs = 3
    _hint = "it must accept two arrays u and v and return (x, y, z), each of the same shape, e.g. lambda u, v: (np.cos(u), np.sin(u), v)"

    def __init__(self, function, u_range, v_range, resolution=40, color=None, colormap=None, color_range=None, wireframe=None, **common):
        self.function, self.u_range, self.v_range, self.resolution = function, u_range, v_range, resolution
        self.color, self.colormap, self.color_range, self.wireframe = color, colormap, color_range, wireframe
        super().__init__(**common)

    def _evaluate(self, nu, nv):
        u0, u1 = _range2(self.u_range, "u_range", self._name())
        v0, v1 = _range2(self.v_range, "v_range", self._name())
        U, V = np.meshgrid(np.linspace(u0, u1, nu), np.linspace(v0, v1, nv), indexing="ij")
        result = self._call(U, V)
        try:
            if len(result) != 3:
                raise ValueError
            X, Y, Z = (np.broadcast_to(np.asarray(c, dtype=np.float64), U.shape) for c in result)
        except (TypeError, ValueError):
            fail(self._name(), "the function must return three values (x, y, z), each a number or an array of the shape of u and v", self._hint)
        return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
