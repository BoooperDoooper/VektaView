"""VectorField: a field F(x, y, z) drawn as a grid of small arrows. Arrow length and colour show the strength.

    scene = vv.Scene3D()
    axes = vv.Axes3D(x_range=(-4, 4, 2), y_range=(-4, 4, 2), z_range=(-4, 4, 2))

    swirl = vv.VectorField(lambda x, y, z: (-y, x, 0 * z), ranges=((-4, 4), (-4, 4), (-4, 4)), shape=7).to_axes(axes)

vv.VectorField(function, ranges, shape=8, scale="auto", normalize=False, anchor="middle", head="barbs", head_fraction=0.3,
               color=None, colormap="viridis", color_scale="linear", value_range=None, thickness=1.0)
  function     f(a, b, c) -> (Fa, Fb, Fc): called ONCE with three numpy arrays (the first, second and third coordinate of every grid
               point, all of the same shape), so write it with numpy operations and not with `if`. It returns the three components of
               the field as arrays (or numbers, for a constant component: 0 * z keeps the shape), or one array of shape (..., 3).
               The numbers it receives are the coordinates of the axes the field is bound to (x, y, z; or r, theta, z; or r, theta,
               phi). The vector it returns is always a WORLD vector (Fx, Fy, Fz): on curved axes this is how you say the direction.
  ranges       ((lo, hi), (lo, hi), (lo, hi)): the region, in the numbers of the axes (the end points are grid points).
               In a full turn of an angle give the last angle one step short of the first (0 to 315 for steps of 45), or the first
               and the last arrows lie on top of each other.
  shape        grid points along each direction: one number for all three, or three numbers (n1, n2, n3). At most 100,000 points.
  scale        "auto": the longest arrow is 0.9 of the distance between neighbouring grid points. A number: world length per unit
               of field strength (use it when the field changes in time, so the arrows do not rescale by themselves).
  normalize    True: all arrows have the same length (scale then is that length, "auto" is 0.8 of the grid distance): only the
               direction is drawn, the strength is left to the colour.
  anchor       where the arrow sits on its grid point: "tail", "middle" or "tip".
  head         "barbs": four short lines make the head (cheap: 5 line segments per arrow); "cone": a solid cone (opaque, 12 faces).
  head_fraction  length of the head as a fraction of the arrow.
  color        one colour for all arrows, or None to colour by strength with `colormap` ("viridis", "plasma", "coolwarm", "rainbow"
               or a function from numbers 0..1 to an (N, 3) array of colours), over value_range=(low, high) or from the weakest to
               the strongest arrow. Arrows are grouped into 16 colour steps, which is invisible and keeps the drawing fast.
  color_scale  "log" colours by log10 of the strength, for fields that run over many powers of ten (a point charge).
Grid points where the field is zero, or not a finite number (the singularity of a point charge), get no arrow.
refresh()      evaluates the function again: call it after something the function reads (a slider, the time) has changed.
vectors()      -> (points, vectors, nodes): the world position of every grid point, the world vector there and the axes numbers.
"""
import math

import numpy as np

from ..core.errors import fail
from ..d2.objects import _num
from .objects3d import Object3D, _rgb
from .surfaces3d import COLORMAPS, colormap_colors

MAX_POINTS = 100_000
STEPS = 16                                    # colour steps
ANCHORS = {"tail": 0.0, "middle": 0.5, "tip": 1.0}
CONE_SIDES = 8


class VectorField(Object3D):
    _PARAMS = Object3D._PARAMS + ("function", "ranges", "shape", "scale", "normalize", "anchor", "head", "head_fraction", "color", "colormap",
                                  "color_scale", "value_range", "thickness")

    def __init__(self, function, ranges, shape=8, scale="auto", normalize=False, anchor="middle", head="barbs", head_fraction=0.3,
                 color=None, colormap="viridis", color_scale="linear", value_range=None, thickness=1.0, **common):
        self.function, self.ranges, self.shape, self.scale, self.normalize = function, ranges, shape, scale, normalize
        self.anchor, self.head, self.head_fraction, self.color, self.colormap = anchor, head, head_fraction, color, colormap
        self.color_scale, self.value_range, self.thickness = color_scale, value_range, thickness
        super().__init__(**common)

    # ---- validation -------------------------------------------------------------------------------------------------------------
    def _validate_extra(self):
        d = self.__dict__
        self._req(callable(self.function), "function must be callable", "pass e.g. lambda x, y, z: (-y, x, 0 * z)")
        r = self.ranges
        self._req(isinstance(r, (tuple, list)) and len(r) == 3 and all(isinstance(p, (tuple, list)) and len(p) == 2 and all(_num(v) for v in p) and p[0] < p[1] for p in r),
                  f"ranges must be three (low, high) pairs with low < high (got {r!r})", "pass e.g. ranges=((-4, 4), (-4, 4), (0, 6))")
        d["ranges"] = tuple((float(p[0]), float(p[1])) for p in r)
        s = self.shape
        s = (s,) * 3 if isinstance(s, int) and not isinstance(s, bool) else tuple(s) if isinstance(s, (tuple, list)) else None
        self._req(s is not None and len(s) == 3 and all(isinstance(k, int) and not isinstance(k, bool) and k >= 1 for k in s),
                  f"shape must be a whole number >= 1 or three of them (got {self.shape!r})", "pass e.g. shape=8 or shape=(10, 10, 4)")
        self._req(s[0] * s[1] * s[2] <= MAX_POINTS, f"shape {s} has {s[0] * s[1] * s[2]:,} grid points, more than {MAX_POINTS:,}", "use fewer grid points")
        d["shape"] = tuple(s)
        self._req(self.scale == "auto" or (_num(self.scale) and self.scale > 0), f"scale must be 'auto' or a number > 0 (got {self.scale!r})", "pass e.g. scale=0.5")
        self._req(isinstance(self.normalize, bool), "normalize must be True or False", "pass normalize=True")
        self._req(self.anchor in ANCHORS, f"anchor must be 'tail', 'middle' or 'tip' (got {self.anchor!r})", "pass e.g. anchor='tail'")
        self._req(self.head in ("barbs", "cone"), f"head must be 'barbs' or 'cone' (got {self.head!r})", "pass e.g. head='cone'")
        self._req(self.head != "cone" or self.opacity == 1, "cone heads are solid and drawn opaque: opacity must stay 1", "use head='barbs' for see-through fields")
        self._req(_num(self.head_fraction) and 0 < self.head_fraction <= 1, f"head_fraction must be in (0, 1] (got {self.head_fraction!r})", "pass e.g. head_fraction=0.3")
        _rgb(self.color, self._name())
        cm = self.colormap
        self._req(callable(cm) or cm in COLORMAPS, f"unknown colormap {cm!r}", f"use one of {', '.join(COLORMAPS)} or a function")
        self._req(self.color_scale in ("linear", "log"), f"color_scale must be 'linear' or 'log' (got {self.color_scale!r})", "pass e.g. color_scale='log'")
        vr = self.value_range
        self._req(vr is None or (isinstance(vr, (tuple, list)) and len(vr) == 2 and all(_num(v) for v in vr) and vr[0] < vr[1] and (self.color_scale == "linear" or vr[0] > 0)),
                  f"value_range must be None or (low, high) with low < high (and low > 0 for a log scale) (got {vr!r})", "pass e.g. value_range=(0, 5)")
        self._req(_num(self.thickness) and self.thickness >= 0, f"thickness must be >= 0 (got {self.thickness!r})", "pass e.g. thickness=1 (pixels)")

    # ---- sampling the field ------------------------------------------------------------------------------------------------------
    def vectors(self):
        """(points, vectors, nodes): (M, 3) arrays of the world position of every grid point, the world vector there, and the grid
        point in the numbers of the axes, M = n1 * n2 * n3, in the order of numpy.meshgrid(indexing='ij')."""
        axes = [np.linspace(lo, hi, k) if k > 1 else np.array([(lo + hi) / 2]) for (lo, hi), k in zip(self.ranges, self.shape)]
        A, B, C = np.meshgrid(*axes, indexing="ij")
        try:
            out = self.function(A, B, C)
        except Exception as e:
            fail(self._name(), f"function failed: {type(e).__name__}: {e}", "it is called once with three numpy arrays; write it with numpy operations")
        try:
            if isinstance(out, (tuple, list)) and len(out) == 3:
                F = np.stack([np.broadcast_to(np.asarray(c, dtype=np.float64), A.shape) for c in out], axis=-1)
            else:
                F = np.asarray(out, dtype=np.float64)
                if F.shape != A.shape + (3,):
                    raise ValueError
        except (ValueError, TypeError):
            fail(self._name(), "function must return three components (Fx, Fy, Fz), numbers or arrays of the grid's shape, or one array of shape (..., 3)",
                 "e.g. lambda x, y, z: (-y, x, 0 * z): a constant component needs 0 * z to take the shape")
        nodes = np.stack([A, B, C], axis=-1).reshape(-1, 3)
        return self._world(nodes), F.reshape(-1, 3), nodes

    def refresh(self):
        """Call after something the function reads has changed: the field is evaluated again at the next frame."""
        d = self.__dict__
        d["_version"] += 1
        d["_cache"] = None
        self._scene._touch()

    def world_position(self):
        """The middle of the grid, in world coordinates."""
        axes = [np.array([(lo + hi) / 2]) for lo, hi in self.ranges]
        return self._world(np.array([[a[0] for a in axes]]))[0]

    def _spacing(self, W):
        """The distance between neighbouring grid points (the smallest of the three directions, typical value): sets the arrow size."""
        G = W.reshape(self.shape + (3,))
        found = []
        for axis, k in enumerate(self.shape):
            if k > 1:
                steps = np.linalg.norm(np.diff(G, axis=axis), axis=-1)
                steps = steps[np.isfinite(steps) & (steps > 0)]
                if len(steps):
                    found.append(float(np.median(steps)))
        if found:
            return min(found)
        finite = W[np.isfinite(W).all(axis=1)]
        return float(np.ptp(finite, axis=0).max()) or 1.0 if len(finite) else 1.0

    # ---- the drawing -------------------------------------------------------------------------------------------------------------
    def _colour_steps(self, mag, foreground):
        """(step index per arrow, the colour of every step)."""
        if self.color is not None:
            return np.zeros(len(mag), dtype=np.intp), [np.array(_rgb(self.color, self._name()))]
        if self.value_range is not None:
            lo, hi = self.value_range
        else:
            lo, hi = float(mag.min()), float(mag.max())
        if self.color_scale == "log":
            lo = max(lo, 1e-300)
            hi = max(hi, lo)
            with np.errstate(divide="ignore"):
                t = (np.log10(np.maximum(mag, 1e-300)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) if hi > lo else np.full(len(mag), 0.5)
        else:
            t = (mag - lo) / (hi - lo) if hi > lo else np.full(len(mag), 0.5)
        index = np.rint(np.clip(t, 0, 1) * (STEPS - 1)).astype(np.intp)
        return index, list(colormap_colors(self.colormap, np.linspace(0.0, 1.0, STEPS)))

    def _build(self, background, foreground):
        W_all, F_all, _nodes = self.vectors()
        spacing = self._spacing(W_all)
        with np.errstate(invalid="ignore", over="ignore"):
            mag = np.linalg.norm(F_all, axis=1)
            ok = np.isfinite(W_all).all(axis=1) & np.isfinite(F_all).all(axis=1) & (mag > 0)
        if not ok.any():
            return []
        W, F, mag = W_all[ok], F_all[ok], mag[ok]
        u = F / mag[:, None]
        if self.normalize:
            length = np.full(len(mag), 0.8 * spacing if self.scale == "auto" else float(self.scale))
        else:
            length = mag * (0.9 * spacing / float(mag.max()) if self.scale == "auto" else float(self.scale))
        tail = W - ANCHORS[self.anchor] * length[:, None] * u
        tip = tail + length[:, None] * u
        head = self.head_fraction * length
        base = tip - head[:, None] * u
        radius = 0.35 * head
        helper = np.where((np.abs(u[:, 0]) < 0.9)[:, None], np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        e1 = np.cross(u, helper)
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(u, e1)
        step, colours = self._colour_steps(mag, foreground)
        thickness, opacity = float(self.thickness), float(self.opacity)
        out = []
        for k in np.unique(step):
            s = step == k
            rgb = tuple(float(v) for v in colours[int(k)])
            if self.head == "barbs":
                angle = np.arange(4) * (math.pi / 2)
                ring = base[s][:, None, :] + radius[s][:, None, None] * (np.cos(angle)[None, :, None] * e1[s][:, None, :] + np.sin(angle)[None, :, None] * e2[s][:, None, :])
                A = np.vstack([tail[s], np.repeat(tip[s], 4, axis=0)])
                B = np.vstack([base[s], ring.reshape(-1, 3)])
                out.append(("lines", A, B, rgb, thickness, opacity))
            else:
                if thickness > 0:
                    out.append(("lines", tail[s], base[s], rgb, thickness, opacity))
                out.append(self._cones(base[s], tip[s], radius[s], e1[s], e2[s], rgb))
        return out

    @staticmethod
    def _cones(base, tip, radius, e1, e2, rgb):
        """One mesh with a solid cone per arrow: CONE_SIDES ring vertices, the apex, the centre of the base."""
        m, S = len(base), CONE_SIDES
        angle = np.arange(S) * (2 * math.pi / S)
        ring = base[:, None, :] + radius[:, None, None] * (np.cos(angle)[None, :, None] * e1[:, None, :] + np.sin(angle)[None, :, None] * e2[:, None, :])
        verts = np.concatenate([ring, tip[:, None, :], base[:, None, :]], axis=1).reshape(-1, 3)          # per arrow: S ring, apex S, centre S + 1
        i, n = np.arange(S), (np.arange(S) + 1) % S
        template = np.vstack([np.column_stack([i, n, np.full(S, S)]), np.column_stack([n, i, np.full(S, S + 1)])])
        faces = (template[None, :, :] + (np.arange(m) * (S + 2))[:, None, None]).reshape(-1, 3).astype(np.int64)
        return ("mesh", verts, faces, rgb, 0.45)
