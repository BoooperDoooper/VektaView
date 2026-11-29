"""Dots: many dots at once, held in one array. vv.Dots with (x, y, z) positions is the 3D version (Dots3D).

    scene = vv.Scene3D()
    axes = vv.Axes3D(x_range=(-5, 5, 1), y_range=(-5, 5, 1), z_range=(-5, 5, 1))
    cloud = vv.Dots(np.random.default_rng(0).normal(size=(10_000, 3)), radius=2, fill="cyan").to_axes(axes)

    cloud.update(new_positions)                 # in the frame callback: copies into the array the Dots owns, redraws
    cloud.update(new_positions, values=speed)   # ...and the numbers that colour the dots

Why one object for many dots. A Python object per particle costs memory and, worse, a Python call per particle per frame; one
array of shape (N, 3) is updated by numpy in one go and drawn by one call. So the Dots OWNS an (N, 3) float array of positions,
and your simulation owns its own state (positions, velocities, ...) and hands the positions over with update(...). The price is
that individual dots are not objects: you cannot drag one, or give one its own callbacks, or follow one with a Line.
(A Sphere3D or Dot per particle is still right for a handful of particles that must be objects.)

Parameters
  positions    (N, 3) array or list of (x, y, z), in the coordinate system of the axes (.to_axes(axes)); copied, finite
  radius       size in pixels (a number, or one per dot: an array of N numbers); dots are discs that stay the same size on
               the screen whatever the distance, like Dot((x, y, z)) and unlike a Sphere3D
  fill, color  one colour (a name, "#rrggbb" or (r, g, b)), or an (N, 3) array of colours 0..255, one per dot; fill wins over
               color; both None means the theme foreground
  values       N numbers (e.g. speeds) coloured with `colormap` ("viridis", "plasma", "coolwarm", "rainbow" or a function) from
               value_range=(low, high), or from the smallest to the largest value when it is left out; values win over fill
  opacity      0..1 for all of them
A dot whose position is not a finite number (a simulation that blew up) is not drawn; the others are.
Positions are the array itself: `dots.positions` returns it, you may write into it, and then call dots.touch(). dots.update(...)
does both for you, and checks the shape.
"""
import numpy as np

from ..core.errors import fail
from ..d2.objects import _num
from .objects3d import Object3D, _Dimensional, _rgb
from .surfaces3d import COLORMAPS, colormap_colors

try:                                                     # the 2D Dots, if this build has one
    from ..d2.dots import Dots as _Dots2D
except ImportError:
    _Dots2D = None


_LUT = {}


def _lut(name):
    """The 1024 colours of a named colormap, made once: colouring N dots is then one table look-up, not three interpolations."""
    if name not in _LUT:
        _LUT[name] = colormap_colors(name, np.linspace(0.0, 1.0, 1024))
    return _LUT[name]


def _positions(value, who):
    try:
        p = np.array(value, dtype=np.float64, order="C")        # a copy: the Dots owns its array
    except (TypeError, ValueError):
        p = None
    if p is None or p.ndim != 2 or p.shape[1] != 3 or len(p) == 0:
        fail(who, f"positions must be an array of shape (N, 3) with N >= 1 (got {None if p is None else p.shape})",
             "pass e.g. np.zeros((1000, 3)) or [(0, 0, 0), (1, 2, 3)]")
    if not np.isfinite(p).all():
        fail(who, "positions must be finite numbers", "check the simulation for NaN or inf")
    return p


class Dots3D(Object3D):
    """Dots(positions, radius=2, fill=None, color=None, values=None, colormap=None, value_range=None) with (x, y, z) positions."""
    _PARAMS = Object3D._PARAMS + ("_positions", "radius", "fill", "color", "values", "colormap", "value_range")
    _ALIAS = {"positions": "_positions"}

    def __init__(self, positions, radius=2.0, fill=None, color=None, values=None, colormap=None, value_range=None, **common):
        self._positions = _positions(positions, "Dots")
        self.__dict__["_mine"] = self._positions
        self.radius, self.fill, self.color = radius, fill, color
        self.values, self.colormap, self.value_range = values, colormap, value_range
        super().__init__(**common)

    # ---- validation -------------------------------------------------------------------------------------------------------------
    def _validate_extra(self):
        d = self.__dict__
        if self._positions is not d.get("_mine"):                  # something the caller handed over: copy it, the Dots must never
            d["_positions"] = _positions(self._positions, self._name())   # write into (or be changed through) an array somebody else holds
            d["_mine"] = d["_positions"]
        n = len(self._positions)
        r = self.radius
        if isinstance(r, (np.ndarray, list, tuple)):
            r = np.array(r, dtype=np.float64)
            self._req(r.shape == (n,) and np.isfinite(r).all() and (r >= 0).all(),
                      f"radius must be one number >= 0 or {n} of them, one per dot (got shape {r.shape})", "pass e.g. radius=2, or an array with one radius per dot")
            d["radius"] = r
        else:
            self._req(_num(r) and r >= 0, f"radius must be a number >= 0 (pixels) or one per dot (got {r!r})", "pass e.g. radius=2")
        for name in ("fill", "color"):
            c = getattr(self, name)
            if isinstance(c, np.ndarray) or (isinstance(c, (list, tuple)) and len(c) and isinstance(c[0], (list, tuple, np.ndarray))):
                a = np.array(c, dtype=np.float64)
                self._req(a.shape == (n, 3) and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 255,
                          f"{name} must be one colour or an array of shape ({n}, 3) with values 0..255 (got shape {a.shape})", f"pass e.g. {name}='cyan', or one (r, g, b) per dot")
                d[name] = a
            else:
                _rgb(c, self._name())
        if self.values is not None:
            v = np.array(self.values, dtype=np.float64)
            self._req(v.shape == (n,), f"values must be {n} numbers, one per dot (got shape {v.shape})", "pass an array with one value per dot, e.g. the speeds")
            self._req(self.colormap is not None, "values need a colormap to turn them into colours", f"pass colormap='viridis' (or {', '.join(repr(m) for m in COLORMAPS)}, or a function)")
            d["values"] = v
        cm = self.colormap
        self._req(cm is None or callable(cm) or cm in COLORMAPS, f"unknown colormap {cm!r}", f"use one of {', '.join(COLORMAPS)}, a function, or None")
        vr = self.value_range
        self._req(vr is None or (isinstance(vr, (tuple, list)) and len(vr) == 2 and all(_num(x) for x in vr) and vr[0] < vr[1]),
                  f"value_range must be None or (low, high) with low < high (got {vr!r})", "pass e.g. value_range=(0, 10)")

    # ---- the positions: an array the Dots owns ------------------------------------------------------------------------------------------
    @property
    def positions(self):
        """The (N, 3) array of positions, in the numbers of the axes. Write into it, then call touch()."""
        return self._positions

    @positions.setter
    def positions(self, value):
        setattr(self, "_positions", value)                     # copied and validated, and undone if it fails

    def __len__(self):
        return len(self._positions)

    def touch(self):
        """Call after changing .positions (or .values) in place: the scene redraws."""
        d = self.__dict__
        d["_version"] += 1
        d["_cache"] = None
        self._scene._touch()

    def update(self, positions=None, values=None):
        """Copy new positions (and values) into the arrays the Dots owns, in place, and redraw. The number of dots must not change;
        for that use set(positions=..., values=...). Faster than set(...): nothing else is re-checked."""
        if positions is not None:
            p = np.asarray(positions, dtype=np.float64)
            self._req(p.shape == self._positions.shape, f"update needs positions of shape {self._positions.shape} (got {p.shape})",
                      "to change the number of dots use .set(positions=...)")
            np.copyto(self._positions, p)
        if values is not None:
            v = np.asarray(values, dtype=np.float64)
            self._req(self.values is not None and v.shape == self.values.shape, f"update needs values of shape {None if self.values is None else self.values.shape} (got {v.shape})",
                      "make the Dots with values=... first")
            np.copyto(self.values, v)
        self.touch()

    # ---- where it is, and how it is drawn -------------------------------------------------------------------------------------------------
    def world_position(self):
        """The centre of the dots (the mean of those with finite positions), in world coordinates."""
        w = np.asarray(self._world(self._positions))
        ok = np.isfinite(w).all(axis=1)
        return w[ok].mean(axis=0) if ok.any() else np.zeros(3)

    def _colours(self, n, foreground):
        if self.values is not None:
            lo, hi = self.value_range if self.value_range is not None else (float(self.values.min()), float(self.values.max()))
            t = np.clip((self.values - lo) / (hi - lo), 0, 1) if hi > lo else np.full(n, 0.5)
            if callable(self.colormap):
                return colormap_colors(self.colormap, t)
            return _lut(self.colormap)[np.rint(t * 1023).astype(np.intp)]
        for c in (self.fill, self.color):
            if isinstance(c, np.ndarray):
                return c
            if c is not None:
                return _rgb(c, self._name())
        return tuple(float(v) for v in foreground)

    def _build(self, background, foreground):
        n = len(self._positions)
        W = self._world(self._positions)
        colour, radius = self._colours(n, foreground), self.radius
        ok = np.isfinite(W).all(axis=1)
        if not ok.all():                                        # a dot that went off to nan / inf is simply not drawn
            if isinstance(colour, np.ndarray) and colour.ndim == 2:
                colour = colour[ok]
            if isinstance(radius, np.ndarray):
                radius = radius[ok]
            W = W[ok]
        if not len(W):
            return []
        return [("points", W, colour, radius if isinstance(radius, np.ndarray) else float(radius), float(self.opacity))]


class _DotsDimensional(_Dimensional):
    """vv.Dots: positions of shape (N, 2) make the 2D Dots (if this build has them), positions of shape (N, 3) the 3D Dots."""

    def __call__(cls, *args, **kwargs):
        positions = args[0] if args else kwargs.get("positions")
        dim = None
        try:
            shape = np.shape(positions)
            dim = shape[1] if len(shape) == 2 and shape[1] in (2, 3) else None
        except (TypeError, ValueError):
            dim = None
        if dim == 3 or cls._d2 is None:
            return cls._d3(*args, **kwargs)
        return cls._d2(*args, **kwargs)

    def __instancecheck__(cls, obj):
        return isinstance(obj, cls._d3) or (cls._d2 is not None and isinstance(obj, cls._d2))


class Dots(metaclass=_DotsDimensional):
    """Dots(positions, ...): positions (N, 2) make the 2D Dots, positions (N, 3) the 3D Dots (see Dots3D)."""
    _d2, _d3, _points = _Dots2D, Dots3D, ("positions",)
