"""Axes3D: a visible coordinate system inside a Scene3D: cartesian (default), cylindrical or spherical.

    scene = vv.Scene3D()
    axes = vv.Axes3D(x_range=(-5, 5, 1), y_range=(-5, 5, 1), z_range=(0, 6, 2), grid="xy")                      # cartesian
    tube = vv.Axes3D(coordinates="cylindrical", r_range=(0, 4, 1), theta_range=(0, 360, 45), z_range=(0, 5, 1), angle_unit="degrees")
    globe = vv.Axes3D(coordinates="spherical", r_range=(0, 4, 1), theta_range=(0, 180, 45), phi_range=(0, 360, 45), angle_unit="degrees", grid="sphere")

Ranges are (min, max, step) (the step may be left out: it is then chosen). Which ranges a system takes
    cartesian     x_range, y_range, z_range                     points are (x, y, z)
    cylindrical   r_range, theta_range, z_range                 points are (r, theta, z)       theta: azimuth, from +x towards +y
    spherical     r_range, theta_range, phi_range               points are (r, theta, phi)     theta: POLAR angle from +z, phi: azimuth
Angles are radians unless angle_unit="degrees". Details and formulas: curved3d.py. `.to_world(points)` turns the numbers of a
point (or an (N, 3) array) into world coordinates (x, y, z) and `.to_data(world)` does the opposite (angles in the range's turn).
3D objects are placed in these axes with `.to_axes(axes)`: their positions are then read in this coordinate system. Lengths
(radius, size, height) stay world units, and so does the direction `axis` of a cylinder or cone. A line between two points is the
straight segment between them. A Surface3D grid runs over the first two coordinates of the axes (z = f(x, y), z = f(r, theta));
for a surface that is easier to say with another pair, such as r = f(theta, phi), use ParametricSurface3D and return the three
coordinates (r, theta, phi).

What is drawn: three things, and only these, each with its own switch (as in 2D, where a hidden Axes keeps its coordinates)
  axis        the three axes, one per coordinate, in red / green / blue (or one colour `color`), with an arrow tip at the
              positive end (arrow_tips) and a letter (labels). Cartesian x y z; cylindrical a ray for r, a circle for theta,
              the z axis; spherical a ray for r, a meridian for theta, a circle for phi.
  show_ticks  tick marks at every step, with numbers next to them; tick_labels=False keeps the marks and drops the numbers.
              Angles read 45° or π/4. (Called show_ticks, like 2D.)
  grid        None (the default: no grid), "xy" (the floor: a polar grid with circles and spokes for cylindrical and spherical
              axes; "polar" is the same), "xz", "yz" (rectangular), "sphere" (parallels and meridians on the outer sphere,
              spherical only), or several as a tuple. In 2D a grid is True or False; in 3D it names the plane(s).
axis=False, show_ticks=False, grid=None draws nothing: an empty space that still converts coordinates and still frames the
camera (the ranges give the box). The letters and numbers are text, which the painter writes on top of the picture at the pixel
each point projects to. While the scene still has its default camera, creating the axes frames them.
"""
import math

import numpy as np

from ..core import _context
from ..core.colors import parse_color
from .curved3d import (LABEL_GAP, MAX_TICKS, TIP_LENGTH, TIP_RADIUS, SEGMENTS, SYSTEMS, fmt, mix as _mix, nice_step, parse_range as _range, tick_values)
from ..core.errors import fail
from ..d2.objects import _num
from .scene3d import not_2d

PLANES = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
RANGE_NAMES = ("x_range", "y_range", "z_range", "r_range", "theta_range", "phi_range")
STYLE = ("grid", "show_ticks", "tick_labels", "labels", "axis", "arrow_tips", "color", "thickness")


class Axes3D:
    def __init__(self, scene=None, x_range=None, y_range=None, z_range=None, grid=None, show_ticks=True, tick_labels=True, labels="auto",
                 axis=True, arrow_tips=True, color=None, thickness=1.5, coordinates="cartesian", r_range=None, theta_range=None,
                 phi_range=None, angle_unit="radians", ticks=None):
        if ticks is not None:
            self._unknown("ticks")
        window = _context.current("Axes3D")
        if scene is None:
            scene = getattr(window, "_last_scene", None)
            if scene is None:
                fail("Axes3D", "there is no Scene3D to put the axes in", "create one first: scene = vv.Scene3D(), or pass scene=...")
        from .scene3d import Scene3D
        if not isinstance(scene, Scene3D):
            fail("Axes3D", f"scene must be a Scene3D (got {scene!r})", "pass the Scene3D these axes belong to")
        if coordinates not in ("cartesian", *SYSTEMS):
            fail("Axes3D", f"coordinates must be 'cartesian', 'cylindrical' or 'spherical' (got {coordinates!r})", "pass e.g. coordinates='cylindrical'")
        if angle_unit not in ("radians", "degrees"):
            fail("Axes3D", f"angle_unit must be 'radians' or 'degrees' (got {angle_unit!r})", "pass e.g. angle_unit='degrees'")
        d = self.__dict__
        d.update(_scene=scene, _version=0, _built=None, _labels_cache=None, _system=None, visible=True, coordinates=coordinates, angle_unit=angle_unit)
        d.update(x_range=x_range, y_range=y_range, z_range=z_range, r_range=r_range, theta_range=theta_range, phi_range=phi_range,
                 grid=grid, show_ticks=show_ticks, tick_labels=tick_labels, labels=labels, axis=axis, arrow_tips=arrow_tips, color=color, thickness=thickness)
        self._check()
        scene._axes.append(self)
        scene._axes_changed()

    @property
    def to_window(self):
        not_2d("to_axes")

    # ---- validation and editing ---------------------------------------------------------------------------------------
    def _range_names(self):
        d = self.__dict__
        if d["coordinates"] == "cartesian":
            return ("x_range", "y_range", "z_range")
        return SYSTEMS[d["coordinates"]].names

    def _settable(self):
        return self._range_names() + STYLE + ("visible",)

    def _check(self):
        d = self.__dict__
        kind = d["coordinates"]
        if kind == "cartesian":
            extra = [n for n in RANGE_NAMES[3:] if d[n] is not None]
            if extra:
                fail("Axes3D", f"cartesian axes use x_range, y_range, z_range (got {', '.join(extra)})",
                     "pass x_range, y_range, z_range, or coordinates='cylindrical' / 'spherical'")
            for name in ("x_range", "y_range", "z_range"):
                d[name] = _range((-5, 5, 1) if d[name] is None else d[name], name)
            d["_system"] = None
            default_labels = ("x", "y", "z")
            planes = set(PLANES)
        else:
            system, ranges = SYSTEMS[kind].make({n: d[n] for n in RANGE_NAMES}, d["angle_unit"])
            for n in RANGE_NAMES:
                d[n] = ranges.get(n)
            d["_system"] = system
            default_labels = system.default_labels
            planes = set(PLANES) | set(system.grids)
        g = d["grid"]
        if g is not None and not isinstance(g, (str, tuple, list)):
            fail("Axes3D", f"grid must be None, a plane name or a tuple of names, not {g!r}",
                 "in 3D a grid names its plane: grid='xy' (or 'xz', 'yz'); grid=None for no grid (the default)")
        g = () if g is None else ((g,) if isinstance(g, str) else tuple(g))
        if not all(p in planes for p in g):
            fail("Axes3D", f"grid must be None, one of {', '.join(repr(p) for p in sorted(planes))}, or a tuple of them (got {d['grid']!r})", "pass e.g. grid='xy'")
        d["grid"] = tuple(dict.fromkeys(g))
        for name in ("show_ticks", "tick_labels", "axis", "arrow_tips", "visible"):
            if not isinstance(d[name], bool):
                fail("Axes3D", f"{name} must be True or False (got {d[name]!r})", f"pass {name}=True")
        lab = d["labels"]
        if isinstance(lab, str) and lab == "auto":
            d["labels"] = tuple(default_labels)
        elif lab is None or lab is False:
            d["labels"] = (None, None, None)
        elif not (isinstance(lab, (tuple, list)) and len(lab) == 3 and all(s is None or isinstance(s, str) for s in lab)):
            fail("Axes3D", f"labels must be three strings (or None to hide one) (got {lab!r})", "pass e.g. labels=('x', 'y', 'z')")
        else:
            d["labels"] = tuple(lab)
        c = d["color"]
        if c is not None:
            if isinstance(c, str):
                c = parse_color(c, "Axes3D")
            elif not (isinstance(c, (tuple, list)) and len(c) == 3 and all(_num(v) and 0 <= v <= 255 for v in c)):
                fail("Axes3D", f"color must be None, a name or (r, g, b) (got {c!r})", "pass e.g. color='white'")
            d["color"] = tuple(float(v) for v in c)
        if not (_num(d["thickness"]) and d["thickness"] > 0):
            fail("Axes3D", f"thickness must be > 0 (got {d['thickness']!r})", "pass e.g. thickness=2")

    def __setattr__(self, name, value):
        if name not in self._settable():
            self._unknown(name)
        self.set(**{name: value})

    def _unknown(self, name):
        if name == "ticks":
            fail("Axes3D", "ticks was renamed show_ticks, the name 2D axes use", "write show_ticks=False (tick_labels=False keeps the marks and drops the numbers)")
        if name in ("coordinates", "angle_unit"):
            fail("Axes3D", f"{name} cannot be changed after the axes are made", "make new axes (and move the objects with .to_axes(new_axes))")
        if name in RANGE_NAMES:
            fail("Axes3D", f"{self.coordinates} axes have no {name}", f"their ranges are {', '.join(self._range_names())}")
        fail("Axes3D", f"unknown or read-only parameter {name!r}", f"settable: {', '.join(self._settable())}")

    def set(self, **kwargs):
        d = self.__dict__
        for k in kwargs:
            if k not in self._settable():
                self._unknown(k)
        old = {k: d[k] for k in list(kwargs) + ["labels", "grid", "_system"] + list(RANGE_NAMES)}
        d.update(kwargs)
        try:
            self._check()
        except Exception:
            d.update(old)
            raise
        d["_version"] += 1
        d["_built"] = d["_labels_cache"] = None
        self._scene._axes_changed()
        return self

    def remove(self):
        self._scene._axes.remove(self)
        self._scene._axes_changed()

    # ---- the coordinate system ---------------------------------------------------------------------------------------------
    def box(self):
        """(lo, hi): the corners of the box around the ranges in world coordinates, as numpy arrays."""
        if self._system is not None:
            return self._system.box()
        r = (self.x_range, self.y_range, self.z_range)
        return np.array([x[0] for x in r]), np.array([x[1] for x in r])

    def origin(self):
        """Where the axes meet, in world coordinates: the origin when it lies in the ranges, else the nearest point of them."""
        if self._system is not None:
            return self._system.origin()
        lo, hi = self.box()
        return np.clip(np.zeros(3), lo, hi)

    def to_world(self, points):
        """The numbers of points in this coordinate system -> world coordinates (x, y, z). Cartesian: the identity."""
        p = np.asarray(points, dtype=np.float64)
        if p.shape[-1:] != (3,):
            fail("Axes3D.to_world", f"points must have three coordinates in the last dimension (got shape {p.shape})", "pass (x, y, z) or an (N, 3) array")
        return p if self._system is None else self._system.to_world(p)

    def to_data(self, world):
        """World coordinates -> the numbers of this coordinate system (angles are brought into the turn that starts at the range)."""
        w = np.asarray(world, dtype=np.float64)
        if w.shape[-1:] != (3,):
            fail("Axes3D.to_data", f"points must have three coordinates in the last dimension (got shape {w.shape})", "pass (x, y, z) or an (N, 3) array")
        return w if self._system is None else self._system.to_data(w)

    def _ticks(self):
        return [tick_values(*r) for r in (self.x_range, self.y_range, self.z_range)]

    def _sizes(self):
        lo, hi = self.box()
        unit = float((hi - lo).max())
        return unit, TIP_LENGTH * unit, TIP_RADIUS * unit                              # unit, cone length, cone radius

    # ---- geometry ----------------------------------------------------------------------------------------------------------
    def build(self, background, foreground):
        """The lines and meshes of these axes for this background: {"lines": [(a, b, colour, width, opacity)],
        "meshes": [(vertices, faces, colour, ambient)]}. Cached until the axes or the colours change."""
        key = (self._version, tuple(background), tuple(foreground))
        if self._built is not None and self._built[0] == key:
            return self._built[1]
        if self._system is not None:
            result = self._system.build(self, background, foreground)
        else:
            result = self._build_cartesian(background, foreground)
        self.__dict__["_built"] = (key, result)
        return result

    def _build_cartesian(self, background, foreground):
        lo, hi = self.box()
        o = self.origin()
        unit, tip, cone_r = self._sizes()
        ticks = self._ticks()
        axis_rgb = [self.color or tuple(foreground)] * 3
        lines, meshes = [], []
        for plane in self.grid:                                             # grid planes, under everything else
            i, j = PLANES[plane]
            ti = np.unique(np.round(np.concatenate([ticks[i], [lo[i], hi[i]]]), 9))
            tj = np.unique(np.round(np.concatenate([ticks[j], [lo[j], hi[j]]]), 9))
            a = np.tile(o, (len(ti) + len(tj), 1))
            b = a.copy()
            a[:len(ti), i] = b[:len(ti), i] = ti                            # lines of constant i, running along j
            a[:len(ti), j], b[:len(ti), j] = lo[j], hi[j]
            a[len(ti):, j] = b[len(ti):, j] = tj                            # lines of constant j, running along i
            a[len(ti):, i], b[len(ti):, i] = lo[i], hi[i]
            lines.append((a, b, _mix(background, foreground, 0.2), 1.0, 1.0))
        if self.show_ticks:
            half = 0.014 * unit
            for k in range(3):
                values = [t for t in ticks[k] if abs(t - o[k]) > 1e-9]
                if not values:
                    continue
                across = 1 if k == 0 else 0                                 # the tick mark crosses the axis along y (x axis) or x (y and z axes)
                a = np.tile(o, (len(values), 1))
                a[:, k] = values
                b = a.copy()
                a[:, across] -= half
                b[:, across] += half
                lines.append((a, b, _mix(background, foreground, 0.8), 1.5, 1.0))
        if self.axis:
            for k in range(3):
                start, end = o.copy(), o.copy()
                start[k], end[k] = lo[k], hi[k] + (tip * 0.9 if self.arrow_tips else 0.0)
                lines.append((start[None, :], end[None, :], axis_rgb[k], float(self.thickness), 1.0))
                if self.arrow_tips:
                    meshes.append(self._cone(o, k, hi[k], tip, cone_r, axis_rgb[k]))
        return {"lines": lines, "meshes": meshes}

    @staticmethod
    def _cone(o, k, base_at, length, radius, rgb):
        """A closed cone whose base circle is centred on axis k at `base_at` and whose apex points along +k."""
        u, v = [i for i in range(3) if i != k]
        theta = np.linspace(0, 2 * math.pi, SEGMENTS, endpoint=False)
        centre = o.copy()
        centre[k] = base_at
        ring = np.tile(centre, (SEGMENTS, 1))
        ring[:, u] += radius * np.cos(theta)
        ring[:, v] += radius * np.sin(theta)
        apex = centre.copy()
        apex[k] += length
        verts = np.vstack([ring, apex, centre])                              # ring 0..S-1, apex S, base centre S+1
        nxt = (np.arange(SEGMENTS) + 1) % SEGMENTS
        side = np.column_stack([np.arange(SEGMENTS), nxt, np.full(SEGMENTS, SEGMENTS)])
        base = np.column_stack([nxt, np.arange(SEGMENTS), np.full(SEGMENTS, SEGMENTS + 1)])
        return verts, np.vstack([side, base]).astype(np.int64), tuple(float(c) for c in rgb), 0.45

    def label_specs(self):
        """[(text, world point, "tick" | "axis", colour or None)]: the numbers at the ticks and the letters at the arrow ends."""
        if self._labels_cache is not None:
            return self._labels_cache
        if self._system is not None:
            specs = self._system.label_specs(self)
            self.__dict__["_labels_cache"] = specs
            return specs
        lo, hi = self.box()
        o = self.origin()
        unit, tip, _r = self._sizes()
        specs = []
        if self.show_ticks and self.tick_labels:
            for k, values in enumerate(self._ticks()):
                shift = 1 if k == 0 else 0                                  # numbers sit beside the axis, away from the box
                for t in values:
                    if abs(t - o[k]) < 1e-9:
                        continue
                    p = o.copy()
                    p[k] = t
                    p[shift] -= 0.05 * unit
                    specs.append((fmt(t), p, "tick", None))
        if self.axis:
            for k in range(3):
                if self.labels[k] is None:
                    continue
                p = o.copy()
                p[k] = hi[k] + LABEL_GAP * unit
                rgb = self.color
                specs.append((self.labels[k], p, "axis", tuple(int(round(c)) for c in rgb) if rgb else None))
        self.__dict__["_labels_cache"] = specs
        return specs
