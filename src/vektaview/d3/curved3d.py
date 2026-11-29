"""The cylindrical and spherical coordinate systems of Axes3D, and the helpers every Axes3D system shares.

    vv.Axes3D(coordinates="cylindrical", r_range=(0, 4, 1), theta_range=(0, 360, 45), z_range=(0, 5, 1), angle_unit="degrees")
    vv.Axes3D(coordinates="spherical",   r_range=(0, 4, 1), theta_range=(0, 180, 45), phi_range=(0, 360, 45), angle_unit="degrees")

A system is a small object with one job: say how the numbers of a point are turned into world coordinates (x, y, z), and
draw the reference geometry of its axes. Axes3D owns the style (colours, ticks, visibility) and hands it to the system, so a
new system never needs to know about the scene or the painter.

Conventions (the usual ones of physics and ISO 80000-2; the world is right-handed, z up)
  cylindrical (r, theta, z)    r >= 0 the distance from the z axis, theta the azimuth: the angle from +x towards +y,
                               z the height.                x = r cos(theta)    y = r sin(theta)    z = z
  spherical   (r, theta, phi)  r >= 0 the distance from the origin, theta the POLAR angle: from +z down to the point
                               (0 at the north pole, 90 deg on the equator, 180 deg at the south pole), phi the azimuth
                               from +x towards +y.     x = r sin(theta) cos(phi)   y = r sin(theta) sin(phi)   z = r cos(theta)
Be careful: in the cylindrical system theta is the azimuth, in the spherical one it is the polar angle (the azimuth is phi).
Angles are in radians unless angle_unit="degrees"; lengths (radius of a sphere, size of a box, ...) are always world units.
"""
import math

import numpy as np

from ..core.errors import fail
from ..d2.objects import _num

AXIS_COLORS = ((255, 105, 105), (105, 225, 125), (120, 170, 255))          # first, second, third coordinate
TIP_LENGTH, TIP_RADIUS, LABEL_GAP = 0.03, 0.0135, 0.16       # arrow tips and the gap to the letters, as fractions of the size of the box
MAX_TICKS = 200
SEGMENTS = 16                                                               # sides of an arrow cone
TWO_PI = 2 * math.pi


# ================================================================================================ helpers
def nice_step(span, intervals=6):
    """A step of 1, 2 or 5 times a power of ten that cuts `span` into about `intervals` intervals."""
    raw = span / intervals
    power = 10.0 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 5.0, 10.0):
        if raw <= m * power * 1.0001:
            return m * power
    return 10.0 * power


def tick_values(lo, hi, step):
    first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
    return np.round(np.arange(first, last + 1) * step, 12)


def fmt(v):
    v = round(float(v), 10)
    return "0" if v == 0 else f"{v:g}"


def fmt_angle(v, unit):
    """An angle for a tick label: 45° in degrees; in radians a fraction of pi when it is one (π/4, 3π/2, 2π), else a number."""
    if unit == "degrees":
        return fmt(v) + "°"
    k = v / math.pi
    for den in (1, 2, 3, 4, 6, 8, 12):
        num = round(k * den)
        if abs(k * den - num) < 1e-9:
            if num == 0:
                return "0"
            sign, num = ("-" if num < 0 else ""), abs(num)
            top = "π" if num == 1 else f"{num}π"
            return f"{sign}{top}" if den == 1 else f"{sign}{top}/{den}"
    return fmt(v)


def mix(a, b, t):
    return tuple(a[i] * (1 - t) + b[i] * t for i in range(3))


def parse_range(value, name, who="Axes3D", step_default=None):
    """(min, max) or (min, max, step) -> floats (min, max, step); the step is chosen when left out."""
    ok = isinstance(value, (tuple, list)) and len(value) in (2, 3) and all(_num(v) for v in value)
    if ok:
        lo, hi = float(value[0]), float(value[1])
        ok = math.isfinite(lo) and math.isfinite(hi) and lo < hi
    if not ok:
        fail(who, f"{name} must be (min, max) or (min, max, step) with min < max (got {value!r})", f"pass e.g. {name}=(-5, 5, 1)")
    step = float(value[2]) if len(value) == 3 else (step_default(lo, hi) if step_default else nice_step(hi - lo))
    if not (math.isfinite(step) and step > 0):
        fail(who, f"the step of {name} must be > 0 (got {value[2]!r})", f"pass e.g. {name}=(-5, 5, 1)")
    if (hi - lo) / step > MAX_TICKS:
        fail(who, f"{name} would have more than {MAX_TICKS} ticks", "use a larger step")
    return lo, hi, step


def _angle_step(unit):
    """A default step that gives about eight divisions of a whole turn (so four of a half turn), at least three."""
    candidates = (5, 10, 15, 22.5, 30, 45, 60, 90, 180) if unit == "degrees" else tuple(math.pi / d for d in (36, 18, 12, 8, 6, 4, 3, 2, 1))
    turn = 360.0 if unit == "degrees" else TWO_PI

    def choose(lo, hi):
        target = max(3.0, 8 * (hi - lo) / turn)
        return min(candidates, key=lambda s: abs((hi - lo) / s - target))
    return choose


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _perpendicular(d):
    """Two unit vectors perpendicular to the unit vector d and to each other."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _unit(np.cross(d, helper))
    return u, np.cross(d, u)


def cone(base, direction, length, radius, rgb):
    """(vertices, faces, colour, ambient) of a closed cone: base circle centred at `base`, apex `length` away along `direction`."""
    d = _unit(direction)
    u, v = _perpendicular(d)
    theta = np.linspace(0, TWO_PI, SEGMENTS, endpoint=False)
    ring = np.asarray(base, float) + radius * (np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * v)
    verts = np.vstack([ring, np.asarray(base, float) + length * d, np.asarray(base, float)])      # ring, apex S, base centre S+1
    nxt = (np.arange(SEGMENTS) + 1) % SEGMENTS
    side = np.column_stack([np.arange(SEGMENTS), nxt, np.full(SEGMENTS, SEGMENTS)])
    bottom = np.column_stack([nxt, np.arange(SEGMENTS), np.full(SEGMENTS, SEGMENTS + 1)])
    return verts, np.vstack([side, bottom]).astype(np.int64), tuple(float(c) for c in rgb), 0.45


def _turn(angle):
    """An angle brought into [0, 2 pi). A value a hair below 2 pi (the rounding error of 'zero') counts as 0."""
    a = np.asarray(angle, dtype=np.float64) % TWO_PI
    return np.where(a > TWO_PI - 1e-12, 0.0, a)


def _samples(lo, hi):
    """Angles (radians) from lo to hi that include both ends and every multiple of pi/2 between them: exact extremes for boxes."""
    cardinal = [k * math.pi / 2 for k in range(math.ceil(lo / (math.pi / 2)), math.floor(hi / (math.pi / 2)) + 1)]
    return np.unique(np.round(np.concatenate([np.linspace(lo, hi, 49), cardinal, [lo, hi]]), 12))


def _arc_count(lo, hi):
    return max(8, int(96 * abs(hi - lo) / TWO_PI) + 1)


def _polyline_segments(P):
    return P[:-1], P[1:]


# ================================================================================================ a curved system
class CurvedSystem:
    """What the cylindrical and the spherical system have in common: validated ranges, the angle unit, and drawing from a
    description of the three axes (see the subclasses' _axes) plus the grid lines."""

    coordinates = ""
    names = ()                                     # the three range names, in the order of the coordinates
    default_labels = ()
    grids = ()                                     # grid names this system understands besides 'xy', 'xz', 'yz'

    def __init__(self, ranges, unit):
        self.ranges, self.unit = ranges, unit
        self.k = math.pi / 180 if unit == "degrees" else 1.0          # angle unit -> radians
        self.full = 360.0 if unit == "degrees" else TWO_PI

    # ---- building and checking ranges --------------------------------------------------------------------------------------------
    @classmethod
    def make(cls, given, unit):
        """The system for the ranges `given` (a dict name -> value or None); missing ones get defaults. Returns (system, ranges)."""
        extra = [n for n, v in given.items() if v is not None and n not in cls.names]
        if extra:
            fail("Axes3D", f"{cls.coordinates} axes use {', '.join(cls.names)} (got {', '.join(extra)})",
                 f"pass {', '.join(cls.names)}, or coordinates='cartesian' for x_range, y_range, z_range")
        ranges = {n: cls._parse(n, given.get(n), unit) for n in cls.names}
        return cls(ranges, unit), ranges

    @classmethod
    def _parse(cls, name, value, unit):
        raise NotImplementedError

    @staticmethod
    def _angle_range(value, name, unit, default, lo_limit, hi_limit, max_span):
        v = parse_range(default if value is None else value, name, step_default=_angle_step(unit))
        if v[0] < lo_limit - 1e-12 or v[1] > hi_limit + 1e-12:
            fail("Axes3D", f"{name} must lie between {fmt(lo_limit)} and {fmt(hi_limit)} {unit} (got {value!r})", f"pass e.g. {name}=({fmt(lo_limit)}, {fmt(hi_limit)})")
        if v[1] - v[0] > max_span + 1e-12:
            fail("Axes3D", f"{name} covers more than one turn ({fmt(max_span)} {unit}) (got {value!r})", f"pass e.g. {name}=(0, {fmt(max_span)})")
        return v

    # ---- shortcuts ---------------------------------------------------------------------------------------------------------------------------
    def _a(self, name):
        lo, hi, step = self.ranges[name]
        return lo * self.k, hi * self.k

    def _is_full_turn(self, name):
        lo, hi, _ = self.ranges[name]
        return abs((hi - lo) - self.full) < 1e-9 * self.full

    def _angle_ticks(self, name):
        """Tick values (in the angle unit) of an angle range; a full turn does not repeat its first tick at the end."""
        lo, hi, step = self.ranges[name]
        values = tick_values(lo, hi, step)
        if self._is_full_turn(name) and len(values) and abs(values[-1] - (lo + self.full)) < 1e-9 * self.full:
            values = values[:-1]
        return values

    def sizes(self):
        lo, hi = self.box()
        unit = float((hi - lo).max())
        return unit, TIP_LENGTH * unit, TIP_RADIUS * unit                                   # unit, cone length, cone radius

    # ---- drawing -----------------------------------------------------------------------------------------------------------------------------
    def build(self, axes, background, foreground):
        """What is drawn is exactly three things, each with its own switch: the grid (axes.grid), the tick marks
        (axes.show_ticks) and the axes (axes.axis: the lines and their arrow tips)."""
        unit, tip, cone_r = self.sizes()
        lines, meshes = [], []
        grid_color = mix(background, foreground, 0.2)
        for name in axes.grid:
            for a, b in self._grid(name):
                lines.append((a, b, grid_color, 1.0, 1.0))
        specs = self._axes(unit)
        rgb = [axes.color or tuple(foreground)] * 3
        if axes.show_ticks:
            half = 0.014 * unit
            tick_color = mix(background, foreground, 0.8)
            for spec in specs:
                if spec["ticks"]:
                    pts = np.array([t[0] for t in spec["ticks"]])
                    dirs = np.array([t[1] for t in spec["ticks"]])
                    lines.append((pts - dirs * half, pts + dirs * half, tick_color, 1.5, 1.0))
        if axes.axis:
            for i, spec in enumerate(specs):
                path, tip_dir = spec["path"], spec["tip_dir"]
                end = path[-1] + (tip_dir * tip * 0.9 if (axes.arrow_tips and spec["tip"]) else 0.0)
                a, b = _polyline_segments(np.vstack([path[:-1], end]) if len(path) > 1 else path)
                lines.append((a, b, rgb[i], float(axes.thickness), 1.0))
                if axes.arrow_tips and spec["tip"]:
                    meshes.append(cone(path[-1], tip_dir, tip, cone_r, rgb[i]))
        return {"lines": lines, "meshes": meshes}

    def label_specs(self, axes):
        """The numbers belong to the ticks (show_ticks, tick_labels), the letters to the axes (axis)."""
        unit, tip, _r = self.sizes()
        specs, out = self._axes(unit), []
        if axes.show_ticks and axes.tick_labels:
            for spec in specs:
                for point, _dir, text, shift in spec["ticks"]:
                    out.append((text, point + shift, "tick", None))
        if axes.axis:
            for i, spec in enumerate(specs):
                if axes.labels[i] is None:
                    continue
                rgb = axes.color
                out.append((axes.labels[i], spec["label_at"] + spec["label_dir"] * LABEL_GAP * unit, "axis", tuple(int(round(c)) for c in rgb) if rgb else None))
        return out

    def _grid(self, name):
        """[(a, b)] arrays of segment end points for the grid called `name`."""
        if name in ("xz", "yz"):
            return self._cartesian_plane(name)
        return self._curved_grid(name)

    def _cartesian_plane(self, name):
        lo, hi = self.box()
        i, j = (0, 2) if name == "xz" else (1, 2)
        step_i, step_j = self._plane_steps(i, j)
        o = self.origin()
        ti = np.unique(np.round(np.concatenate([tick_values(lo[i], hi[i], step_i), [lo[i], hi[i]]]), 9))
        tj = np.unique(np.round(np.concatenate([tick_values(lo[j], hi[j], step_j), [lo[j], hi[j]]]), 9))
        a = np.tile(o, (len(ti) + len(tj), 1))
        b = a.copy()
        a[:len(ti), i] = b[:len(ti), i] = ti
        a[:len(ti), j], b[:len(ti), j] = lo[j], hi[j]
        a[len(ti):, j] = b[len(ti):, j] = tj
        a[len(ti):, i], b[len(ti):, i] = lo[i], hi[i]
        return [(a, b)]

    # ---- helpers for the grids -----------------------------------------------------------------------------------------------------
    def _circle(self, radius, z, t0, t1):
        t = np.linspace(t0, t1, _arc_count(t0, t1))
        return np.column_stack([radius * np.cos(t), radius * np.sin(t), np.full(len(t), z)])

    def _polar_floor(self, z, r_lo, r_hi, r_step, name_phi):
        """Concentric circles at the r ticks and spokes at the azimuth ticks, on the horizontal plane at height z."""
        t0, t1 = self._a(name_phi)
        out = []
        radii = [r for r in tick_values(r_lo, r_hi, r_step) if r > 1e-12]
        if not radii or abs(radii[-1] - r_hi) > 1e-9:
            radii.append(r_hi)
        for r in radii:
            out.append(_polyline_segments(self._circle(r, z, t0, t1)))
        for a in self._angle_ticks(name_phi):
            t = a * self.k
            d = np.array([math.cos(t), math.sin(t), 0.0])
            out.append((np.array([r_lo * d + [0, 0, z]]), np.array([r_hi * d + [0, 0, z]])))
        return out


# ================================================================================================ cylindrical
class Cylindrical(CurvedSystem):
    coordinates = "cylindrical"
    names = ("r_range", "theta_range", "z_range")
    default_labels = ("r", "θ", "z")
    grids = ("polar",)

    @classmethod
    def _parse(cls, name, value, unit):
        if name == "r_range":
            v = parse_range((0, 5, 1) if value is None else value, name)
            if v[0] < 0:
                fail("Axes3D", f"r_range cannot start below 0: a distance from the axis is not negative (got {value!r})", "pass e.g. r_range=(0, 5, 1)")
            return v
        if name == "theta_range":
            full = 360.0 if unit == "degrees" else TWO_PI
            return cls._angle_range(value, name, unit, (0, full), -1e9, 1e9, full)
        return parse_range((-5, 5, 1) if value is None else value, name)

    def to_world(self, points):
        p = np.asarray(points, dtype=np.float64)
        t = p[..., 1] * self.k
        return np.stack([p[..., 0] * np.cos(t), p[..., 0] * np.sin(t), p[..., 2]], axis=-1)

    def to_data(self, world):
        w = np.asarray(world, dtype=np.float64)
        t0 = self.ranges["theta_range"][0] * self.k
        t = t0 + _turn(np.arctan2(w[..., 1], w[..., 0]) - t0)                  # the angle that lies in [theta_min, theta_min + one turn)
        return np.stack([np.hypot(w[..., 0], w[..., 1]), t / self.k, w[..., 2]], axis=-1)

    def origin(self):
        z0, z1, _ = self.ranges["z_range"]
        return np.array([0.0, 0.0, min(max(0.0, z0), z1)])

    def box(self):
        r0, r1, _ = self.ranges["r_range"]
        t0, t1 = self._a("theta_range")
        t = _samples(t0, t1)
        xs = np.concatenate([r * np.cos(t) for r in (r0, r1)] + ([[0.0]] if r0 == 0 else []))
        ys = np.concatenate([r * np.sin(t) for r in (r0, r1)] + ([[0.0]] if r0 == 0 else []))
        z0, z1, _ = self.ranges["z_range"]
        return np.array([xs.min(), ys.min(), z0]), np.array([xs.max(), ys.max(), z1])

    def _plane_steps(self, i, j):
        return self.ranges["r_range"][2], (self.ranges["r_range"][2] if j != 2 else self.ranges["z_range"][2])

    def _curved_grid(self, name):
        if name in ("xy", "polar"):
            r0, r1, rs = self.ranges["r_range"]
            return self._polar_floor(self.origin()[2], r0, r1, rs, "theta_range")
        fail("Axes3D", f"grid {name!r} does not exist for cylindrical axes", "use 'polar' (or 'xy'), 'xz', 'yz' or None")

    def _axes(self, unit):
        r0, r1, rs = self.ranges["r_range"]
        z0, z1, zs = self.ranges["z_range"]
        a0, a1 = self._a("theta_range")
        o = self.origin()
        zo = o[2]
        ur = np.array([math.cos(a0), math.sin(a0), 0.0])
        ut = np.array([-math.sin(a0), math.cos(a0), 0.0])
        # r: the ray at the first azimuth, on the horizontal plane through the origin
        r_axis = {"path": np.array([r0 * ur + [0, 0, zo], r1 * ur + [0, 0, zo]]), "tip_dir": ur, "tip": True, "label_at": r1 * ur + [0, 0, zo], "label_dir": ur,
                  "ticks": [(r * ur + [0, 0, zo], ut, fmt(r), -ut * 0.05 * unit) for r in tick_values(r0, r1, rs) if abs(r) > 1e-9]}
        # theta: the circle of radius r1 (an arc when the range is not a whole turn)
        arc = self._circle(r1, zo, a0, a1)
        full = self._is_full_turn("theta_range")
        mid = (a0 + a1) / 2
        um = np.array([math.cos(mid), math.sin(mid), 0.0])
        tangent_end = np.array([-math.sin(a1), math.cos(a1), 0.0])
        t_axis = {"path": arc, "tip_dir": tangent_end, "tip": not full, "label_at": (r1 * um + [0, 0, zo]) if full else arc[-1],
                  "label_dir": um if full else tangent_end,
                  "ticks": [(self._circle(r1, zo, a * self.k, a * self.k)[0], np.array([math.cos(a * self.k), math.sin(a * self.k), 0.0]),
                             fmt_angle(a, self.unit), np.array([math.cos(a * self.k), math.sin(a * self.k), 0.0]) * 0.07 * unit)
                            for a in self._angle_ticks("theta_range")]}
        # z: the axis itself
        z_axis = {"path": np.array([[0.0, 0.0, z0], [0.0, 0.0, z1]]), "tip_dir": np.array([0.0, 0.0, 1.0]), "tip": True, "label_at": np.array([0.0, 0.0, z1]),
                  "label_dir": np.array([0.0, 0.0, 1.0]),
                  "ticks": [(np.array([0.0, 0.0, z]), ur, fmt(z), -ur * 0.05 * unit) for z in tick_values(z0, z1, zs) if abs(z - zo) > 1e-9]}
        return [r_axis, t_axis, z_axis]


# ================================================================================================ spherical
class Spherical(CurvedSystem):
    coordinates = "spherical"
    names = ("r_range", "theta_range", "phi_range")
    default_labels = ("r", "θ", "φ")
    grids = ("polar", "sphere")

    @classmethod
    def _parse(cls, name, value, unit):
        if name == "r_range":
            v = parse_range((0, 5, 1) if value is None else value, name)
            if v[0] < 0:
                fail("Axes3D", f"r_range cannot start below 0: a distance from the origin is not negative (got {value!r})", "pass e.g. r_range=(0, 5, 1)")
            return v
        half, full = (180.0, 360.0) if unit == "degrees" else (math.pi, TWO_PI)
        if name == "theta_range":                                             # the polar angle, measured down from +z
            return cls._angle_range(value, name, unit, (0, half), 0.0, half, half)
        return cls._angle_range(value, name, unit, (0, full), -1e9, 1e9, full)

    def to_world(self, points):
        p = np.asarray(points, dtype=np.float64)
        s = np.sin(p[..., 1] * self.k)
        ph = p[..., 2] * self.k
        return np.stack([p[..., 0] * s * np.cos(ph), p[..., 0] * s * np.sin(ph), p[..., 0] * np.cos(p[..., 1] * self.k)], axis=-1)

    def to_data(self, world):
        w = np.asarray(world, dtype=np.float64)
        r = np.linalg.norm(w, axis=-1)
        safe = np.where(r > 0, r, 1.0)
        theta = np.where(r > 0, np.arccos(np.clip(w[..., 2] / safe, -1.0, 1.0)), 0.0)
        p0 = self.ranges["phi_range"][0] * self.k
        phi = np.where(r > 0, p0 + _turn(np.arctan2(w[..., 1], w[..., 0]) - p0), p0)
        return np.stack([r, theta / self.k, phi / self.k], axis=-1)

    def origin(self):
        return np.zeros(3)

    def box(self):
        r0, r1, _ = self.ranges["r_range"]
        th0, th1 = self._a("theta_range")
        ph0, ph1 = self._a("phi_range")
        th = np.unique(np.concatenate([_samples(th0, th1), [th0, th1]]))
        ph = _samples(ph0, ph1)
        T, F = np.meshgrid(th, ph, indexing="ij")
        pts = [self.to_world(np.stack([np.full(T.shape, r), T / self.k, F / self.k], axis=-1)).reshape(-1, 3) for r in (r0, r1)]
        if r0 == 0:
            pts.append(np.zeros((1, 3)))
        P = np.vstack(pts)
        return P.min(axis=0), P.max(axis=0)

    def _plane_steps(self, i, j):
        s = self.ranges["r_range"][2]
        return s, s

    def _reference_theta(self):
        """The polar angle (radians) of the horizontal reference circle: the equator when it is inside the range, else the nearest edge."""
        th0, th1 = self._a("theta_range")
        return min(max(math.pi / 2, th0), th1)

    def _curved_grid(self, name):
        r0, r1, rs = self.ranges["r_range"]
        if name in ("xy", "polar"):
            return self._polar_floor(0.0, r0, r1, rs, "phi_range")
        if name == "sphere":
            th0, th1 = self._a("theta_range")
            ph0, ph1 = self._a("phi_range")
            out = []
            for a in self._angle_ticks("theta_range"):                         # parallels: constant polar angle
                th = a * self.k
                if math.sin(th) > 1e-9:
                    ph = np.linspace(ph0, ph1, _arc_count(ph0, ph1))
                    out.append(_polyline_segments(r1 * np.column_stack([math.sin(th) * np.cos(ph), math.sin(th) * np.sin(ph), np.full(len(ph), math.cos(th))])))
            for a in self._angle_ticks("phi_range"):                           # meridians: constant azimuth
                phi = a * self.k
                th = np.linspace(th0, th1, _arc_count(th0, th1))
                out.append(_polyline_segments(r1 * np.column_stack([np.sin(th) * math.cos(phi), np.sin(th) * math.sin(phi), np.cos(th)])))
            return out
        fail("Axes3D", f"grid {name!r} does not exist for spherical axes", "use 'polar' (or 'xy'), 'sphere', 'xz', 'yz' or None")

    def _axes(self, unit):
        r0, r1, rs = self.ranges["r_range"]
        th0, th1 = self._a("theta_range")
        ph0, ph1 = self._a("phi_range")
        tref = self._reference_theta()
        d0 = np.array([math.sin(tref) * math.cos(ph0), math.sin(tref) * math.sin(ph0), math.cos(tref)])        # the direction of the r axis
        e_phi = np.array([-math.sin(ph0), math.cos(ph0), 0.0])
        r_axis = {"path": np.array([r0 * d0, r1 * d0]), "tip_dir": d0, "tip": True, "label_at": r1 * d0, "label_dir": d0,
                  "ticks": [(r * d0, e_phi, fmt(r), -e_phi * 0.05 * unit) for r in tick_values(r0, r1, rs) if abs(r) > 1e-9]}

        def on_sphere(theta, phi):
            return r1 * np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])

        th = np.linspace(th0, th1, _arc_count(th0, th1))
        meridian = r1 * np.column_stack([np.sin(th) * math.cos(ph0), np.sin(th) * math.sin(ph0), np.cos(th)])
        tangent = np.array([math.cos(th1) * math.cos(ph0), math.cos(th1) * math.sin(ph0), -math.sin(th1)])
        t_axis = {"path": meridian, "tip_dir": tangent, "tip": True, "label_at": meridian[-1], "label_dir": tangent,
                  "ticks": [(on_sphere(a * self.k, ph0), _unit(on_sphere(a * self.k, ph0)), fmt_angle(a, self.unit), _unit(on_sphere(a * self.k, ph0)) * 0.07 * unit)
                            for a in self._angle_ticks("theta_range")]}
        full = self._is_full_turn("phi_range")
        ph = np.linspace(ph0, ph1, _arc_count(ph0, ph1))
        equator = r1 * np.column_stack([math.sin(tref) * np.cos(ph), math.sin(tref) * np.sin(ph), np.full(len(ph), math.cos(tref))])
        mid = (ph0 + ph1) / 2
        outward_mid = _unit(on_sphere(tref, mid))
        tangent_phi = np.array([-math.sin(ph1), math.cos(ph1), 0.0])
        p_axis = {"path": equator, "tip_dir": tangent_phi, "tip": not full, "label_at": (on_sphere(tref, mid) if full else equator[-1]),
                  "label_dir": outward_mid if full else tangent_phi,
                  "ticks": [(on_sphere(tref, a * self.k), _unit(on_sphere(tref, a * self.k)), fmt_angle(a, self.unit), _unit(on_sphere(tref, a * self.k)) * 0.07 * unit)
                            for a in self._angle_ticks("phi_range")]}
        return [r_axis, t_axis, p_axis]


SYSTEMS = {"cylindrical": Cylindrical, "spherical": Spherical}
