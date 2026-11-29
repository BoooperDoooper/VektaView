"""Vector and Bezier in 3D: vv.Vector and vv.Bezier take (x, y, z) points as well as (x, y) ones.

    scene = vv.Scene3D()
    axes = vv.Axes3D(x_range=(-5, 5, 1), y_range=(-5, 5, 1), z_range=(0, 6, 1))

    v = vv.Vector((0, 0, 0), 3, (1, 1, 2), color="orange").to_axes(axes)             # 3D: a direction vector (any length)
    w = vv.Vector((0, 0, 0), 3, theta=60, phi=45, degrees=True)                       # or the two angles of its direction
    u = vv.Vector((0, 0), 3, 0.5)                                                     # 2D: magnitude and angle, as always
    curve = vv.Bezier([(0, 0, 0), (2, 0, 4), (4, 4, 4), (6, 4, 0)], color="cyan")     # 4 control points: cubic; 3: quadratic

vv.Vector(start, magnitude, direction=None, theta=None, phi=None, degrees=False, color=None, thickness=1.5, head_length=None, head_radius=None)
    An arrow of length `magnitude` (>= 0) from `start` along a direction, given either as
      direction=(dx, dy, dz)   any vector but zero: only its direction counts, the length comes from `magnitude`, or
      theta=, phi=             the polar angle from +z and the azimuth from +x towards +y, in radians or with degrees=True:
                               the same angles as spherical axes: (theta, phi) = (90, 0) is +x, (90, 90) is +y, (0, anything) is +z.
    Options after `direction` are written by name. `start` is a tuple or another 3D object (followed live). Directions and magnitudes
    are in WORLD units even when the vector is placed in cylindrical or spherical axes, because a direction has no meaning in the
    numbers of curved coordinates; the start point is read in the axes' numbers as always. Like an Arrow it has a cone head.
    It can be moved (.position, .move_to) and traced: vv.Trace(v, point="tip") or "origin" (default: the tip).

vv.Bezier(points, color=None, thickness=1.5, samples=96)
    A quadratic (3 control points) or cubic (4) Bezier curve: it starts at the first control point, ends at the last, and the inner
    ones pull it towards them. Each control point is an (x, y, z) tuple or another 3D object (followed live: the curve follows a
    moving Sphere3D). As in 2D the curve is computed in the numbers of its axes and then mapped, so in cylindrical or spherical axes it
    bends with the coordinates; in cartesian axes it is the ordinary curve. `samples` is the number of straight pieces it is drawn with.
    vv.Trace(curve, point=...) follows "start", "end", "middle" (the curve at t = 1/2) or a control point 0, 1, 2, (3).
"""
import math

import numpy as np

from ..core.errors import fail
from ..d2.objects import Bezier as _Bezier2D
from ..d2.objects import Vector as _Vector2D
from ..d2.objects import _num
from .objects3d import Object3D, _dim, _Dimensional, _is_point3, _rgb, cone_mesh
from .surfaces3d import _PointListDimensional


# ================================================================================================ Vector3D
class Vector3D(Object3D):
    """Vector(start, magnitude, direction=None, theta=None, phi=None, degrees=False, color=None, thickness=1.5, ...) with a 3D start."""
    _SOLID = True                                                    # the head is a solid: opaque
    _PARAMS = Object3D._PARAMS + ("start", "magnitude", "direction", "theta", "phi", "degrees", "color", "thickness", "head_length", "head_radius")
    _ANCHOR = "start"
    _POINTS = ("start",)

    def __init__(self, start, magnitude, direction=None, *extra, theta=None, phi=None, degrees=False, color=None, thickness=1.5,
                 head_length=None, head_radius=None, **common):
        if extra:
            fail("Vector", "the options after the direction must be given by name", "write e.g. vv.Vector((0, 0, 0), 3, (1, 0, 0), color='orange', thickness=2)")
        self.start, self.magnitude, self.direction, self.theta, self.phi = start, magnitude, direction, theta, phi
        self.degrees, self.color, self.thickness, self.head_length, self.head_radius = degrees, color, thickness, head_length, head_radius
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.magnitude) and self.magnitude >= 0, f"magnitude must be a number >= 0 (got {self.magnitude!r})",
                  "pass a value >= 0 and let the direction point the other way")
        angles = self.theta is not None or self.phi is not None
        self._req((self.direction is not None) != angles,
                  "give the direction as direction=(dx, dy, dz) or as theta= and phi=, not both and not neither",
                  "e.g. vv.Vector(start, 3, (1, 0, 0)) or vv.Vector(start, 3, theta=90, phi=0, degrees=True); to switch form: set(direction=None, theta=..., phi=...)")
        if self.direction is not None:
            self._req(_is_point3(self.direction) and any(v != 0 for v in self.direction),
                      f"direction must be three numbers (dx, dy, dz), not all zero (got {self.direction!r})",
                      "a 3D vector's direction is a 3-vector, e.g. (1, 0, 0); for angles use theta= and phi=")
        else:
            self._req(_num(self.theta) and _num(self.phi), "theta and phi must both be numbers", "pass e.g. theta=90, phi=45, degrees=True")
        self._req(isinstance(self.degrees, bool), "degrees must be True or False", "pass degrees=True for angles in degrees")
        self._req(_num(self.thickness) and self.thickness >= 0, f"thickness must be >= 0 (got {self.thickness!r})", "pass e.g. thickness=1.5 (pixels)")
        for name in ("head_length", "head_radius"):
            v = getattr(self, name)
            self._req(v is None or (_num(v) and v > 0), f"{name} must be None or > 0 (got {v!r})", f"pass e.g. {name}=0.3 (world units)")
        _rgb(self.color, self._name())

    # ---- geometry ----------------------------------------------------------------------------------------------------------------
    def unit_direction(self):
        """The unit vector the vector points along, in world coordinates."""
        if self.direction is not None:
            d = np.asarray(self.direction, dtype=np.float64)
            return d / np.linalg.norm(d)
        k = math.pi / 180 if self.degrees else 1.0
        th, ph = self.theta * k, self.phi * k
        return np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])

    def world_tip(self):
        """The point the arrow head touches, in world coordinates."""
        return self._world(self.start) + float(self.magnitude) * self.unit_direction()

    def trace_names(self):
        return ("end", "start", "middle")

    def trace_world(self, name):
        a, b = self._world(self.start), self.world_tip()
        return {"start": a, "end": b, "middle": (a + b) / 2}[name]

    def _build(self, background, foreground):
        a, length = self._world(self.start), float(self.magnitude)
        if length < 1e-12:
            return []
        u = self.unit_direction()
        colour = _rgb(self.color, self._name()) or tuple(float(v) for v in foreground)
        head = min(float(self.head_length) if self.head_length else 0.16 * length, length)
        radius = float(self.head_radius) if self.head_radius else 0.4 * head
        base = a + u * (length - head)
        verts, faces = cone_mesh(base, radius, head, u, 16)
        out = [("mesh", verts, faces, colour, 0.45)]
        if head < length:
            out.append(("lines", a[None, :], base[None, :], colour, float(self.thickness), 1.0))
        return out


# ================================================================================================ Bezier3D
class Bezier3D(Object3D):
    """Bezier(points, color=None, thickness=1.5, samples=96) with 3 or 4 control points given as (x, y, z) or 3D objects."""
    _PARAMS = Object3D._PARAMS + ("points", "color", "thickness", "samples")

    def __init__(self, points, color=None, thickness=1.5, samples=96, **common):
        if isinstance(points, np.ndarray) and points.ndim == 2:
            points = [tuple(float(v) for v in row) for row in points]
        self.points, self.color, self.thickness, self.samples = list(points) if isinstance(points, (list, tuple)) else points, color, thickness, samples
        super().__init__(**common)

    def _refs(self):
        return [p for p in self.points if isinstance(p, Object3D)] if isinstance(self.points, (list, tuple)) else []

    def _validate_extra(self):
        pts = self.points
        self._req(isinstance(pts, (list, tuple)) and len(pts) in (3, 4),
                  f"a Bezier needs 3 control points (quadratic) or 4 (cubic), got {len(pts) if isinstance(pts, (list, tuple)) else pts!r}",
                  "pass e.g. [(0, 0, 0), (2, 0, 4), (4, 4, 4), (6, 4, 0)]")
        for p in pts:
            self._check_point(p, "points")
        self._req(_num(self.thickness) and self.thickness >= 0, f"thickness must be >= 0 (got {self.thickness!r})", "pass e.g. thickness=1.5 (pixels)")
        self._req(isinstance(self.samples, int) and not isinstance(self.samples, bool) and 8 <= self.samples <= 5000,
                  f"samples must be an integer from 8 to 5000 (got {self.samples!r})", "pass e.g. samples=96")
        _rgb(self.color, self._name())

    # ---- the curve ---------------------------------------------------------------------------------------------------------------
    def _own(self, p):
        """A control point in the numbers of this curve's axes (an object is converted from where it is in the world)."""
        if isinstance(p, Object3D):
            w = p.world_position()
            return self._axes.to_data(w) if self._axes is not None else np.asarray(w, dtype=np.float64)
        return np.asarray(p, dtype=np.float64)

    def control_points(self):
        """The control points in the numbers of the axes, as a (k, 3) array."""
        return np.array([self._own(p) for p in self.points])

    def curve(self, n=None):
        """n points of the curve, (n, 3), in the numbers of the axes: the Bernstein form, t from 0 to 1."""
        c = self.control_points()
        t = np.linspace(0.0, 1.0, self.samples if n is None else n)[:, None]
        if len(c) == 3:
            return (1 - t) ** 2 * c[0] + 2 * (1 - t) * t * c[1] + t ** 2 * c[2]
        return (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t ** 2 * c[2] + t ** 3 * c[3]

    def _to_world(self, data):
        return self._axes.to_world(data) if self._axes is not None else np.asarray(data, dtype=np.float64)

    def world_position(self):
        """The middle of the curve (t = 1/2), in world coordinates."""
        return self._to_world(self.curve(3)[1])

    def trace_names(self):
        return ("end", "start", "middle") + tuple(range(len(self.points)))

    def trace_world(self, name):
        if name == "middle":
            return self.world_position()
        index = {"start": 0, "end": len(self.points) - 1}.get(name, name)
        return self._to_world(self._own(self.points[index]))

    def _build(self, background, foreground):
        if self.thickness <= 0:
            return []
        P = self._to_world(self.curve())
        colour = _rgb(self.color, self._name()) or tuple(float(v) for v in foreground)
        return [("lines", P[:-1], P[1:], colour, float(self.thickness), float(self.opacity))]


# ================================================================================================ one name, two dimensions
class Vector(metaclass=_Dimensional):
    """Vector(start, ...): a 2D start makes the 2D vector (magnitude, angle), a 3D start the 3D one (magnitude, direction)."""
    _d2, _d3, _points = _Vector2D, Vector3D, ("start",)


class Bezier(metaclass=_PointListDimensional):
    """Bezier(points, ...): (x, y) control points make the 2D curve, (x, y, z) ones the 3D curve."""
    _d2, _d3, _points = _Bezier2D, Bezier3D, ("points",)
