"""vv.Trace for 3D objects. One name, two dimensions: vv.Trace(target, ...) draws the 2D trace of a 2D object and the 3D
trace of a 3D object; Trace3D below is what the second case builds, you do not need to name it.

    ball = vv.Sphere3D(position=(2, 0, 0), radius=0.3).to_axes(axes)
    trail = vv.Trace(ball, color="cyan", thickness=2)                     # follows the centre of the sphere
    tip = vv.Trace(arrow, point="tip", color="orange")                    # a chosen point of the object: origin / tip / ...
    short = vv.Trace(ball, max_points=500)                                # only the last 500 points are kept
    dotted = vv.Trace(ball, delay=0.25, head=True)                        # one point every 0.25 s, plus a live segment to the target

It behaves like the 2D trace: it records the target after every animation update (or every `delay` seconds of animation
time), adds a point only when the target moved, starts again when the animation clock is restarted or when target / point /
delay change, and offers .points, .points_array(), .extend(...), len(trace) and .clear(). Points are stored in world
coordinates, which for Axes3D are the axes' own numbers.

Which point of a 3D object is traced (point=...; the first name is the default)
    Sphere3D, Box3D, Dot        position (also: center)
    Line, Arrow                 end (tip), start (origin), middle (center)
    Cylinder3D                  base, top (tip), center
    Cone3D                      base, tip
An object may define trace_names() and trace_world(name) to offer its own points.

The scene redraws all of its geometry when something changes, so a very long trace costs more every frame: max_points keeps
the cost bounded (the oldest points are dropped).
"""
import numpy as np

from ..core.errors import fail
from ..d2.objects import Object, _num
from .objects3d import Cone3D, Cylinder3D, Line3D, Object3D, _basis, _Dimensional, _rgb
from ..d2.trace import Trace as _Trace2D

_ALIASES = (("origin", "start"), ("tip", "end"), ("tip", "top"), ("center", "middle"), ("centre", "middle"),
            ("center", "position"), ("centre", "position"))


def trace_names(target):
    """The names of the points of `target` that a trace can follow; the first one is the default."""
    custom = getattr(target, "trace_names", None)
    if custom is not None:
        return tuple(custom())
    if isinstance(target, Line3D):
        return ("end", "start", "middle")
    if isinstance(target, Cylinder3D):
        return ("base", "top", "center")
    if isinstance(target, Cone3D):
        return ("base", "tip")
    return ("position",)


def resolve_point(target, point):
    """The real name for `point` (None = the default, aliases such as 'tip' or 'origin' accepted), or an error that lists the choices."""
    names = trace_names(target)
    if point is None:
        return names[0]
    if point in names:
        return point
    if isinstance(point, str):
        for alias, real in _ALIASES:
            if point == alias and real in names:
                return real
    fail("Trace", f"{type(target).__name__} has no trace point {point!r}",
         f"choose one of: {', '.join(str(n) for n in names)}  (origin, tip and center are accepted where they apply)")


def trace_world(target, name):
    """World position of the named point of a 3D object."""
    custom = getattr(target, "trace_world", None)
    if custom is not None:
        return np.asarray(custom(name), dtype=np.float64)
    if isinstance(target, Line3D):
        a, b = target._world(target.start), target._world(target.end)
        return {"start": a, "end": b, "middle": (a + b) / 2}[name]
    base = target.world_position()
    if isinstance(target, (Cylinder3D, Cone3D)):
        axis = _basis(target.axis)[2]
        height = float(target.height)
        return {"base": base, "top": base + height * axis, "tip": base + height * axis, "center": base + 0.5 * height * axis}[name]
    return base


class Trace3D(Object):
    """The 3D trace (use vv.Trace(...)). It is a window object so that the window samples it after every update, and a
    member of its target's scene, which draws it as a polyline."""

    _PARAMS = Object._PARAMS + ("target", "point", "color", "thickness", "delay", "head", "max_points")
    _ANCHOR = None
    _POINTS = ()
    _COLORS = ()

    def __init__(self, target, *extra, point=None, color=None, thickness=1.5, delay=None, head=False, max_points=None, **common):
        if extra:
            fail("Trace", "the options after the target must be given by name",
                 "write e.g. vv.Trace(ball, color='cyan', thickness=2)")
        self.target, self.point, self.color, self.thickness = target, point, color, thickness
        self.delay, self.head, self.max_points = delay, head, max_points
        self._scene = getattr(target, "_scene", None)
        self._buf, self._start, self._n = np.empty((256, 3)), 0, 0
        self._slot, self._last_time, self._cfg, self._version, self._cache = -1, 0.0, None, 0, None
        super().__init__(**common)
        self._cfg = (id(target), self.point, delay)
        self._scene._add_object(self)

    # ---- validation ------------------------------------------------------------------------------------------------
    def _validate_extra(self):
        self._req(isinstance(self.target, Object3D), "target must be a 3D object",
                  "pass the object to follow, e.g. vv.Trace(ball); a 2D object gives the ordinary 2D trace")
        resolve_point(self.target, self.point)
        _rgb(self.color, "Trace")
        self._req(_num(self.thickness) and self.thickness >= 0, f"thickness must be >= 0 (got {self.thickness!r})", "pass e.g. thickness=1.5 (pixels)")
        self._req(self.delay is None or (_num(self.delay) and self.delay > 0),
                  f"delay must be None or a number of seconds > 0 (got {self.delay!r})", "pass e.g. delay=0.5, or leave it out for a smooth curve")
        self._req(isinstance(self.head, bool), "head must be True or False", "pass head=True")
        self._req(self.max_points is None or (isinstance(self.max_points, int) and not isinstance(self.max_points, bool) and self.max_points >= 2),
                  f"max_points must be None or an integer >= 2 (got {self.max_points!r})", "pass e.g. max_points=500")

    def _check_point(self, p, field):
        pass

    def _clip_system(self):
        return None                                              # nothing for the 2D painter to clip

    def _changed(self):
        super()._changed()
        if (id(self.target), self.point, self.delay) != self._cfg:
            self.clear()
        elif self.max_points is not None and self._n > self.max_points:
            self._start += self._n - self.max_points
            self._n = self.max_points
        self._version += 1
        self._cache = None
        self._scene._touch()

    # ---- the recorded path -----------------------------------------------------------------------------------------------
    def __len__(self):
        return self._n

    def _pts(self):
        return self._buf[self._start:self._start + self._n]

    @property
    def points(self):
        """The recorded path as a list of (x, y, z) tuples (world coordinates)."""
        return [tuple(float(v) for v in p) for p in self._pts()]

    def points_array(self):
        """The recorded path as a (N, 3) array (a copy)."""
        return self._pts().copy()

    def clear(self):
        """Forget the recorded path and start again."""
        self._n, self._start, self._slot = 0, 0, -1
        self._cfg = (id(self.target), self.point, self.delay)
        self._version += 1
        self._cache = None
        self._scene._touch()

    def extend(self, points):
        """Append points (an (N, 3) array or a list of (x, y, z)) to the path, as if the target had visited them."""
        a = np.asarray(points, dtype=np.float64)
        self._req(a.ndim == 2 and a.shape[1] == 3 and np.isfinite(a).all(), "points must be an array of shape (N, 3) with finite numbers", "pass e.g. [(0, 0, 0), (1, 0, 0)]")
        for p in a:
            self._append(p)
        self._touched()

    def _append(self, p):
        m = self.max_points
        if m is not None and self._n >= m:                      # full: forget the oldest point
            self._start += 1
            self._n -= 1
        while self._start + self._n >= len(self._buf):
            if self._start > 0:                                 # make room by moving the points to the front
                self._buf[:self._n] = self._buf[self._start:self._start + self._n].copy()
                self._start = 0
            else:                                               # or grow
                bigger = np.empty((2 * len(self._buf), 3))
                bigger[:self._n] = self._buf[:self._n]
                self._buf = bigger
        self._buf[self._start + self._n] = p
        self._n += 1

    def _touched(self):
        self._version += 1
        self._cache = None
        self._scene._touch()

    def _point_name(self):
        return resolve_point(self.target, self.point)

    def _tracked(self):
        return trace_world(self.target, self._point_name())

    def _sample(self, t):
        """Called by the window after every update with the animation-clock time t (seconds)."""
        if self.target not in self._scene._objects:
            return                                              # the target was removed
        if t < self._last_time - 1e-12:                         # the clock went backwards: vv.restart()
            self.clear()
        self._last_time = t
        if self.delay is not None:
            slot = int(t / self.delay + 1e-9)
            if slot <= self._slot:
                return
            self._slot = slot
        p = self._tracked()
        if self._n and np.array_equal(p, self._buf[self._start + self._n - 1]):
            return                                              # a target at rest adds nothing
        self._append(p)
        self._touched()

    # ---- where it lives -------------------------------------------------------------------------------------------------------
    @property
    def scene(self):
        return self._scene

    def to_axes(self, system):
        """A 3D trace lives in the scene of its target; this only checks that `system` belongs to that scene."""
        from .axes3d import Axes3D
        from .scene3d import Scene3D
        scene = system._scene if isinstance(system, Axes3D) else system if isinstance(system, Scene3D) else None
        self._req(scene is not None, "a 3D trace can only be associated with a 3D coordinate system", "pass an Axes3D or the Scene3D of the target")
        self._req(scene is self._scene, "a trace stays in the scene of its target", "associate the target with the other scene instead")
        return self

    def remove(self):
        super().remove()
        if self in self._scene._objects:
            self._scene._remove_object(self)

    # ---- drawing (called by Scene3D) ----------------------------------------------------------------------------------------------
    def _sig(self):
        return (self._version, self._n, self.target._sig() if self.head else None)

    def parts(self, background, foreground):
        key = (self._sig(), tuple(background), tuple(foreground))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        pts = self._pts()
        a, b = pts[:-1], pts[1:]
        if self.head and len(pts):
            current = self._tracked()
            if not np.array_equal(current, pts[-1]):            # a live segment from the last recorded point to the target
                a, b = np.vstack([a, pts[-1:]]), np.vstack([b, current[None, :]])
        colour = _rgb(self.color, "Trace") or tuple(float(v) for v in foreground)
        result = [("lines", a, b, colour, float(self.thickness), float(self.opacity))] if len(a) else []
        self._cache = (key, result)
        return result


class Trace(metaclass=_Dimensional):
    """Trace(target, ...): the target's dimension picks the 2D or the 3D trace (see Trace3D)."""
    _d2, _d3, _points = _Trace2D, Trace3D, ("target",)
