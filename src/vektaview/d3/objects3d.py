"""3D objects: Sphere3D, Box3D, Cylinder3D, Cone3D, and the shared Line, Arrow and Dot that also accept (x, y, z).

    scene = vv.Scene3D()
    axes = vv.Axes3D(x_range=(-5, 5, 1), y_range=(-5, 5, 1), z_range=(0, 6, 1))

    ball = vv.Sphere3D(position=(1, 2, 3), radius=0.5, color="cyan").to_axes(axes)
    arrow = vv.Arrow(start=(0, 0, 0), end=(2, 1, 4), color="orange").to_axes(axes)         # 3 numbers: a 3D arrow
    line = vv.Line(start=ball, end=(3, 3, 0))                                              # an end may be another 3D object
    flat = vv.Arrow(start=(0, 0), end=(1, 1))                                              # 2 numbers: the usual 2D arrow

How a 3D object finds its place
  * It belongs to a Scene3D: the one given as scene=..., else the scene of the axes in .to_axes(axes), else the last Scene3D
    created. With no scene at all there is an error.
  * Its numbers are read in a coordinate system: .to_axes(axes) uses the Axes3D, otherwise the scene's own world
    coordinates. Lengths (radius, size, height) are always world units.
  * Dimensions must agree: Line((0, 0), (1, 1, 1)) is an error, a 2D object cannot be placed in a 3D system, and a 3D object
    cannot be placed in a 2D one.
Like the 2D objects they have .set(...), assignment of parameters (ball.radius = 2), .position / .move_to(...), .visible,
.id and .remove(), so the same every_frame callbacks animate them; every change is validated and undone if it fails.
Solids are drawn opaque (the 3D renderer does not blend triangles yet), so opacity must stay 1 for them.
"""
import functools
import itertools
import math

import numpy as np

from ..core import _context
from .axes3d import Axes3D
from ..core.colors import parse_color
from ..core.errors import fail
from ..d2.objects import Object as _Object2D
from ..d2.objects import _num
from .scene3d import Scene3D

DEFAULT_SOLID = (110, 170, 240)
_order = itertools.count()


# ================================================================================================ small helpers
def _rgb(c, who):
    """None, a colour name or '#rrggbb', or (r, g, b) -> None or a tuple of floats."""
    if c is None:
        return None
    if isinstance(c, str):
        return tuple(float(v) for v in parse_color(c, who))
    if isinstance(c, (tuple, list, np.ndarray)) and len(c) == 3 and all(_num(v) and 0 <= v <= 255 for v in c):
        return tuple(float(v) for v in c)
    fail(who, f"color must be None, a name, '#rrggbb' or (r, g, b) with values 0..255 (got {c!r})", "pass e.g. color='cyan'")


def _is_point3(p):
    return isinstance(p, (tuple, list, np.ndarray)) and len(p) == 3 and all(_num(v) for v in p)


def _dim(v):
    """2 or 3 for something that is a 2D or 3D point (a tuple or an object), else None."""
    if isinstance(v, Object3D):
        return 3
    if isinstance(v, _Object2D):
        return 2
    if isinstance(v, (tuple, list, np.ndarray)) and len(v) in (2, 3) and all(_num(x) for x in v):
        return len(v)
    return None


def _basis(axis):
    """Orthonormal (u, v, w) with w along `axis`."""
    w = np.asarray(axis, float)
    w = w / np.linalg.norm(w)
    helper = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(w, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(w, u), w


@functools.lru_cache(maxsize=16)
def _unit_sphere(n):
    """Vertices and triangles of a unit UV sphere with n rings and 2n segments (no degenerate triangles at the poles)."""
    nu, nv = 2 * n, n
    u = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    v = np.linspace(0, math.pi, nv + 1)
    verts = np.column_stack([(np.sin(v)[:, None] * np.cos(u)[None, :]).ravel(), (np.sin(v)[:, None] * np.sin(u)[None, :]).ravel(),
                             np.repeat(np.cos(v), nu)])
    faces = []
    for j in range(nv):
        for i in range(nu):
            a, b, c, d = j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + i, (j + 1) * nu + (i + 1) % nu
            if j > 0:
                faces.append([a, b, d])
            if j < nv - 1:
                faces.append([a, d, c])
    verts.setflags(write=False)
    return verts, np.array(faces, dtype=np.int64)


_BOX_FACES = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
_BOX_EDGES = np.array([[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]])


def box_mesh(center, size):
    """8 corners (index bit 0 = x, bit 1 = y, bit 2 = z, set = +) and 12 triangles of an axis-aligned box."""
    c, h = np.asarray(center, float), np.asarray(size, float) / 2
    verts = np.array([[c[0] + (h[0] if i & 1 else -h[0]), c[1] + (h[1] if i & 2 else -h[1]), c[2] + (h[2] if i & 4 else -h[2])] for i in range(8)])
    return verts, _BOX_FACES


def cylinder_mesh(base, radius, height, axis, segments):
    """A closed cylinder standing on the circle centred at `base`, `height` long along `axis`."""
    u, v, w = _basis(axis)
    t = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    ring = np.asarray(base, float) + radius * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)
    verts = np.vstack([ring, ring + height * w, np.asarray(base, float), np.asarray(base, float) + height * w])
    i, n = np.arange(segments), (np.arange(segments) + 1) % segments
    S = segments
    side = np.vstack([np.column_stack([i, n, S + n]), np.column_stack([i, S + n, S + i])])
    bottom = np.column_stack([n, i, np.full(S, 2 * S)])
    top = np.column_stack([S + i, S + n, np.full(S, 2 * S + 1)])
    return verts, np.vstack([side, bottom, top]).astype(np.int64)


def cone_mesh(base, radius, height, axis, segments):
    """A closed cone: base circle centred at `base`, apex `height` away along `axis`."""
    u, v, w = _basis(axis)
    t = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    ring = np.asarray(base, float) + radius * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)
    verts = np.vstack([ring, np.asarray(base, float) + height * w, np.asarray(base, float)])
    i, n = np.arange(segments), (np.arange(segments) + 1) % segments
    S = segments
    side = np.column_stack([i, n, np.full(S, S)])
    bottom = np.column_stack([n, i, np.full(S, S + 1)])
    return verts, np.vstack([side, bottom]).astype(np.int64)


# ================================================================================================ the base class
class Object3D:
    """What the 3D objects share: the scene and coordinate system they belong to, validated parameters, change tracking."""

    _PARAMS = ("visible", "opacity", "id")
    _ALIAS = {}                  # public name -> attribute name
    _ANCHOR = None               # attribute holding the movable anchor point (None: the object has no single position)
    _POINTS = ()                 # attributes holding one point: an (x, y, z) tuple or another 3D object
    _SOLID = False               # drawn with triangles: opaque only
    _is_object3d = True

    def __init__(self, visible=True, id=None, opacity=1.0, scene=None):
        window = _context.current(type(self).__name__)
        if scene is None:
            scene = getattr(window, "_last_scene", None)
            if scene is None:
                fail(self._name(), "there is no Scene3D to put this object in", "create one first: scene = vv.Scene3D(), or pass scene=...")
        elif not isinstance(scene, Scene3D):
            fail(self._name(), f"scene must be a Scene3D (got {scene!r})", "pass the Scene3D this object belongs to")
        d = self.__dict__
        d.update(window=window, _scene=scene, _axes=None, _version=0, _cache=None, _order=next(_order), _ready=False)
        self.visible, self.id, self.opacity = visible, id, opacity
        self._validate()
        self._check_cycle()
        scene._add_object(self)
        d["_ready"] = True

    # ---- change control -------------------------------------------------------------------------------------
    def __setattr__(self, name, value):
        d = self.__dict__
        if not d.get("_ready") or name not in self._PARAMS:
            object.__setattr__(self, name, value)
            return
        snapshot = dict(d)
        try:
            object.__setattr__(self, name, value)
            self._changed()
        except Exception:
            d.clear()
            d.update(snapshot)
            raise

    def set(self, **kwargs):
        """Change several parameters at once; if one is wrong nothing changes. Returns the object."""
        snapshot = dict(self.__dict__)
        inverse = {v: k for k, v in self._ALIAS.items()}
        for key in kwargs:
            if self._ALIAS.get(key, key) not in self._PARAMS:
                valid = ", ".join(inverse.get(p, p) for p in self._PARAMS)
                fail(self._name(), f"unknown or read-only parameter {key!r}", f"settable parameters: {valid}")
        try:
            for key, value in kwargs.items():
                object.__setattr__(self, self._ALIAS.get(key, key), value)
            self._changed()
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(snapshot)
            raise
        return self

    def _changed(self):
        self._validate()
        self._check_cycle()
        d = self.__dict__
        d["_version"] += 1
        d["_cache"] = None
        self._scene._touch()

    def _name(self):
        return type(self).__name__

    def _req(self, cond, problem, fix):
        if not cond:
            fail(self._name(), problem, fix)

    def __repr__(self):
        return f"<{self._name()}{' ' + repr(self.id) if self.id else ''}>"

    # ---- validation ---------------------------------------------------------------------------------------------
    def _validate(self):
        self._req(isinstance(self.visible, bool), "visible must be True or False", "pass a bool")
        self._req(_num(self.opacity) and 0 <= self.opacity <= 1, f"opacity must be between 0 and 1 (got {self.opacity!r})", "pass a number in [0, 1]")
        self._req(not self._SOLID or self.opacity == 1,
                  "this solid is drawn opaque for now: opacity must stay 1",
                  "triangles are not blended yet; use a Line or Dot for something see-through")
        self._req(self.id is None or isinstance(self.id, str), f"id must be a string (got {self.id!r})", "pass e.g. id='ball'")
        for p in self._POINTS:
            self._check_point(getattr(self, p), p)
        self._validate_extra()

    def _validate_extra(self):
        pass

    def _check_point(self, p, field):
        if isinstance(p, Object3D):
            self._req(p is not self, f"{field} cannot reference the object itself", "reference another object")
            self._req(p._scene is self._scene, f"{field} references an object of another scene", "use objects of the same scene")
        elif isinstance(p, _Object2D):
            fail(self._name(), f"{field} is a 2D object, but this object is 3D", "use a 3D object or an (x, y, z) tuple")
        elif isinstance(p, (tuple, list, np.ndarray)) and len(p) == 2 and all(_num(v) for v in p):
            fail(self._name(), f"{field} has two coordinates {tuple(p)!r}, but this object is 3D", "give three: (x, y, z)")
        else:
            self._req(_is_point3(p), f"{field} must be an (x, y, z) tuple or a 3D object (got {p!r})", "pass e.g. (0, 0, 0)")

    def _refs(self):
        return [getattr(self, p) for p in self._POINTS if isinstance(getattr(self, p), Object3D)]

    def _check_cycle(self):
        seen, stack = set(), [self]
        while stack:
            o = stack.pop()
            for r in o._refs():
                self._req(r is not self, "objects refer to each other in a circle", "a point may follow another object, but not itself")
                if id(r) not in seen:
                    seen.add(id(r))
                    stack.append(r)

    def _sig(self):
        """A fingerprint that changes when this object, or an object it follows, changes."""
        return (self._version, tuple(r._sig() for r in self._refs()))

    # ---- where it is ----------------------------------------------------------------------------------------------
    @property
    def scene(self):
        return self._scene

    def to_axes(self, system):
        """Read this object's numbers in the coordinate system `system` (an Axes3D; a Scene3D means its plain world coordinates)."""
        if isinstance(system, Axes3D):
            scene, axes = system._scene, system
        elif isinstance(system, Scene3D):
            scene, axes = system, None
        elif isinstance(system, _Object2D) or hasattr(system, "to_window"):
            fail(self._name(), "a 3D object cannot be associated with a 2D coordinate system", "pass an Axes3D (or the Scene3D) instead")
        else:
            fail(self._name(), f"argument is not a coordinate system (got {system!r})", "pass an Axes3D or a Scene3D")
        for r in self._refs():
            self._req(r._scene is scene, "it follows an object of another scene", "keep the objects of one scene together")
        if scene is not self._scene:
            self._scene._remove_object(self)
            self.__dict__["_scene"] = scene
            scene._add_object(self)
        d = self.__dict__
        d["_axes"], d["_version"], d["_cache"] = axes, d["_version"] + 1, None
        scene._touch()
        return self

    def _world(self, p):
        """A point of this object (tuple or 3D object) in world coordinates."""
        if isinstance(p, Object3D):
            return p.world_position()
        a = np.asarray(p, dtype=np.float64)
        return self._axes.to_world(a) if self._axes is not None else a

    def world_position(self):
        if self._ANCHOR is None:
            fail(self._name(), "this object has no single position", "use its own points (start / end)")
        return self._world(getattr(self, self._ANCHOR))

    @property
    def position(self):
        self._req(self._ANCHOR is not None, "this object has no single position", "use its own points (start / end)")
        p = getattr(self, self._ANCHOR)
        return tuple(float(v) for v in (p.world_position() if isinstance(p, Object3D) else p))

    @position.setter
    def position(self, value):
        self._req(self._ANCHOR is not None, "position cannot be assigned", "use .set(...) with its own parameters")
        setattr(self, self._ANCHOR, value)

    def move_to(self, position):
        """Place at a tuple, or on another 3D object, once (not live)."""
        self._req(self._ANCHOR is not None, "this object has no single position to move", "set its own points (start / end) instead")
        pt = tuple(float(v) for v in position.world_position()) if isinstance(position, Object3D) else position
        setattr(self, self._ANCHOR, pt)

    def remove(self):
        deps = [o for o in self._scene._objects if o is not self and self in o._refs()]
        self._req(not deps, "cannot remove, other objects follow it: " + ", ".join(d.id or d._name() for d in deps),
                  "remove or re-point those objects first")
        self._scene._remove_object(self)

    # ---- drawing ---------------------------------------------------------------------------------------------------------
    def parts(self, background, foreground):
        """What the renderer draws for this object: [("mesh", vertices, faces, colour, ambient) | ("lines", a, b, colour,
        width, opacity) | ("points", positions, colour, radius, opacity)]. Cached until the object (or one it follows) changes."""
        key = (self._sig(), tuple(background), tuple(foreground))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        result = self._build(background, foreground)
        self.__dict__["_cache"] = (key, result)
        return result

    def _build(self, background, foreground):
        raise NotImplementedError


class _Solid(Object3D):
    """Common to the solids: a colour, drawn opaque, flat-shaded."""
    _SOLID = True

    def _colour(self, foreground):
        return _rgb(self.color, self._name()) or DEFAULT_SOLID


# ================================================================================================ the solids
class Sphere3D(_Solid):
    """Sphere3D(position=(0, 0, 0), radius=1, color=None, resolution=20): `resolution` rings and twice as many segments."""
    _PARAMS = Object3D._PARAMS + ("_position", "radius", "color", "resolution")
    _ALIAS = {"position": "_position"}
    _ANCHOR = "_position"
    _POINTS = ("_position",)

    def __init__(self, position=(0, 0, 0), radius=1.0, color=None, resolution=20, **common):
        self._position, self.radius, self.color, self.resolution = position, radius, color, resolution
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.radius) and self.radius > 0, f"radius must be > 0 (got {self.radius!r})", "pass e.g. radius=1")
        self._req(isinstance(self.resolution, int) and not isinstance(self.resolution, bool) and 3 <= self.resolution <= 128,
                  f"resolution must be an integer from 3 to 128 (got {self.resolution!r})", "pass e.g. resolution=20")
        _rgb(self.color, self._name())

    def _build(self, background, foreground):
        verts, faces = _unit_sphere(self.resolution)
        return [("mesh", verts * float(self.radius) + self.world_position(), faces, self._colour(foreground), 0.3)]


class Box3D(_Solid):
    """Box3D(position=(0, 0, 0), size=(1, 1, 1), color=None, outline=None): an axis-aligned box centred at `position`;
    `size` is (width in x, depth in y, height in z) or one number for a cube; `outline` draws its 12 edges in a colour."""
    _PARAMS = Object3D._PARAMS + ("_position", "size", "color", "outline")
    _ALIAS = {"position": "_position"}
    _ANCHOR = "_position"
    _POINTS = ("_position",)

    def __init__(self, position=(0, 0, 0), size=(1, 1, 1), color=None, outline=None, **common):
        self._position, self.size, self.color, self.outline = position, size, color, outline
        super().__init__(**common)

    def _size3(self):
        return np.full(3, float(self.size)) if _num(self.size) else np.asarray(self.size, float)

    def _validate_extra(self):
        ok = _num(self.size) and self.size > 0 or (_is_point3(self.size) and all(v > 0 for v in self.size))
        self._req(ok, f"size must be a number > 0 or three numbers > 0 (got {self.size!r})", "pass e.g. size=2 or size=(2, 1, 0.5)")
        _rgb(self.color, self._name())
        _rgb(self.outline, self._name())

    def _build(self, background, foreground):
        verts, faces = box_mesh(self.world_position(), self._size3())
        out = [("mesh", verts, faces, self._colour(foreground), 0.3)]
        if self.outline is not None:
            e = _BOX_EDGES
            out.append(("lines", verts[e[:, 0]], verts[e[:, 1]], _rgb(self.outline, self._name()), 1.5, 1.0))
        return out


class _Round(_Solid):
    """Common to Cylinder3D and Cone3D: a circular base at `position`, `height` along `axis`."""
    _PARAMS = Object3D._PARAMS + ("_position", "radius", "height", "axis", "color", "segments")
    _ALIAS = {"position": "_position"}
    _ANCHOR = "_position"
    _POINTS = ("_position",)

    def __init__(self, position=(0, 0, 0), radius=1.0, height=2.0, axis=(0, 0, 1), color=None, segments=32, **common):
        self._position, self.radius, self.height, self.axis, self.color, self.segments = position, radius, height, axis, color, segments
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.radius) and self.radius > 0, f"radius must be > 0 (got {self.radius!r})", "pass e.g. radius=1")
        self._req(_num(self.height) and self.height > 0, f"height must be > 0 (got {self.height!r})", "pass e.g. height=2")
        self._req(_is_point3(self.axis) and any(v != 0 for v in self.axis), f"axis must be three numbers, not all zero (got {self.axis!r})",
                  "pass e.g. axis=(0, 0, 1)")
        self._req(isinstance(self.segments, int) and not isinstance(self.segments, bool) and 3 <= self.segments <= 256,
                  f"segments must be an integer from 3 to 256 (got {self.segments!r})", "pass e.g. segments=32")
        _rgb(self.color, self._name())


class Cylinder3D(_Round):
    """Cylinder3D(position=(0, 0, 0), radius=1, height=2, axis=(0, 0, 1), color=None, segments=32): stands on the circle
    centred at `position` and rises `height` along `axis`."""
    def _build(self, background, foreground):
        verts, faces = cylinder_mesh(self.world_position(), float(self.radius), float(self.height), self.axis, self.segments)
        return [("mesh", verts, faces, self._colour(foreground), 0.3)]


class Cone3D(_Round):
    """Cone3D(position=(0, 0, 0), radius=1, height=2, axis=(0, 0, 1), color=None, segments=32): base circle centred at
    `position`, apex `height` away along `axis`."""
    def _build(self, background, foreground):
        verts, faces = cone_mesh(self.world_position(), float(self.radius), float(self.height), self.axis, self.segments)
        return [("mesh", verts, faces, self._colour(foreground), 0.3)]


# ================================================================================================ lines, arrows, dots
class Line3D(Object3D):
    """Line(start, end, color=None, thickness=1.5): `start` and `end` are (x, y, z) tuples or other 3D objects (followed live)."""
    _PARAMS = Object3D._PARAMS + ("start", "end", "color", "thickness")
    _POINTS = ("start", "end")

    def __init__(self, start, end, color=None, thickness=1.5, **common):
        self.start, self.end, self.color, self.thickness = start, end, color, thickness
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.thickness) and self.thickness >= 0, f"thickness must be >= 0 (got {self.thickness!r})", "pass e.g. thickness=1.5 (pixels)")
        _rgb(self.color, self._name())

    def world_position(self):
        return (self._world(self.start) + self._world(self.end)) / 2

    def _colour(self, foreground):
        return _rgb(self.color, self._name()) or tuple(float(v) for v in foreground)

    def _build(self, background, foreground):
        a, b = self._world(self.start), self._world(self.end)
        return [("lines", a[None, :], b[None, :], self._colour(foreground), float(self.thickness), float(self.opacity))]


class Arrow3D(Line3D):
    """Arrow(start, end, color=None, thickness=1.5, head_length=None, head_radius=None): a line with a cone at `end`.
    The head is 0.16 of the arrow long and 0.4 as wide as it is long unless given (world units)."""
    _SOLID = True                                              # the head is a solid
    _PARAMS = Line3D._PARAMS + ("head_length", "head_radius")

    def __init__(self, start, end, color=None, thickness=1.5, head_length=None, head_radius=None, **common):
        self.head_length, self.head_radius = head_length, head_radius
        super().__init__(start, end, color, thickness, **common)

    def _validate_extra(self):
        super()._validate_extra()
        for name in ("head_length", "head_radius"):
            v = getattr(self, name)
            self._req(v is None or (_num(v) and v > 0), f"{name} must be None or > 0 (got {v!r})", f"pass e.g. {name}=0.3 (world units)")

    def _build(self, background, foreground):
        a, b = self._world(self.start), self._world(self.end)
        colour = self._colour(foreground)
        v = b - a
        length = float(np.linalg.norm(v))
        if length < 1e-12:
            return []
        head = min(float(self.head_length) if self.head_length else 0.16 * length, length)
        radius = float(self.head_radius) if self.head_radius else 0.4 * head
        direction = v / length
        base = b - direction * head
        verts, faces = cone_mesh(base, radius, head, direction, 16)
        out = [("mesh", verts, faces, colour, 0.45)]
        if head < length:
            out.append(("lines", a[None, :], base[None, :], colour, float(self.thickness), 1.0))
        return out


class Dot3D(Object3D):
    """Dot(position, radius=4, fill=None, color=None): a disc `radius` pixels wide at a 3D point, however far away it is."""
    _PARAMS = Object3D._PARAMS + ("_position", "radius", "fill", "color")
    _ALIAS = {"position": "_position"}
    _ANCHOR = "_position"
    _POINTS = ("_position",)

    def __init__(self, position, radius=4, fill=None, color=None, **common):
        self._position, self.radius, self.fill, self.color = position, radius, fill, color
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.radius) and self.radius >= 0, f"radius must be >= 0 (got {self.radius!r})", "pass e.g. radius=4 (pixels)")
        _rgb(self.fill, self._name())
        _rgb(self.color, self._name())

    def _build(self, background, foreground):
        colour = _rgb(self.fill, self._name()) or _rgb(self.color, self._name()) or tuple(float(v) for v in foreground)
        return [("points", self.world_position()[None, :], colour, float(self.radius), float(self.opacity))]


# ================================================================================================ one name, two dimensions
class _Dimensional(type):
    """vv.Line / vv.Arrow / vv.Dot: the number of coordinates of the points picks the 2D or the 3D class."""

    def __call__(cls, *args, **kwargs):
        given = dict(zip(cls._points, args))
        given.update({k: v for k, v in kwargs.items() if k in cls._points})
        dims = {name: _dim(v) for name, v in given.items()}
        dims = {name: d for name, d in dims.items() if d is not None}
        if len(set(dims.values())) > 1:
            parts = ", ".join(f"{name} is {d}D" for name, d in dims.items())
            fail(cls.__name__, f"the points of one object must all have the same number of coordinates: {parts}",
                 "use (x, y) for all of them, or (x, y, z) for all of them")
        impl = cls._d3 if 3 in dims.values() else cls._d2
        return impl(*args, **kwargs)

    def __instancecheck__(cls, obj):
        return isinstance(obj, (cls._d2, cls._d3))

    def __subclasscheck__(cls, sub):
        return issubclass(sub, (cls._d2, cls._d3))


from ..d2.objects import Arrow as _Arrow2D     # noqa: E402  (the 2D classes keep their own module)
from ..d2.objects import Dot as _Dot2D         # noqa: E402
from ..d2.objects import Line as _Line2D       # noqa: E402


class Line(metaclass=_Dimensional):
    """Line(start, end, ...): two (x, y) points make the 2D line, two (x, y, z) points make a 3D line (see Line3D)."""
    _d2, _d3, _points = _Line2D, Line3D, ("start", "end")


class Arrow(metaclass=_Dimensional):
    """Arrow(start, end, ...): (x, y) points make the 2D arrow, (x, y, z) points a 3D arrow (see Arrow3D)."""
    _d2, _d3, _points = _Arrow2D, Arrow3D, ("start", "end")


class Dot(metaclass=_Dimensional):
    """Dot(position, ...): an (x, y) position makes the 2D dot, an (x, y, z) position a 3D dot (see Dot3D)."""
    _d2, _d3, _points = _Dot2D, Dot3D, ("position",)
