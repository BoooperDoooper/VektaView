import itertools
import math
import numpy as np
from ..core import _context
from ..core.colors import parse_color
from ..core.errors import fail

_order = itertools.count()


def _num(v):
    return (isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, (bool, np.bool_)) and math.isfinite(v))


def _is_pair(p):
    return isinstance(p, (tuple, list, np.ndarray)) and len(p) == 2 and _num(p[0]) and _num(p[1])


def text_size(text, size):
    """Real size in DIP from the text backend (GDI on Windows)."""
    from ..core._text import measure
    return measure(text, size)


class Object:
    """Common interface of everything drawn in a window (docs, section 9)."""

    _PARAMS = ("visible", "opacity", "z", "draggable")
    _ALIAS = {}              # public name -> attribute name
    _ANCHOR = "center"       # attribute holding the movable anchor point (None: not movable)
    _POINTS = ()             # attributes holding one point (tuple or Object)
    _POINT_LISTS = ()        # attributes holding a list of points
    _COLORS = ("color",)     # attributes holding a color or None
    _is_system = False

    def __init__(self, visible=True, id=None, opacity=1.0, z=None, draggable=False):
        self.window = _context.current(type(self).__name__)
        self.visible, self.id, self.opacity = visible, id, opacity
        self.z, self.draggable = z, draggable
        self._system, self._bound = self.window, False
        self._placement = {}
        self._consumed = False
        self._order = next(_order)
        self._click, self._hover, self._drag = [], [], []
        self._validate()
        self._check_cycle()
        self.window._register(self)
        self._ready = True

    # ---- change control -------------------------------------------------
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
        self.window.dirty = True
        self.window._layout_dirty = True

    def _name(self):
        return type(self).__name__

    def _req(self, cond, problem, fix):
        if not cond:
            fail(self._name(), problem, fix)

    # ---- validation -------------------------------------------------------
    def _validate(self):
        n = self._name()
        self._req(isinstance(self.visible, bool), "visible must be True or False", "pass a bool")
        self._req(_num(self.opacity) and 0 <= self.opacity <= 1,
                  f"opacity must be between 0 and 1 (got {self.opacity!r})", "pass a number in [0, 1]")
        self._req(self.z is None or _num(self.z), "z must be a number", "pass e.g. z=2")
        self._req(self.draggable in (False, True, "x", "y"),
                  f"draggable must be False, True, 'x' or 'y' (got {self.draggable!r})", "use one of those values")
        self._req(self.draggable is False or self._ANCHOR is not None,
                  "this object cannot be dragged", "remove draggable=...")
        for c in self._COLORS:
            v = getattr(self, c, None)
            if v is not None:
                parse_color(v, n)
        for p in self._POINTS:
            self._check_point(getattr(self, p), p)
        for pl in self._POINT_LISTS:
            pts = getattr(self, pl)
            self._req(isinstance(pts, (list, tuple)) and len(pts) >= 2,
                      f"{pl} needs at least 2 points", "pass a list of tuples or objects")
            for p in pts:
                self._check_point(p, pl)
        self._validate_extra()

    def _validate_extra(self):
        pass

    def _check_point(self, p, field):
        if isinstance(p, Object):
            self._req(p is not self, f"{field} cannot reference the object itself", "reference another object")
            self._req(p.window is self.window, f"{field} references an object from another window",
                      "use objects of the same window")
        else:
            self._req(_is_pair(p), f"{field} must be an (x, y) tuple or an object (got {p!r})",
                      "pass e.g. (0, 0) or another object")

    def _refs(self):
        out = []
        for p in self._POINTS:
            v = getattr(self, p)
            if isinstance(v, Object):
                out.append(v)
        for pl in self._POINT_LISTS:
            out.extend(v for v in getattr(self, pl) if isinstance(v, Object))
        return out

    def _check_cycle(self):
        stack, seen = list(self._refs()), set()
        while stack:
            o = stack.pop()
            if o is self:
                fail(self._name(), "circular reference detected", "make sure no object follows itself, even indirectly")
            if id(o) not in seen:
                seen.add(id(o))
                stack.extend(o._refs())

    # ---- geometry ---------------------------------------------------------
    def _to_window_point(self, p):
        if isinstance(p, Object):
            return p.window_position()
        return self._system.to_window((float(p[0]), float(p[1])))

    def _to_own(self, p):
        if isinstance(p, Object):
            return self._system.to_data(p.window_position())
        return (float(p[0]), float(p[1]))

    def _anchor_window(self):
        return self._to_window_point(getattr(self, self._ANCHOR))

    def _clip_system(self):
        """The Axes / Grid this object is clipped to, or None when it may draw anywhere in the window.

        An object bound with .to_axes(...) is clipped to that system. An unbound object built only from other
        objects (an Arrow between two dots, a Label on a dot, a Circle around a dot) is clipped to their common
        system, so it disappears together with them. A plain (x, y) tuple among its points, or objects that live
        in different systems, switch clipping off: a window-space arrow may still point into a plot.
        """
        if getattr(self._system, "_is_system", False):
            return self._system
        points = [getattr(self, p) for p in self._POINTS] + [q for pl in self._POINT_LISTS for q in getattr(self, pl)]
        if not points or not all(isinstance(p, Object) for p in points):
            return None
        systems = [p._clip_system() for p in points]
        return systems[0] if systems[0] is not None and all(s is systems[0] for s in systems) else None

    def _trace_points(self):
        """{name: (x, y) in window coordinates} of the points a Trace can follow with Trace(target, point=name)."""
        return {"center": self._anchor_window()}

    def _trace_point(self, point):
        pts = self._trace_points()
        if isinstance(point, (str, int)) and not isinstance(point, bool) and point in pts:
            return pts[point]
        fail(self._name(), f"has no traceable point {point!r}", f"choose one of {list(pts)}")

    def window_position(self):
        return self._anchor_window()

    @property
    def position(self):
        return self._system.to_data(self._anchor_window())

    @position.setter
    def position(self, value):
        self._req(self._ANCHOR is not None, "position cannot be assigned", "use .set(...) with its own parameters")
        setattr(self, self._ANCHOR, value)

    def move_to(self, position):
        """Place at a tuple or on another object, once (not live)."""
        pt = self._to_own(position) if isinstance(position, Object) else position
        setattr(self, self._ANCHOR, pt)

    def _size(self):
        return (0.0, 0.0)

    def contains(self, x, y):
        w, h = self._size()
        if w <= 0 or h <= 0:
            return False
        cx, cy = self._anchor_window()
        return abs(x - cx) <= w / 2 and abs(y - cy) <= h / 2

    # ---- layout / binding ---------------------------------------------------
    def _placeable(self):
        return self._ANCHOR is not None

    def _place(self, side, d):
        self._req(not self._bound, f"cannot combine .to_axes(...) with .to_{side}(...)",
                  "use one or the other")
        self._req(self._placeable(), f"cannot be placed with .to_{side}(...)", "set its position parameters instead")
        self._req(_num(d), "distance must be a number", "pass a DIP distance such as 50")
        self._placement[side] = float(d)
        self.window._layout_dirty = True
        return self

    def to_left(self, d): return self._place("left", d)
    def to_right(self, d): return self._place("right", d)
    def to_top(self, d): return self._place("top", d)
    def to_bottom(self, d): return self._place("bottom", d)

    def to_axes(self, system):
        self._req(hasattr(system, "to_window") and hasattr(system, "to_data") and system is not self
                  and not self._is_system, "argument is not a coordinate system", "pass an Axes, NumberPlane or Window")
        self._req(not self._placement, "cannot combine .to_left/.to_right/.to_top/.to_bottom with .to_axes(...)",
                  "use one or the other")
        self._system, self._bound = system, True
        self.window.dirty = True
        return self

    def _apply_placement(self, W, H):
        p = self._placement
        if not p:
            return
        w, h = self._size()
        x, y = self._anchor_window()
        if "left" in p:
            x = -W / 2 + p["left"] + w / 2
        elif "right" in p:
            x = W / 2 - p["right"] - w / 2
        if "top" in p:
            y = H / 2 - p["top"] - h / 2
        elif "bottom" in p:
            y = -H / 2 + p["bottom"] + h / 2
        self._set_anchor_direct((x, y))

    def _set_anchor_direct(self, pt):
        object.__setattr__(self, self._ANCHOR, pt)

    # ---- interaction ----------------------------------------------------------
    def on_click(self, fn):
        self._click.append(fn)
        return fn

    def on_hover(self, fn):
        self._hover.append(fn)
        return fn

    def on_drag(self, fn):
        self._drag.append(fn)
        return fn

    # ---- lifetime -----------------------------------------------------------------
    def _dependents(self):
        return [o for o in self.window.objects if o is not self and (self in o._refs() or o._system is self)]

    def remove(self):
        deps = self._dependents()
        self._req(not deps, "cannot remove, other objects depend on it: "
                  + ", ".join(d.id or d._name() for d in deps), "remove or re-point those objects first")
        self.window._unregister(self)


class _Shape(Object):
    _COLORS = ("color", "fill")

    def _check_thickness(self):
        self._req(_num(self.thickness) and self.thickness >= 0, "thickness must be >= 0", "pass a DIP value")


class Dot(_Shape):
    _PARAMS = Object._PARAMS + ("_position", "radius", "fill", "color")
    _ALIAS = {"position": "_position"}
    _ANCHOR = "_position"
    _POINTS = ("_position",)

    def __init__(self, position, radius=4, fill=None, color=None, **common):
        self._position, self.radius, self.fill, self.color = position, radius, fill, color
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.radius) and self.radius >= 0, f"radius must be >= 0 (got {self.radius!r})", "pass a DIP value")

    def _size(self):
        return (2 * self.radius, 2 * self.radius)

    def contains(self, x, y):
        cx, cy = self._anchor_window()
        return math.hypot(x - cx, y - cy) <= max(self.radius, 3)


class Circle(_Shape):
    _PARAMS = Object._PARAMS + ("center", "radius", "fill", "color", "thickness")
    _POINTS = ("center",)

    def __init__(self, center, radius, fill=None, color=None, thickness=1, **common):
        self.center, self.radius, self.fill, self.color, self.thickness = center, radius, fill, color, thickness
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.radius) and self.radius >= 0, f"radius must be >= 0 (got {self.radius!r})", "pass a DIP value")
        self._check_thickness()

    def _size(self):
        return (2 * self.radius + self.thickness,) * 2

    def contains(self, x, y):
        cx, cy = self._anchor_window()
        return math.hypot(x - cx, y - cy) <= self.radius + self.thickness / 2


class Ellipse(_Shape):
    _PARAMS = Object._PARAMS + ("center", "width", "height", "fill", "color", "thickness")
    _POINTS = ("center",)

    def __init__(self, center, width, height, fill=None, color=None, thickness=1, **common):
        self.center, self.width, self.height = center, width, height
        self.fill, self.color, self.thickness = fill, color, thickness
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.width) and _num(self.height) and self.width >= 0 and self.height >= 0,
                  "width and height must be >= 0", "pass DIP values")
        self._check_thickness()

    def _size(self):
        return (self.width + self.thickness, self.height + self.thickness)

    def contains(self, x, y):
        cx, cy = self._anchor_window()
        a, b = self.width / 2 or 1e-9, self.height / 2 or 1e-9
        return ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1


class Rectangle(Ellipse):
    _PARAMS = Ellipse._PARAMS + ("corner_radius",)

    def __init__(self, center, width, height, fill=None, color=None, thickness=1, corner_radius=0, **common):
        self.corner_radius = corner_radius
        super().__init__(center, width, height, fill, color, thickness, **common)

    def _validate_extra(self):
        super()._validate_extra()
        self._req(_num(self.corner_radius) and self.corner_radius >= 0, "corner_radius must be >= 0", "pass a DIP value")

    contains = Object.contains


class Polygon(_Shape):
    _PARAMS = Object._PARAMS + ("points", "fill", "color", "thickness", "closed")
    _ANCHOR = None
    _POINT_LISTS = ("points",)

    def __init__(self, points, fill=None, color=None, thickness=1, closed=True, **common):
        self.points, self.fill, self.color, self.thickness, self.closed = list(points), fill, color, thickness, closed
        super().__init__(**common)

    def _validate_extra(self):
        self._check_thickness()
        self._req(self.closed or self.fill is None, "an open polygon (closed=False) cannot have a fill",
                  "use fill=None or closed=True")

    def points_window(self):
        return [self._to_window_point(p) for p in self.points]

    def _anchor_window(self):
        pts = np.array(self.points_window())
        return tuple(pts.mean(axis=0))

    def _size(self):
        pts = np.array(self.points_window())
        return tuple(pts.max(axis=0) - pts.min(axis=0))

    def _trace_points(self):
        pts = {i: p for i, p in enumerate(self.points_window())}
        pts["center"] = self._anchor_window()
        return pts

    def contains(self, x, y):
        pts = self.points_window()
        inside = False
        for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
            if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
                inside = not inside
        return inside


class Line(Object):
    _PARAMS = Object._PARAMS + ("start", "end", "color", "thickness", "dashed")
    _ANCHOR = None
    _POINTS = ("start", "end")

    def __init__(self, start, end, color=None, thickness=1, dashed=False, **common):
        self.start, self.end, self.color, self.thickness, self.dashed = start, end, color, thickness, dashed
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.thickness) and self.thickness >= 0, "thickness must be >= 0", "pass a DIP value")

    def endpoints_window(self):
        return self._to_window_point(self.start), self._to_window_point(self.end)

    def _anchor_window(self):
        return self._to_window_point(self.start)

    def _trace_points(self):
        a, b = self.endpoints_window()
        return {"start": a, "end": b, "origin": a, "tip": b}


class Arrow(Line):
    def __init__(self, start, end, color=None, thickness=1, **common):
        super().__init__(start, end, color, thickness, False, **common)


class Vector(Object):
    _PARAMS = Object._PARAMS + ("start", "magnitude", "angle", "color", "thickness", "degrees")
    _ANCHOR = "start"
    _POINTS = ("start",)

    def __init__(self, start, magnitude, angle, color=None, thickness=1, degrees=False, **common):
        self.start, self.magnitude, self.angle = start, magnitude, angle
        self.color, self.thickness, self.degrees = color, thickness, degrees
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.magnitude) and self.magnitude >= 0,
                  f"magnitude must be non-negative (got {self.magnitude!r})",
                  "pass a value >= 0 and set the angle to point the other way")
        self._req(_num(self.angle), "angle must be a number", "pass radians, or degrees=True for degrees")
        self._req(_num(self.thickness) and self.thickness >= 0, "thickness must be >= 0", "pass a DIP value")

    def tip_window(self):
        """tip = start + magnitude*(cos a, sin a), evaluated in the vector's own system."""
        sx, sy = self._to_own(self.start)
        a = math.radians(self.angle) if self.degrees else self.angle
        straight = getattr(self._system, "_vector_tip", None)
        if straight is not None:                 # polar: stay straight on screen
            return straight(self._anchor_window(), self.magnitude, a)
        return self._system.to_window((sx + self.magnitude * math.cos(a), sy + self.magnitude * math.sin(a)))

    def endpoints_window(self):
        return self._anchor_window(), self.tip_window()

    def _trace_points(self):
        a, b = self.endpoints_window()
        return {"start": a, "end": b, "origin": a, "tip": b}


class Arc(Object):
    _PARAMS = Object._PARAMS + ("center", "radius", "start_angle", "end_angle", "color", "thickness", "degrees")
    _POINTS = ("center",)

    def __init__(self, center, radius, start_angle, end_angle, color=None, thickness=1, degrees=False, **common):
        self.center, self.radius, self.start_angle, self.end_angle = center, radius, start_angle, end_angle
        self.color, self.thickness, self.degrees = color, thickness, degrees
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_num(self.radius) and self.radius >= 0, "radius must be >= 0 (DIP)", "pass a DIP value")
        self._req(_num(self.start_angle) and _num(self.end_angle), "angles must be numbers", "pass radians or degrees=True")
        self._req(_num(self.thickness) and self.thickness >= 0, "thickness must be >= 0", "pass a DIP value")

    def points_window(self, n=64):
        """Counterclockwise from start_angle to end_angle; radius in DIP so the arc stays circular."""
        a0, a1 = self.start_angle, self.end_angle
        if self.degrees:
            a0, a1 = math.radians(a0), math.radians(a1)
        if a1 < a0:
            a1 += 2 * math.pi
        t = np.linspace(a0, a1, n)
        cx, cy = self._anchor_window()
        scale = getattr(self._system, "_arc_scale", None)       # polar: radius in r units
        radius = self.radius * scale() if scale is not None else self.radius
        return cx + radius * np.cos(t), cy + radius * np.sin(t)

    def _trace_points(self):
        X, Y = self.points_window()
        return {"center": self._anchor_window(), "start": (float(X[0]), float(Y[0])), "end": (float(X[-1]), float(Y[-1]))}


class Text(Object):
    _PARAMS = Object._PARAMS + ("text", "_position", "color", "size")
    _ALIAS = {"position": "_position"}
    _ANCHOR = "_position"
    _POINTS = ("_position",)

    def __init__(self, text, position=(0, 0), color=None, size=14, id=None, **common):
        self.text, self._position, self.color, self.size = text, position, color, size
        super().__init__(id=id, **common)

    def _validate_extra(self):
        self._req(_num(self.size) and self.size > 0, "size must be > 0 (DIP)", "pass e.g. size=14")
        object.__setattr__(self, "text", str(self.text))

    def _size(self):
        return text_size(self.text, self.size)


class Label(Object):
    _PARAMS = Object._PARAMS + ("text", "at", "offset", "color", "size")
    _ANCHOR = None
    _POINTS = ("at",)

    def __init__(self, text, at, offset=(0, 0), color=None, size=14, **common):
        self.text, self.at, self.offset, self.color, self.size = text, at, offset, color, size
        super().__init__(**common)

    def _validate_extra(self):
        self._req(_is_pair(self.offset), "offset must be a (dx, dy) tuple in DIP", "pass e.g. offset=(14, 14)")
        self._req(_num(self.size) and self.size > 0, "size must be > 0 (DIP)", "pass e.g. size=14")
        object.__setattr__(self, "text", str(self.text))

    def _anchor_window(self):
        x, y = self._to_window_point(self.at)
        return (x + self.offset[0], y + self.offset[1])

    def _size(self):
        return text_size(self.text, self.size)


class Box(Object):
    _PARAMS = Object._PARAMS + ("color", "thickness", "padding")
    _ANCHOR = None

    def __init__(self, child, color=None, thickness=1, padding=8, **common):
        if not isinstance(child, Object):
            fail("Box", "child must be a VektaView object", "pass e.g. vv.Text(...)")
        if child._consumed:
            fail("Box", "child is already inside another Box", "wrap each object only once")
        self.child, self.color, self.thickness, self.padding = child, color, thickness, padding
        super().__init__(**common)
        child._consumed = True

    def _validate_extra(self):
        self._req(_num(self.padding) and self.padding >= 0, "padding must be >= 0 (DIP)", "pass e.g. padding=8")
        self._req(_num(self.thickness) and self.thickness >= 0, "thickness must be >= 0", "pass a DIP value")

    def _placeable(self):
        return self.child._placeable()

    def _anchor_window(self):
        return self.child._anchor_window()

    def _clip_system(self):
        return self.child._clip_system()

    def _set_anchor_direct(self, pt):
        self.child._set_anchor_direct(pt)

    def _size(self):
        w, h = self.child._size()
        return (w + 2 * self.padding, h + 2 * self.padding)

    def remove(self):
        deps = [d for d in self.child._dependents() if d is not self]
        self._req(not deps, "cannot remove, other objects depend on its child: "
                  + ", ".join(d.id or d._name() for d in deps), "remove or re-point those objects first")
        self.window._unregister(self)
        self.window._unregister(self.child)


class Bezier(Object):
    """A quadratic (3 control points) or cubic (4 control points) Bezier curve.

    Bezier(points, color=None, thickness=1)

    The curve starts at the first control point and ends at the last; the inner points pull it towards them.
    Each control point is a tuple in the curve's coordinate system or another object (a live reference, so the
    curve follows a dragged dot). The curve is evaluated in data coordinates and then mapped to the screen,
    so it is clipped and transformed like a graph. Its anchor (for Label, Trace, ...) is the curve's midpoint.
    Trace(curve, point=...) can follow a control point (0, 1, 2, ...) or "start" / "end".
    """

    _PARAMS = Object._PARAMS + ("points", "color", "thickness")
    _ANCHOR = None
    _POINT_LISTS = ("points",)

    def __init__(self, points, color=None, thickness=1, **common):
        self.points, self.color, self.thickness = list(points), color, thickness
        super().__init__(**common)

    def _validate_extra(self):
        self._req(len(self.points) in (3, 4),
                  f"a Bezier needs 3 control points (quadratic) or 4 (cubic), got {len(self.points)}",
                  "pass e.g. points=[(0, 0), (2, 5), (5, 5), (7, 0)]")
        self._req(_num(self.thickness) and self.thickness >= 0, "thickness must be >= 0", "pass a DIP value")

    def _control_window(self):
        return [self._to_window_point(p) for p in self.points]

    def points_window(self, n=None):
        """The curve as (X, Y) arrays in window coordinates. n = number of samples (default: from the curve's length)."""
        ctrl = np.array([self._to_own(p) for p in self.points], float)
        if n is None:
            w = np.array(self._control_window(), float)
            length = float(np.hypot(*np.diff(w, axis=0).T).sum())
            n = int(min(max(length / 3.0, 24), 600))
        t = np.linspace(0.0, 1.0, n)[:, None]
        if len(ctrl) == 3:
            pts = (1 - t) ** 2 * ctrl[0] + 2 * (1 - t) * t * ctrl[1] + t ** 2 * ctrl[2]
        else:
            pts = (1 - t) ** 3 * ctrl[0] + 3 * (1 - t) ** 2 * t * ctrl[1] + 3 * (1 - t) * t ** 2 * ctrl[2] + t ** 3 * ctrl[3]
        return self._system.to_window_array(pts[:, 0], pts[:, 1])

    def _anchor_window(self):
        X, Y = self.points_window(33)
        return (float(X[16]), float(Y[16]))

    def _size(self):
        X, Y = self.points_window()
        return (float(np.nanmax(X) - np.nanmin(X)), float(np.nanmax(Y) - np.nanmin(Y)))

    def contains(self, x, y):
        X, Y = self.points_window()
        a, b = np.column_stack([X[:-1], Y[:-1]]), np.column_stack([X[1:], Y[1:]])
        ab = b - a
        denom = np.maximum((ab ** 2).sum(1), 1e-12)
        t = np.clip(((np.array([x, y]) - a) * ab).sum(1) / denom, 0, 1)
        d = np.hypot(*(a + t[:, None] * ab - np.array([x, y])).T)
        return bool(np.nanmin(d) <= max(self.thickness / 2, 1.0) + 4)

    def _trace_points(self):
        pts = {i: p for i, p in enumerate(self._control_window())}
        pts["start"], pts["end"] = pts[0], pts[len(self.points) - 1]
        return pts