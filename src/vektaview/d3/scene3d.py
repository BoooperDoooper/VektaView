"""Scene3D: a 3D scene shown inside the window, as a view next to (or instead of) 2D axes.

    scene = vv.Scene3D(title="Orbit")
    axes = vv.Axes3D(x_range=(-5, 5, 1), y_range=(-5, 5, 1), z_range=(0, 6, 1))     # a visible coordinate system
    ball = vv.Sphere3D(position=(1, 2, 3), radius=0.5, color="cyan").to_axes(axes)  # 3D objects (see objects3d.py)
    scene.mesh(vertices, faces, color=(214, 164, 90))              # or raw triangles, flat Lambert shading
    scene.lines(a, b, color=(235, 235, 235), width=1.5)            # raw segments a[i] -> b[i]
    scene.points(positions, color=(0, 220, 220), radius=2.0)       # raw discs a few pixels wide
    scene.camera.orbit(0.1, 0.0)                                   # or drag with the mouse

It is a coordinate system like Axes, so it can be a view: with two or more systems in the window, Scene3D and Axes share
the tab strip, the one-large-view default and the animation policy (@vv.every_frame(fps=60, view=scene)).

Mouse (inside the scene)
  left button, drag     orbit the camera around its target
  middle button, drag   pan: the scene follows the cursor
  wheel                 zoom
  While the mouse moves the camera, big point sets are drawn thinned out (see Scene3D.interactive_points); the full picture is back
  0.2 s after the mouse stops.
  "Reset" in the bottom-right corner restores the first camera. Like the "Recenter" pill of a 2D grid it is only there while the camera
  is away from its first position, and it goes again when the camera is back.

What it does not do yet: transparency, shadows, text in 3D other than the numbers of an Axes3D.
2D objects cannot be placed in a Scene3D (it has no 2D to_window / to_data).
"""
import math
import time

import numpy as np

from .camera3d import Camera3D
from ..core.colors import parse_color
from ..core.errors import fail
from ..d2.objects import Object, _num
from .render3d import Renderer3D
from ..d2.systems import CARD_EDGE, CARD_PAD, TITLE_SIZE, _text_wh

ORBIT_PER_DIP = 0.008                                           # radians of camera rotation per DIP of mouse travel
SETTLE = 0.2                                                  # seconds of a still mouse after which the full picture is drawn again
THIN_ABOVE = 5000                                              # only point sets with more points than this are ever thinned
BUTTONS = (("reset", "Reset", 92.0),)
BUTTON_H, BUTTON_GAP, BUTTON_MARGIN = 26.0, 6.0, 10.0         # the size of a 2D grid's "Recenter" pill and its distance from the corner


def _same(a, b):
    """Equal camera states: numbers to within rounding error, everything else exactly."""
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return a == b


def _thin(P, color, radius, k):
    """Every k-th point of a point set, with its colour and radius if they are given per point (a single colour or radius stays)."""
    c, r = np.asarray(color), np.asarray(radius)
    return P[::k], (c[::k] if c.ndim == 2 else color), (r[::k] if r.ndim == 1 and len(r) == len(P) else radius)


def not_2d(who):
    """The error for a 2D object bound to a 3D coordinate system (raised from a property so that hasattr() in the 2D
    Object.to_axes check reports it, instead of the vague 'not a coordinate system')."""
    fail(who, "a 2D object cannot be associated with a 3D coordinate system",
         "use a 3D object here (Sphere3D, Box3D, Line((x, y, z), ...), Dot((x, y, z))), or a 2D Axes for this one")


def _points(a, name, who):
    try:
        p = np.ascontiguousarray(a, dtype=np.float64)
    except (TypeError, ValueError):
        p = None
    if p is None or p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        fail(who, f"{name} must be an array of shape (N, 3) with finite numbers", "pass e.g. np.zeros((100, 3)) or a list of (x, y, z)")
    return p


def _color(c, n, who):
    a = np.asarray(c, dtype=np.float64)
    ok = (a.shape == (3,) or a.shape == (n, 3)) and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 255
    if not ok:
        fail(who, f"color must be one (r, g, b) or an array of shape ({n}, 3), values 0..255 (got shape {a.shape})", "pass e.g. color=(255, 200, 0)")
    return a


class _Item:
    """What a Scene3D draws. Changing any attribute marks the scene as changed (it is redrawn on the next frame)."""
    _fields = ()

    def __init__(self, scene):
        object.__setattr__(self, "_scene", scene)
        object.__setattr__(self, "_version", 0)
        object.__setattr__(self, "visible", True)

    def __setattr__(self, name, value):
        if name not in self._fields + ("visible",):
            fail(type(self).__name__, f"unknown or read-only parameter {name!r}", f"settable: {', '.join(self._fields + ('visible',))}")
        old = self.__dict__.get(name)
        object.__setattr__(self, name, value)
        try:
            self._check()
        except Exception:
            object.__setattr__(self, name, old)
            raise
        self.touch()

    def set(self, **kwargs):
        old = {k: self.__dict__.get(k) for k in kwargs}
        for k, v in kwargs.items():
            if k not in self._fields + ("visible",):
                fail(type(self).__name__, f"unknown or read-only parameter {k!r}", f"settable: {', '.join(self._fields + ('visible',))}")
            object.__setattr__(self, k, v)
        try:
            self._check()
        except Exception:
            for k, v in old.items():
                object.__setattr__(self, k, v)
            raise
        self.touch()
        return self

    def touch(self):
        """Call after changing an array in place."""
        object.__setattr__(self, "_version", self._version + 1)
        self._scene._touch()

    def remove(self):
        self._scene._items.remove(self)
        self._scene._touch()

    def _check(self):
        pass


class Points3D(_Item):
    _fields = ("positions", "color", "radius", "opacity")

    def __init__(self, scene, positions, color=(0, 220, 220), radius=2.0, opacity=1.0):
        super().__init__(scene)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "opacity", opacity)
        self._check()

    def _check(self):
        p = _points(self.positions, "positions", "Points3D")
        object.__setattr__(self, "positions", p)
        object.__setattr__(self, "color", _color(self.color, len(p), "Points3D"))
        r = np.asarray(self.radius, dtype=np.float64)
        if not (r.ndim == 0 or r.shape == (len(p),)) or not np.isfinite(r).all() or (r < 0).any():
            fail("Points3D", "radius must be one number >= 0 or one per point", "pass e.g. radius=2")
        if not (_num(self.opacity) and 0 <= self.opacity <= 1):
            fail("Points3D", "opacity must be between 0 and 1", "pass e.g. opacity=0.5")


class Lines3D(_Item):
    _fields = ("a", "b", "color", "width", "opacity")

    def __init__(self, scene, a, b, color=(235, 235, 235), width=1.5, opacity=1.0):
        super().__init__(scene)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "opacity", opacity)
        self._check()

    def _check(self):
        a, b = _points(self.a, "a", "Lines3D"), _points(self.b, "b", "Lines3D")
        if a.shape != b.shape:
            fail("Lines3D", f"a and b must have the same shape (got {a.shape} and {b.shape})", "one end point per segment")
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "color", _color(self.color, len(a), "Lines3D"))
        if not (_num(self.width) and self.width >= 0):
            fail("Lines3D", "width must be >= 0 (pixels)", "pass e.g. width=1.5")
        if not (_num(self.opacity) and 0 <= self.opacity <= 1):
            fail("Lines3D", "opacity must be between 0 and 1", "pass e.g. opacity=0.5")


class Mesh3D(_Item):
    _fields = ("vertices", "faces", "color", "ambient", "cull_back")

    def __init__(self, scene, vertices, faces, color=(180, 190, 210), ambient=0.3, cull_back=False):
        super().__init__(scene)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "ambient", ambient)
        object.__setattr__(self, "cull_back", cull_back)
        self._check()

    def _check(self):
        v = _points(self.vertices, "vertices", "Mesh3D")
        try:
            f = np.ascontiguousarray(self.faces, dtype=np.int64)
        except (TypeError, ValueError):
            f = None
        if f is None or f.ndim != 2 or f.shape[1] != 3:
            fail("Mesh3D", "faces must be an array of shape (F, 3) of vertex indices", "pass e.g. [[0, 1, 2], [0, 2, 3]]")
        if len(f) and (f.min() < 0 or f.max() >= len(v)):
            fail("Mesh3D", "a face refers to a vertex that does not exist", f"indices must be in 0..{len(v) - 1}")
        object.__setattr__(self, "vertices", v)
        object.__setattr__(self, "faces", f)
        object.__setattr__(self, "color", _color(self.color, len(f), "Mesh3D"))
        if not (_num(self.ambient) and 0 <= self.ambient <= 1):
            fail("Mesh3D", "ambient must be between 0 and 1", "pass e.g. ambient=0.3")
        if not isinstance(self.cull_back, bool):
            fail("Mesh3D", "cull_back must be True or False", "pass cull_back=True to hide back faces")


class Scene3D(Object):
    _is_system = True
    _ANCHOR = None
    _COLORS = ()
    _PARAMS = Object._PARAMS + ("title", "background", "supersample")
    aspect = None
    pannable = False

    def __init__(self, title=None, camera=None, background=None, supersample=1, interactive_points=100_000, **common):
        self.title, self.background, self.supersample = title, background, supersample
        self._lod_until, self._was_thin, self._interactive_points = 0.0, False, None
        self.interactive_points = interactive_points
        self._camera = None
        self.camera = camera if camera is not None else Camera3D()
        self._auto_camera = camera is None                      # an Axes3D may frame the scene for the default camera only
        self._home = self._camera_state()
        self._items, self._axes, self._objects, self._version = [], [], [], 0
        self._rect = self._cell = None
        self._hover_button = None
        self._renderer, self._frame, self._frames, self.render_ms = None, None, 0, 0.0
        super().__init__(**common)
        self.window._last_scene = self                           # an Axes3D / 3D object that is not told its scene goes here

    @property
    def to_window(self):
        not_2d("to_axes")

    def _validate_extra(self):
        self._req(self.title is None or isinstance(self.title, str), "title must be a string or None", "pass e.g. title='Orbit'")
        if self.background is not None:
            parse_color(self.background, "Scene3D")
        self._req(self.supersample in (1, 2, 3), f"supersample must be 1, 2 or 3 (got {self.supersample!r})",
                  "2 means 2 x 2 samples per pixel: smoother triangle edges, four times the drawing work")

    # ---- what is in the scene ----------------------------------------------------------------------------
    def points(self, positions, color=(0, 220, 220), radius=2.0, opacity=1.0):
        return self._add(Points3D(self, positions, color, radius, opacity))

    def lines(self, a, b, color=(235, 235, 235), width=1.5, opacity=1.0):
        return self._add(Lines3D(self, a, b, color, width, opacity))

    def mesh(self, vertices, faces, color=(180, 190, 210), ambient=0.3, cull_back=False):
        return self._add(Mesh3D(self, vertices, faces, color, ambient, cull_back))

    def _add(self, item):
        self._items.append(item)
        self._touch()
        return item

    @property
    def objects(self):
        """The 3D objects (Sphere3D, Line, ...) placed in this scene, in creation order."""
        return list(self._objects)

    def _add_object(self, obj):
        self._objects.append(obj)
        self._touch()

    def _remove_object(self, obj):
        self._objects.remove(obj)
        self._touch()

    def _touch(self):
        self._version += 1
        self.window.dirty = True

    def _axes_changed(self):
        """An Axes3D was added, removed or edited: while the camera is still the default one, frame all the axes."""
        self._touch()
        if self._auto_camera and self._axes:
            lo = np.min([ax.box()[0] for ax in self._axes], axis=0)
            hi = np.max([ax.box()[1] for ax in self._axes], axis=0)
            self._fit_camera(lo, hi)

    def _fit_camera(self, lo, hi):
        """Keep the viewing direction, aim at the middle of the box and back off until its bounding sphere fits."""
        c = self.camera
        centre, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
        direction = c.position - c.target
        direction = direction / np.linalg.norm(direction)
        distance = 1.12 * radius / math.sin(math.radians(min(c.fov, 90.0)) / 2)
        c.target = centre
        c.position = centre + direction * distance
        self._home = self._camera_state()

    # ---- the camera -------------------------------------------------------------------------------------------
    @property
    def camera(self):
        return self._camera

    @camera.setter
    def camera(self, value):
        if not isinstance(value, Camera3D):
            fail("Scene3D", f"camera must be a Camera3D (got {value!r})", "pass vv.Camera3D(position=..., target=...)")
        if self._camera is not None:
            self._camera.__dict__.pop("_on_change", None)
            self._auto_camera = False                            # the program chose a camera: do not move it any more
        self._camera = value
        value.__dict__["_on_change"] = self._camera_changed
        if "window" in self.__dict__:
            self.window.dirty = True

    def _camera_changed(self):
        if "window" in self.__dict__:
            self.window.dirty = True

    # ---- thinning big point sets while the mouse moves the camera ----------------------------------------------------------
    # Drawing a million points takes about 0.1 s, too slow to follow the mouse. While the mouse (left or middle button, or the wheel)
    # moves the camera, the point sets with more than THIN_ABOVE points are drawn thinned out to about `interactive_points` points in all:
    # every k-th point, the same ones in every frame so that nothing shimmers. SETTLE seconds after the last movement the whole picture
    # is drawn again. A camera moved by the program is never thinned, nor is a picture saved with window.save_image().
    @property
    def interactive_points(self):
        """How many points of the big point sets are drawn while the mouse moves the camera; None draws all of them always."""
        return self._interactive_points

    @interactive_points.setter
    def interactive_points(self, value):
        if value is not None and not (_num(value) and value >= 1):
            fail("Scene3D", f"interactive_points must be None or a number >= 1 (got {value!r})",
                 "pass e.g. interactive_points=100000, or None to draw every point always")
        self._interactive_points = None if value is None else int(value)
        if "_frame" in self.__dict__:
            self._frame = None

    def _interact(self):
        """The mouse is moving the camera (called by orbit_drag, pan_drag and wheel)."""
        if self._interactive_points is not None:
            self._lod_until = time.perf_counter() + SETTLE

    def _lod_now(self):
        return self._interactive_points is not None and time.perf_counter() < self._lod_until

    def _sample(self, _time):
        """Called by the window on every tick: once the mouse has been still for SETTLE seconds, draw the full picture again."""
        if self._was_thin and not self._lod_now():
            self._was_thin = False
            self.window.dirty = True

    def _stride(self, sizes):
        """k such that every k-th point of the big sets adds up to about interactive_points."""
        big = sum(n for n in sizes if n > THIN_ABOVE)
        return max(1, math.ceil(big / self._interactive_points)) if big else 1

    def _camera_state(self):
        c = self.camera
        return (tuple(c.position.tolist()), tuple(c.target.tolist()), tuple(c.up.tolist()), c.fov, c.projection, c.ortho_height, c.near, c.far)

    def reset_view(self):
        """Back to the camera the scene was created with (or, if an Axes3D framed it, the framed one)."""
        pos, tgt, up, fov, proj, oh, near, far = self._home
        auto = self._auto_camera
        self.camera = Camera3D(pos, tgt, up, fov, proj, oh, near, far)
        self._auto_camera = auto

    def orbit_drag(self, dx, dy):
        """The mouse moved by (dx, dy) DIP (dy > 0 = up) with the left button down: the scene follows the cursor."""
        self._interact()
        self.camera.orbit(-dx * ORBIT_PER_DIP, -dy * ORBIT_PER_DIP)

    def pan_drag(self, dx, dy):
        """The same movement with the middle button down: the scene slides with the cursor."""
        self._interact()
        self.camera.pan(dx, dy, max(self.rect[3] - self.rect[1], 1.0))

    def wheel(self, notches):
        """Wheel up (positive) zooms in."""
        self._interact()
        self.camera.zoom(0.9 ** notches)

    # ---- placement (the same interface as Axes: the window and the views call these) ------------------------------
    def _insets(self):
        top = 8 + _text_wh(self.title, TITLE_SIZE, True)[1] if self.title else 0.0
        return (0.0, top, 0.0, 0.0)

    def _margins(self, base=None):
        left, top, right, bottom = self._insets()
        m = CARD_PAD + CARD_EDGE
        return left + m, right + m, top + m, bottom + m

    def _place_in_cell(self, cell):
        L, B, R, T = cell
        left, top, right, bottom = self._insets()
        x0, y0, x1, y1 = L + left + CARD_PAD, B + bottom + CARD_PAD, R - right - CARD_PAD, T - top - CARD_PAD
        self._cell, self._rect = (L, B, R, T), (x0, y0, max(x1, x0 + 1), max(y1, y0 + 1))

    @property
    def rect(self):
        self.window._ensure_layout()
        return self._rect

    def contains_window(self, x, y):
        L, B, R, T = self.rect
        return L <= x <= R and B <= y <= T

    # ---- the Reset button in the bottom-right corner -------------------------------------------------------------------
    # It works like the "Recenter" pill of a 2D grid: it exists only while the camera is away from its home, so it appears as soon as
    # the camera is moved (by the mouse or by the program) and is gone again once the camera is back.
    def _at_home(self):
        """Is the camera where it started (or where an Axes3D framed the scene)?"""
        return _same(self._camera_state(), self._home)

    def _button_rects(self):
        """{name: (left, bottom, right, top)} in window coordinates, laid out leftwards from the bottom-right corner of the scene.
        Empty while the camera is at its home, or when the scene is too small to hold the buttons."""
        rect = self.rect
        if rect is None or self._at_home():
            return {}
        L, B, R, T = rect
        wanted = sum(w for _name, _label, w in BUTTONS) + BUTTON_GAP * (len(BUTTONS) - 1)
        if R - L < wanted + 40 or T - B < BUTTON_H + 40:
            return {}
        out, right = {}, R - BUTTON_MARGIN
        for name, _label, w in reversed(BUTTONS):
            out[name] = (right - w, B + BUTTON_MARGIN, right, B + BUTTON_MARGIN + BUTTON_H)
            right -= w + BUTTON_GAP
        return out

    def button_at(self, x, y):
        for name, (l, b, r, t) in self._button_rects().items():
            if l <= x <= r and b <= y <= t:
                return name
        return None

    def press_button(self, name):
        if name == "reset":
            self._hover_button = None                         # the button is about to disappear
            self.reset_view()

    # ---- drawing ---------------------------------------------------------------------------------------------------
    def label_specs(self):
        """[(text, world point, "tick" or "axis", colour or None)] of every visible Axes3D: the painter writes them on top
        of the picture, at the pixels where the camera sees those points."""
        return [spec for ax in self._axes if ax.visible for spec in ax.label_specs()]

    def render_frame(self, width, height, background, foreground=(235, 235, 235)):
        """The picture of the scene at this size, (key, BGRA image). It is drawn again only when something changed."""
        lod = self._lod_now()                                      # big point sets are thinned while the mouse moves the camera
        sig = (width, height, tuple(background), tuple(foreground), self.supersample, lod, self._camera_state(),
               tuple((id(i), i._version, i.visible) for i in self._items), tuple((id(a), a._version, a.visible) for a in self._axes),
               tuple((id(o), o._sig(), o.visible) for o in self._objects))
        if self._frame is not None and self._frame[0] == sig:
            return self._frame[1], self._frame[2]
        t0 = time.perf_counter()
        r = self._renderer
        if r is None or (r.width, r.height, r.supersample) != (width, height, self.supersample):
            r = self._renderer = Renderer3D(width, height, self.supersample)
        r.begin(background)
        cam = self.camera
        parts = [ax.build(background, foreground) for ax in self._axes if ax.visible]
        shapes = [p for o in self._objects if o.visible for p in o.parts(background, foreground)]   # ("mesh" | "lines" | "points", ...)
        for p in parts:                                                # surfaces first: lines and points are hidden behind them
            for verts, faces, color, ambient in p["meshes"]:
                r.draw_mesh(cam, verts, faces, color, ambient, None, False)
        for it in self._items:
            if isinstance(it, Mesh3D) and it.visible:
                r.draw_mesh(cam, it.vertices, it.faces, it.color, it.ambient, None, it.cull_back)
        for kind, *args in shapes:
            if kind == "mesh":
                r.draw_mesh(cam, args[0], args[1], args[2], args[3], None, False)
        for p in parts:                                                # the axes' lines under the program's own lines
            for a, b, color, line_width, opacity in p["lines"]:
                r.draw_lines(cam, a, b, color, line_width, opacity)
        for it in self._items:
            if isinstance(it, Lines3D) and it.visible:
                r.draw_lines(cam, it.a, it.b, it.color, it.width, it.opacity)
        for kind, *args in shapes:
            if kind == "lines":
                r.draw_lines(cam, args[0], args[1], args[2], args[3], args[4])
        sets = [(it.positions, it.color, it.radius, it.opacity) for it in self._items if isinstance(it, Points3D) and it.visible]
        sets += [tuple(args[:4]) for kind, *args in shapes if kind == "points"]
        k = self._stride([len(s[0]) for s in sets]) if lod else 1
        for P, color, radius, opacity in sets:
            if k > 1 and len(P) > THIN_ABOVE:
                P, color, radius = _thin(P, color, radius, k)
            r.draw_points(cam, P, color, radius, opacity)
        self._was_thin = lod
        self._frames += 1
        img = r.image()
        self.render_ms = (time.perf_counter() - t0) * 1000
        self._frame = (sig, (id(self), self._frames), img)
        return self._frame[1], img
