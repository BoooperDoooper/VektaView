"""Camera3D: where the scene is looked at from. Pure geometry: no window, no renderer, no PyQt.

    camera = scene.camera                                   # every Scene3D has one
    camera.set(position=(8, 8, 5), target=(0, 0, 1))        # where it is and what it looks at: animatable, validated, atomic
    camera.set(azimuth=40, elevation=25, distance=12, degrees=True)      # or: orbit position around the target, by its three numbers
    camera.set(projection="orthographic")                   # parallel projection: size does not change with distance
    camera.orbit(0.3, -0.1)    camera.pan(1, 0)    camera.zoom(1.5)       # what the mouse does (see below)
    camera.look_at((0, 0, 2))                               # turn to a point without moving
    camera.fit(lo, hi)                                      # move back until the box lo..hi is in view
    camera.reset()                                          # back to the camera as it was made (or after save_home())

The world is right handed with z up. The camera sits at `position`, looks at `target`; `up` (default +z) says which way is up on the
screen. From these the camera makes three perpendicular unit vectors: forward f (towards the target), right r = f x up (normalised)
and true up u = r x f. If the camera looks along `up` itself (straight down the z axis) `up` is useless; +y then takes its place.

Parameters (all of them can be given to Camera3D(...) and to .set(...), and read as attributes)
  position, target   three numbers each, in world units; they must differ
  up                 three numbers, not zero; default (0, 0, 1)
  fov                the vertical field of view of the perspective projection, in DEGREES, 1 to 170; default 45
  projection         "perspective" (default) or "orthographic"
  ortho_height       orthographic only: the world height of the picture. None (default) = the height a perspective camera of this fov
                     would show at the target: switching projection keeps the size of the picture and zooming works the same way.
  near, far          the nearest and farthest distance in front of the camera that is drawn, or None (default) for 1/100 and 100
                     times the distance to the target (automatic: they follow the camera when it moves)
  azimuth, elevation, distance     position written as spherical numbers around the target: the azimuth is the angle of the direction
                     to the camera in the xy plane, from +x towards +y, the elevation the angle above the xy plane (-90 to 90),
                     distance the distance from the target. Setting any of them moves the camera around the target. They are
                     radians unless the camera has degrees=True (given to Camera3D(...) or .set(...), remembered).
For a perspective camera the screen is a pyramid: a point at distance d in front of the camera is on the top edge when it is d tan(fov/2)
above the line of sight (a point twice as far has to be twice as high). For an orthographic camera it is a box of height `ortho_height`.

What the mouse does (the window calls these; they are also the way to animate a camera)
  orbit(yaw, pitch)  turn the camera around the target: yaw about `up`, pitch about the right vector; the elevation stops 1 degree
                     short of the poles so that the picture never flips. Distance and target do not change.
  pan(dx, dy, viewport_height)   the mouse moved by dx (right) and dy (up) DIP in a view viewport_height DIP high: camera and target slide
                     together so that the point under the cursor stays under it, whatever the projection.
  shift(dx, dy)      slide camera and target together along the right and up vectors by dx and dy WORLD units.
  zoom(factor)       the distance to the target is multiplied by factor: < 1 comes closer (Scene3D.wheel uses 0.9 ** notches), > 1 goes away.
                     Perspective and orthographic alike: the orthographic height follows the distance, unless you gave `ortho_height`,
                     which is then scaled too.
Geometry for the renderer
  view_matrix()          4 x 4, world -> camera (x right, y up, the camera looks along -z)
  projection_matrix(aspect)   4 x 4, camera -> clip space (OpenGL conventions: x, y, z in -w..w inside the view)
  params(width, height)   what Renderer3D needs for a picture of width x height pixels: {"pos", "basis" (rows: right, up, forward),
                     "ortho", "scale" (pixels per unit at distance 1, or per world unit if orthographic), "cx", "cy", "near"}
  project(points, width, height)   (N, 3) world points -> (px, py, depth, visible): pixels (y down, origin top left), the distance
                     along the line of sight, and whether the point is in front of the near plane (the renderer draws everything beyond it)
  to_screen(points, width, height)   the same, but `visible` also requires the point to be nearer than the far plane
  world_per_pixel(viewport_height)   world length of one pixel at the target
"""
import math

import numpy as np

from ..core.errors import fail

PARAMS = ("position", "target", "up", "fov", "projection", "ortho_height", "near", "far")
SPHERICAL = ("azimuth", "elevation", "distance")
POLE = math.radians(89.0)                                   # the largest elevation orbit() allows


def _vec(value, name, nonzero=False):
    try:
        v = np.array(value, dtype=np.float64)
    except (TypeError, ValueError):
        v = None
    if v is None or v.shape != (3,) or not np.isfinite(v).all() or (nonzero and not v.any()):
        fail("Camera3D", f"{name} must be three finite numbers{', not all zero' if nonzero else ''} (got {value!r})", f"pass e.g. {name}=(0, 0, 1)")
    return v


def _num(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(v)


class Camera3D:
    def __init__(self, position=(6.0, 6.0, 4.0), target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), fov=45.0, projection="perspective", ortho_height=None,
                 near=None, far=None, degrees=False, on_change=None):
        d = self.__dict__
        d["_ready"] = False
        d.update(position=position, target=target, up=up, fov=fov, projection=projection, ortho_height=ortho_height, near=near, far=far, degrees=degrees)
        d["_on_change"] = on_change                          # called after every change: the scene redraws
        self._check()
        d["_home"] = self._state()
        d["_ready"] = True

    # ---- validation and change -----------------------------------------------------------------------------------------------------
    def _check(self):
        d = self.__dict__
        d["position"], d["target"] = _vec(d["position"], "position"), _vec(d["target"], "target")
        d["up"] = _vec(d["up"], "up", nonzero=True)
        if np.linalg.norm(d["position"] - d["target"]) < 1e-9:
            fail("Camera3D", "position and target are the same point, so there is no direction to look in", "move the camera away from the target")
        if not (_num(d["fov"]) and 1.0 <= d["fov"] <= 170.0):
            fail("Camera3D", f"fov must be a number of degrees from 1 to 170 (got {d['fov']!r})", "pass e.g. fov=45")
        d["fov"] = float(d["fov"])
        if d["projection"] not in ("perspective", "orthographic"):
            fail("Camera3D", f"projection must be 'perspective' or 'orthographic' (got {d['projection']!r})", "pass e.g. projection='orthographic'")
        if d["ortho_height"] is not None and not (_num(d["ortho_height"]) and d["ortho_height"] > 0):
            fail("Camera3D", f"ortho_height must be None or a number > 0 (got {d['ortho_height']!r})", "pass e.g. ortho_height=10, or None to follow the distance")
        for name in ("near", "far"):
            if d[name] is not None and not (_num(d[name]) and d[name] > 0):
                fail("Camera3D", f"{name} must be None or a number > 0 (got {d[name]!r})", f"pass e.g. {name}=0.1, or None for automatic")
        if d["near"] is not None and d["far"] is not None and d["near"] >= d["far"]:
            fail("Camera3D", f"near must be smaller than far (got {d['near']!r}, {d['far']!r})", "pass e.g. near=0.1, far=500")
        if not isinstance(d["degrees"], bool):
            fail("Camera3D", f"degrees must be True or False (got {d['degrees']!r})", "pass degrees=True for angles in degrees")

    def _state(self):
        return {k: (self.__dict__[k].copy() if isinstance(self.__dict__[k], np.ndarray) else self.__dict__[k]) for k in PARAMS + ("degrees",)}

    def _restore(self, state):
        self.__dict__.update({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()})

    def set(self, degrees=None, **kwargs):
        """Change several things at once, all or nothing. The spherical numbers (azimuth, elevation, distance) may be given instead of the
        position, or one or two of them to change only those: set(azimuth=a) turns the camera around the target at the same height."""
        allowed = PARAMS + SPHERICAL
        for key in kwargs:
            if key not in allowed:
                fail("Camera3D", f"unknown or read-only parameter {key!r}", f"settable parameters: {', '.join(allowed)}, degrees")
        spherical = [k for k in SPHERICAL if k in kwargs]
        if spherical and "position" in kwargs:
            fail("Camera3D", "give the position or its spherical numbers (azimuth, elevation, distance), not both", "e.g. set(position=...) or set(azimuth=..., elevation=...)")
        before = self._state()
        try:
            if degrees is not None:
                self.__dict__["degrees"] = degrees
            for key, value in kwargs.items():
                if key not in SPHERICAL:
                    self.__dict__[key] = value
            self._check()                                                  # the target, up, ... must be valid before the position is derived
            if spherical:
                a, e, r = self.azimuth, self.elevation, self.distance
                k = math.pi / 180 if self.degrees else 1.0
                for key in spherical:
                    value = kwargs[key]
                    if not _num(value):
                        fail("Camera3D", f"{key} must be a number (got {value!r})", f"pass e.g. {key}=1")
                a, e, r = (kwargs.get("azimuth", a), kwargs.get("elevation", e), kwargs.get("distance", r))
                if not (_num(r) and r > 0):
                    fail("Camera3D", f"distance must be a number > 0 (got {r!r})", "pass e.g. distance=10")
                self._place(a * k, e * k, r)
                self._check()
        except Exception:
            self._restore(before)
            raise
        self._changed()
        return self

    def _place(self, azimuth, elevation, distance):
        """Put the camera on the sphere of radius `distance` around the target (angles in radians, around world +z whatever `up` is)."""
        if abs(elevation) > math.pi / 2 + 1e-12:
            fail("Camera3D", "elevation must lie between -90 and 90 degrees", "pass e.g. elevation=30 with degrees=True")
        direction = np.array([math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
        self.__dict__["position"] = self.target + distance * direction

    def _changed(self):
        callback = self.__dict__.get("_on_change")                      # the Scene3D sets and removes it directly in __dict__
        if callback is not None:
            callback()

    def __setattr__(self, name, value):
        if name in PARAMS + SPHERICAL + ("degrees",) and self.__dict__.get("_ready"):
            self.set(**{name: value})
        else:
            object.__setattr__(self, name, value)

    # ---- the three vectors, and position as spherical numbers ------------------------------------------------------------------------
    def basis(self):
        """(right, up, forward): three perpendicular unit vectors; the camera looks along forward."""
        f = self.target - self.position
        f = f / np.linalg.norm(f)
        up = self.up / np.linalg.norm(self.up)
        if abs(float(f @ up)) > 1 - 1e-9:                                  # looking along `up`: the picture would have no top
            up = np.array([0.0, 1.0, 0.0]) if abs(up[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        return r, np.cross(r, f), f

    @property
    def distance(self):
        return float(np.linalg.norm(self.position - self.target))

    def _angles(self):
        v = self.position - self.target
        return math.atan2(v[1], v[0]), math.asin(max(-1.0, min(1.0, v[2] / np.linalg.norm(v))))

    @property
    def azimuth(self):
        return self._angles()[0] * (180 / math.pi if self.degrees else 1.0)

    @property
    def elevation(self):
        return self._angles()[1] * (180 / math.pi if self.degrees else 1.0)

    def _planes(self):
        d = self.distance
        near = self.near if self.near is not None else 0.01 * d
        far = self.far if self.far is not None else 100.0 * d
        return near, far

    def visible_height(self):
        """The world height of the picture at the target (the height of the box, for an orthographic camera)."""
        if self.projection == "orthographic" and self.ortho_height is not None:
            return float(self.ortho_height)
        return 2.0 * self.distance * math.tan(math.radians(self.fov) / 2)

    def world_per_pixel(self, viewport_height):
        return self.visible_height() / float(viewport_height)

    # ---- moving ----------------------------------------------------------------------------------------------------------------------
    def look_at(self, point):
        """Turn to `point` without moving the camera."""
        return self.set(target=point)

    def orbit(self, yaw, pitch=0.0, degrees=None):
        """Turn around the target by `yaw` about the up axis and `pitch` about the right vector (positive pitch raises the camera)."""
        k = math.pi / 180 if (self.degrees if degrees is None else degrees) else 1.0
        yaw, pitch = yaw * k, pitch * k
        v = self.position - self.target
        up = self.up / np.linalg.norm(self.up)
        r, _u, _f = self.basis()
        c, s = math.cos(yaw), math.sin(yaw)
        v = v * c + np.cross(up, v) * s + up * (up @ v) * (1 - c)           # Rodrigues: v turned about `up`
        elevation = math.asin(max(-1.0, min(1.0, float(v @ up) / np.linalg.norm(v))))
        new = max(-POLE, min(POLE, elevation + pitch))                      # pitch changes the elevation, stopped short of the poles
        horizontal = v - up * (up @ v)
        horizontal = horizontal / np.linalg.norm(horizontal) if np.linalg.norm(horizontal) > 1e-12 else r
        v = np.linalg.norm(v) * (math.cos(new) * horizontal + math.sin(new) * up)
        return self.set(position=self.target + v)

    def shift(self, dx, dy):
        """Slide camera and target together by dx along right and dy along up, in world units."""
        r, u, _f = self.basis()
        move = dx * r + dy * u
        return self.set(position=self.position + move, target=self.target + move)

    def pan(self, dx, dy, viewport_height):
        """The mouse moved by dx (right) and dy (up) DIP in a view viewport_height DIP high: the scene follows the cursor."""
        s = self.world_per_pixel(viewport_height)
        return self.shift(-dx * s, -dy * s)

    def zoom(self, factor):
        """The distance to the target is multiplied by factor (< 1 comes closer), and an explicit orthographic height too."""
        if not (_num(factor) and factor > 0):
            fail("Camera3D", f"zoom factor must be a number > 0 (got {factor!r})", "pass e.g. zoom(0.9) to come closer")
        change = {"position": self.target + (self.position - self.target) * factor}
        if self.ortho_height is not None:
            change["ortho_height"] = self.ortho_height * factor
        return self.set(**change)

    def fit(self, lo, hi, aspect=1.0, margin=1.12):
        """Look at the middle of the box lo..hi from the present direction, far enough that all of it is in view (a sphere around the box
        is fitted, so the view may be turned afterwards without losing it). aspect = width / height of the picture."""
        lo, hi = _vec(lo, "lo"), _vec(hi, "hi")
        centre, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2 or 1.0
        direction = (self.position - self.target)
        direction = direction / np.linalg.norm(direction)
        half = math.tan(math.radians(self.fov) / 2) * min(1.0, aspect)
        if self.projection == "perspective":
            distance = margin * radius * math.sqrt(1 + half * half) / half                  # the sphere around the box just inside the pyramid
        elif self.ortho_height is None:
            distance = margin * radius / half                                              # the picture's height follows the distance: make it big enough
        else:
            distance = max(self.distance, 2 * radius * margin)                             # an explicit height: keep clear of the box instead...
        change = {"target": centre, "position": centre + direction * distance}
        if self.projection == "orthographic" and self.ortho_height is not None:
            change["ortho_height"] = 2 * radius * margin / min(1.0, aspect)                      # ...and make the picture big enough
        return self.set(**change)

    def save_home(self):
        self.__dict__["_home"] = self._state()

    def reset(self):
        """Back to the camera as it was made, or as it was at the last save_home()."""
        self._restore(self._home)
        self._changed()
        return self

    # ---- geometry for the renderer -------------------------------------------------------------------------------------------------------
    def view_matrix(self):
        r, u, f = self.basis()
        M = np.eye(4)
        M[0, :3], M[1, :3], M[2, :3] = r, u, -f
        M[:3, 3] = -M[:3, :3] @ self.position
        return M

    def projection_matrix(self, aspect):
        near, far = self._planes()
        P = np.zeros((4, 4))
        if self.projection == "perspective":
            t = 1.0 / math.tan(math.radians(self.fov) / 2)
            P[0, 0], P[1, 1] = t / aspect, t
            P[2, 2], P[2, 3], P[3, 2] = (far + near) / (near - far), 2 * far * near / (near - far), -1.0
        else:
            h = self.visible_height() / 2
            P[0, 0], P[1, 1] = 1.0 / (h * aspect), 1.0 / h
            P[2, 2], P[2, 3], P[3, 3] = -2.0 / (far - near), -(far + near) / (far - near), 1.0
        return P

    def to_screen(self, points, width, height):
        """World points (N, 3) -> (px, py, depth, in_front), each an (N,) array. Pixels run right and down from the top left corner of the
        picture; depth is the distance along the line of sight; in_front is True between the near and the far plane."""
        p = np.atleast_2d(np.asarray(points, dtype=np.float64))
        cam = (self.view_matrix() @ np.column_stack([p, np.ones(len(p))]).T).T[:, :3]
        depth = -cam[:, 2]
        near, far = self._planes()
        in_front = (depth >= near) & (depth <= far)
        clip = (self.projection_matrix(width / height) @ np.column_stack([cam, np.ones(len(p))]).T).T
        with np.errstate(divide="ignore", invalid="ignore"):
            ndc = clip[:, :3] / clip[:, 3:4]
        return (ndc[:, 0] + 1) / 2 * width, (1 - ndc[:, 1]) / 2 * height, depth, in_front

    def project(self, points, width, height):
        """World points (N, 3) -> (px, py, depth, visible): where a picture of width x height pixels shows them (the same pixels as
        Renderer3D, which draws everything in front of the near plane, however far)."""
        px, py, depth, _in_range = self.to_screen(points, width, height)
        return px, py, depth, depth >= self._planes()[0]

    def params(self, width, height):
        """What Renderer3D needs for a picture of width x height pixels (see the top of this file)."""
        right, up, forward = self.basis()
        ortho = self.projection == "orthographic"
        scale = height / self.visible_height() if ortho else (height / 2.0) / math.tan(math.radians(self.fov) / 2)
        return {"pos": self.position.copy(), "basis": np.ascontiguousarray([right, up, forward], dtype=np.float64), "ortho": ortho,
                "scale": float(scale), "cx": width / 2.0, "cy": height / 2.0, "near": float(self._planes()[0])}
