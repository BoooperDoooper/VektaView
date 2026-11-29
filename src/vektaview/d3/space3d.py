"""Space3D: a clean 3D workspace: the coordinates of an Axes3D, without the axes, numbers and letters.

    scene = vv.Scene3D()
    space = vv.Space3D()                                                 # a floor grid, 10 units each way from the origin, one unit apart
    ball = vv.Sphere3D(position=(1, 2, 3), radius=0.5, color="cyan").to_axes(space)
    vv.Space3D(grid="xz", extent=5, spacing=0.5)                         # a wall instead of the floor, smaller and finer
    vv.Space3D(grid=None)                                                # nothing drawn at all, the coordinates remain
    vv.Space3D(coordinates="cylindrical")                                # points are (r, theta, z); the floor is a polar grid
    vv.Space3D(coordinates="spherical", grid="sphere", angle_unit="degrees")

A Space3D IS an Axes3D (it converts coordinates with .to_world / .to_data, frames the default camera, takes 3D objects with
.to_axes(space), shares a scene with other axes), with three differences:
  * it draws nothing but its grid: no axes, no tick marks, no numbers, no letters;
  * it has no ranges. The space itself is unlimited: a point at (1000, 0, 0) is as valid as one at (1, 0, 0), nothing is clipped or
    refused. Only the DRAWN grid is finite (it has to be: it is lines on the screen), and that is what `extent` and `spacing` say:
      extent    how far the grid reaches from the origin, in world units: x, y and z from -extent to extent (cartesian), r from 0 to extent
                and z from -extent to extent (cylindrical), r from 0 to extent (spherical). Default 10.
      spacing   the distance between two grid lines (cartesian and z), or two circles (r). Default 1.
    The default camera is placed to see the whole grid, as for an Axes3D.
  * grid is "xy" by default, the conventional floor ("xz" and "yz" are walls). A cylindrical or spherical space also takes "polar"
    (the same as "xy") and a spherical one "sphere". None switches the grid off: hiding it never removes the coordinate system.

Settable afterwards: extent, spacing, grid, visible (as space.set(extent=5) or space.extent = 5). The coordinate system and the angle
unit are fixed at creation.
"""
import math

from .axes3d import Axes3D, RANGE_NAMES
from .curved3d import MAX_TICKS
from ..core.errors import fail
from ..d2.objects import _num

COORDINATES = ("cartesian", "cylindrical", "spherical")
ONLY_IN_AXES3D = RANGE_NAMES + ("axis", "show_ticks", "tick_labels", "labels", "arrow_tips", "ticks", "color", "thickness")


def _ranges(coordinates, extent, spacing):
    """The ranges of the Axes3D that draws a grid of this size."""
    if coordinates == "cartesian":
        r = (-extent, extent, spacing)
        return {"x_range": r, "y_range": r, "z_range": r}
    if coordinates == "cylindrical":
        return {"r_range": (0, extent, spacing), "z_range": (-extent, extent, spacing)}
    return {"r_range": (0, extent, spacing)}


def _check_size(extent, spacing):
    for name, value in (("extent", extent), ("spacing", spacing)):
        if not (_num(value) and math.isfinite(value) and value > 0):
            fail("Space3D", f"{name} must be a number > 0 (got {value!r})", f"pass e.g. {name}={10 if name == 'extent' else 1}")
    if spacing > extent:
        fail("Space3D", f"spacing ({spacing!r}) cannot be larger than extent ({extent!r})", "pass a smaller spacing, e.g. spacing=1")
    if 2 * extent / spacing > MAX_TICKS:
        fail("Space3D", f"extent={extent!r} with spacing={spacing!r} would draw more than {MAX_TICKS} grid lines each way", "use a larger spacing or a smaller extent")


class Space3D(Axes3D):
    def __init__(self, scene=None, coordinates="cartesian", grid="xy", extent=10, spacing=1, angle_unit="radians", **others):
        for name in others:
            self._unknown(name)
        if coordinates not in COORDINATES:
            fail("Space3D", f"coordinates must be 'cartesian', 'cylindrical' or 'spherical' (got {coordinates!r})", "pass e.g. coordinates='cylindrical'")
        _check_size(extent, spacing)
        self.__dict__.update(extent=float(extent), spacing=float(spacing))
        super().__init__(scene=scene, grid=grid, show_ticks=False, tick_labels=False, labels=None, axis=False, arrow_tips=False,
                         coordinates=coordinates, angle_unit=angle_unit, **_ranges(coordinates, extent, spacing))

    # ---- what can be changed ---------------------------------------------------------------------------------------------
    def _settable(self):
        return ("extent", "spacing", "grid", "visible")

    def _unknown(self, name):
        if name in ONLY_IN_AXES3D:
            fail("Space3D", f"a Space3D has no {name}: it draws only its grid and is not limited by ranges",
                 "use an Axes3D for ranges, axes, ticks and labels; a Space3D takes extent and spacing")
        super()._unknown(name)

    def set(self, **kwargs):
        d = self.__dict__
        for k in kwargs:
            if k not in self._settable():
                self._unknown(k)
        extent, spacing = kwargs.pop("extent", d["extent"]), kwargs.pop("spacing", d["spacing"])
        _check_size(extent, spacing)
        old = {k: d[k] for k in list(kwargs) + ["labels", "grid", "_system", "extent", "spacing"] + list(RANGE_NAMES)}
        d.update(kwargs)
        d.update(_ranges(self.coordinates, extent, spacing))
        d.update(extent=float(extent), spacing=float(spacing))
        try:
            self._check()
        except Exception:
            d.update(old)
            raise
        d["_version"] += 1
        d["_built"] = d["_labels_cache"] = None
        self._scene._axes_changed()
        return self
