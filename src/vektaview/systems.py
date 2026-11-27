import math
import numpy as np
from .functions import Graph, Plot
from .objects import Object, _num, _order, _is_pair


class Axes(Object):
    """Plot area with ticks and labels; also a coordinate system (data units)."""

    _PARAMS = Object._PARAMS + ("x_range", "y_range", "title", "x_label", "y_label", "x_unit", "y_unit",
                                "x_scale", "y_scale", "aspect", "grid", "outline", "legend", "color", "show_ticks")
    _ANCHOR = None
    _is_system = True

    def __init__(self, x_range, y_range, title=None, x_label=None, y_label=None, x_unit=None, y_unit=None,
                 x_scale="linear", y_scale="linear", aspect=None, grid=False, outline=False,
                 legend=None, color=None, show_ticks=True, **common):
        self.x_range, self.y_range, self.title = x_range, y_range, title
        self.x_label, self.y_label, self.x_unit, self.y_unit = x_label, y_label, x_unit, y_unit
        self.x_scale, self.y_scale, self.aspect, self.grid, self.outline = x_scale, y_scale, aspect, grid, outline
        self.legend, self.color, self.show_ticks = legend, color, show_ticks
        self._rect = None
        super().__init__(**common)

    def _placeable(self):
        return True

    def _validate_extra(self):
        for name in ("x_range", "y_range"):
            r = getattr(self, name)
            self._req(isinstance(r, (list, tuple)) and len(r) == 3 and all(_num(v) for v in r),
                      f"{name} must be [min, max, step]", "pass e.g. [0, 10, 1]")
            self._req(r[0] < r[1] and r[2] > 0, f"{name} needs min < max and step > 0 (got {list(r)})", "fix the range")
        self._req(self.x_scale in ("linear", "log") and self.y_scale in ("linear", "log"),
                  "scale must be 'linear' or 'log'", "use x_scale='linear' or 'log'")
        self._req(self.aspect in (None, "equal"), "aspect must be None or 'equal'", "use aspect='equal'")
        self._req(self.legend in (None, "upper right", "upper left", "lower right", "lower left"),
                  f"unknown legend corner {self.legend!r}", "use 'upper right', 'upper left', 'lower right' or 'lower left'")

    # ---- geometry ---------------------------------------------------------
    @property
    def rect(self):
        """(left, bottom, right, top) of the plot area, window coordinates (DIP)."""
        self.window._ensure_layout()
        return self._rect

    def _range(self, axis):
        r = self.x_range if axis == 0 else self.y_range
        return float(r[0]), float(r[1])

    def _scale(self, axis):
        return self.x_scale if axis == 0 else self.y_scale

    def _limits(self, axis):
        lo, hi = self._range(axis)
        return (10 ** lo, 10 ** hi) if self._scale(axis) == "log" else (lo, hi)

    def _x_limits(self):
        return self._limits(0)

    def _unit(self, val, axis):
        lo, hi = self._range(axis)
        val = np.asarray(val, float)
        if self._scale(axis) == "log":
            with np.errstate(divide="ignore", invalid="ignore"):
                return (np.log10(np.where(val > 0, val, np.nan)) - lo) / (hi - lo)
        return (val - lo) / (hi - lo)

    def _span(self, axis):
        lo, hi = self._range(axis)
        return hi - lo

    def to_window_array(self, x, y):
        L, B, R, T = self.rect
        return L + self._unit(x, 0) * (R - L), B + self._unit(y, 1) * (T - B)

    def to_window(self, point):
        X, Y = self.to_window_array(point[0], point[1])
        return (float(X), float(Y))

    def to_data(self, point):
        L, B, R, T = self.rect
        out = []
        for axis, u in ((0, (point[0] - L) / (R - L)), (1, (point[1] - B) / (T - B))):
            lo, hi = self._range(axis)
            v = lo + u * (hi - lo)
            out.append(float(10 ** v) if self._scale(axis) == "log" else float(v))
        return tuple(out)

    def ticks(self, axis):
        lo, hi = self._range(axis)
        step = (self.x_range if axis == 0 else self.y_range)[2]
        vals = lo + step * np.arange(int(math.floor((hi - lo) / step + 1e-9)) + 1)
        return 10.0 ** vals if self._scale(axis) == "log" else vals

    def contains_window(self, x, y):
        L, B, R, T = self.rect
        return L <= x <= R and B <= y <= T

    # ---- drawing helpers ------------------------------------------------------
    def graph(self, function, range=None, color=None, thickness=1, samples=300,
              depends_on=None, label=None, id=None):
        return Graph(self, function, range, color, thickness, samples, depends_on, label, id)

    def plot(self, x, y, color=None, thickness=1, marker=None, label=None, id=None):
        return Plot(self, x, y, color, thickness, marker, label, id)

    def draw(self, *objects):
        for o in objects:
            o.to_axes(self)
            o.visible = True
            object.__setattr__(o, "_order", next(_order))

    def legend_entries(self):
        return [(o.label, o.color) for o in self.window.draw_order()
                if isinstance(o, (Graph, Plot)) and o._system is self and o.label]


class NumberPlane(Axes):
    """Grid-only coordinate system: no ticks, labels, units or legend."""

    _PARAMS = tuple(p for p in Axes._PARAMS
                    if p not in ("x_label", "y_label", "x_unit", "y_unit", "legend", "show_ticks"))

    def __init__(self, x_range, y_range, title=None, x_scale="linear", y_scale="linear",
                 aspect=None, grid=True, outline=False, color=None, **common):
        super().__init__(x_range, y_range, title=title, x_scale=x_scale, y_scale=y_scale, aspect=aspect,
                         grid=grid, outline=outline, legend=None, color=color, show_ticks=False, **common)

class Grid(Axes):
    """An endless grid with its own rounded card. A coordinate system like Axes, but with no axes, ticks or labels.

    Grid(spacing=40, step=1, center=(0, 0), title=None, color=None, pannable=True)

    spacing   distance between neighbouring grid lines, in DIP
    step      data units per cell. With step=1, (2, 3) is two cells right and three cells up from the origin.
    center    the data point shown in the middle of the grid area. At (0, 0) two grid lines cross exactly there.
    pannable  click and drag on the grid moves the view; objects bound with .to_axes(grid) move with it.
              Everything is clipped to the grid area.

    Place and size it like Axes (.to_left(...), .to_right(...), .to_top(...), .to_bottom(...)).
    pan_by(dx, dy) / pan_to(center) / reset_view() move the view from code. `center` is also readable and settable.
    """

    _PARAMS = Object._PARAMS + ("title", "color", "spacing", "step", "center", "pannable")
    BUTTON_W, BUTTON_H, BUTTON_MARGIN = 92.0, 26.0, 10.0

    def __init__(self, spacing=40, step=1, center=(0, 0), title=None, color=None, pannable=True, **common):
        self.spacing, self.step, self.center, self.pannable = spacing, step, center, pannable
        super().__init__(x_range=[-1, 1, 1], y_range=[-1, 1, 1], title=title, grid=True, outline=False,
                         legend=None, color=color, show_ticks=False, **common)
        self._home = (float(self.center[0]), float(self.center[1]))
        self.hover_button = False                      # the mouse is over the "Recenter" button (set by the window)

    def _validate_extra(self):
        super()._validate_extra()
        self._req(_num(self.spacing) and self.spacing >= 4, f"spacing must be a number >= 4 DIP (got {self.spacing!r})",
                  "pass e.g. spacing=40")
        self._req(_num(self.step) and self.step > 0, f"step must be a number > 0 (got {self.step!r})", "pass e.g. step=1")
        self._req(_is_pair(self.center), f"center must be an (x, y) pair (got {self.center!r})", "pass e.g. center=(0, 0)")
        self._req(isinstance(self.pannable, bool), "pannable must be True or False", "pass pannable=False to lock the view")

    # ---- the visible window onto the plane -----------------------------------------------
    def _range(self, axis):
        """Visible data range along an axis: the grid area is `spacing` DIP per cell, centred on `center`."""
        L, B, R, T = self._rect if self._rect is not None else (-200.0, -200.0, 200.0, 200.0)
        half = ((R - L) if axis == 0 else (T - B)) / 2 / self.spacing * self.step
        c = float(self.center[axis])
        return c - half, c + half

    def ticks(self, axis):
        """Data values of the grid lines inside the visible area (multiples of step)."""
        lo, hi = self._range(axis)
        k0, k1 = math.ceil(lo / self.step - 1e-9), math.floor(hi / self.step + 1e-9)
        return self.step * np.arange(k0, k1 + 1, dtype=float)

    # ---- moving the view -----------------------------------------------------------------
    def pan_to(self, center):
        """Show the data point `center` in the middle of the grid area."""
        self.set(center=(float(center[0]), float(center[1])))
        return self

    def pan_by(self, dx, dy):
        """Move the view by (dx, dy) data units."""
        return self.pan_to((self.center[0] + dx, self.center[1] + dy))

    def reset_view(self):
        """Return to the center the grid was created with."""
        return self.pan_to(self._home)

    def _pan_drag(self, start_center, dx_dip, dy_dip):
        """Used by the window while the mouse drags: the plane follows the cursor (no layout pass needed)."""
        k = self.step / self.spacing
        object.__setattr__(self, "center", (start_center[0] - dx_dip * k, start_center[1] - dy_dip * k))
        self.window.dirty = True

    # ---- the "Recenter" button: appears in the corner only while the view is away from its home --------
    def _at_home(self):
        return abs(self.center[0] - self._home[0]) < 1e-9 and abs(self.center[1] - self._home[1]) < 1e-9

    def _button_rect(self):
        """Window rectangle (left, bottom, right, top) of the button, or None while it is hidden."""
        if not self.pannable or self._rect is None or self._at_home():
            return None
        L, B, R, T = self._rect
        if R - L < self.BUTTON_W + 40 or T - B < self.BUTTON_H + 40:        # the grid is too small to hold it
            return None
        m = self.BUTTON_MARGIN
        return (R - m - self.BUTTON_W, B + m, R - m, B + m + self.BUTTON_H)

    def _button_hit(self, x, y):
        r = self._button_rect()
        return r is not None and r[0] <= x <= r[2] and r[1] <= y <= r[3]