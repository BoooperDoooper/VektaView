import math
import numpy as np
from ..core import _text
from .functions import Graph, Plot
from .objects import Object, _num, _order, _is_pair

TICK_LEN, TICK_SIZE, LABEL_SIZE, TITLE_SIZE = 5, 12, 14, 16     # tick mark length and text sizes (DIP), shared with the painter
CARD_PAD, CARD_EDGE = 14.0, 12.0                                  # card padding around a plot; gap between a card and the window edge


def _fmt(v):
    return f"{v:.10g}"


def _text_wh(text, size, bold=False, rotate=False):
    w, h = _text.measure(text, size, bold)
    return (h, w) if rotate else (w, h)


class Axes(Object):
    """Plot area with ticks and labels; also a coordinate system (data units).

    Axes(x_range, y_range, title=None, x_label=None, y_label=None, x_unit=None, y_unit=None, x_scale="linear",
         y_scale="linear", aspect=None, grid=False, outline=False, legend=None, color=None, show_ticks=True,
         axis=True, axis_position="origin", arrow_tips=None)

    x_range, y_range  [min, max, step] or just [min, max] (a round step is chosen for you).
    axis              draw the two axis lines (with tick marks while show_ticks is on).
    axis_position     "origin" (default): the axes cross at (0, 0) like a textbook graph; an axis whose zero is outside the
                      range sits on the nearest edge of the plot. "edge": the axes stay on the bottom and left edges.
    arrow_tips        arrow heads on the positive ends of the axes; None = on for "origin", off for "edge".
    outline           a thin border around the plot area (independent of the axes).
    show_ticks        tick marks and numbers; the numbers sit beside the axes, not in the corner.
    """

    _PARAMS = Object._PARAMS + ("x_range", "y_range", "title", "x_label", "y_label", "x_unit", "y_unit",
                                "x_scale", "y_scale", "aspect", "grid", "outline", "legend", "color", "show_ticks",
                                "axis", "axis_position", "arrow_tips")
    _ANCHOR = None
    _is_system = True

    def __init__(self, x_range, y_range, title=None, x_label=None, y_label=None, x_unit=None, y_unit=None,
                 x_scale="linear", y_scale="linear", aspect=None, grid=False, outline=False,
                 legend=None, color=None, show_ticks=True, axis=True, axis_position="origin", arrow_tips=None, **common):
        self.axis, self.axis_position, self.arrow_tips = axis, axis_position, arrow_tips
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
            self._req(isinstance(r, (list, tuple)) and len(r) in (2, 3) and all(_num(v) for v in r),
                      f"{name} must be [min, max, step] or [min, max]", "pass e.g. [0, 10, 1] or [0, 10]")
            self._req(r[0] < r[1] and (len(r) == 2 or r[2] > 0), f"{name} needs min < max and step > 0 (got {list(r)})", "fix the range")
        self._req(self.x_scale in ("linear", "log") and self.y_scale in ("linear", "log"),
                  "scale must be 'linear' or 'log'", "use x_scale='linear' or 'log'")
        self._req(self.aspect in (None, "equal"), "aspect must be None or 'equal'", "use aspect='equal'")
        self._req(isinstance(self.axis, bool), "axis must be True or False", "pass axis=False to hide the axis lines")
        self._req(isinstance(self.outline, bool), "outline must be True or False", "pass outline=True for a border")
        self._req(self.axis_position in ("origin", "edge"), f"unknown axis_position {self.axis_position!r}",
                  "use 'origin' (axes cross at 0) or 'edge' (axes on the bottom and left edges)")
        self._req(self.arrow_tips in (None, True, False), "arrow_tips must be None, True or False", "pass arrow_tips=True")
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

    def _step(self, axis):
        """Tick spacing: the given step, or (for a [min, max] range) a round 1/2/5 x 10^k giving 5 to 10 ticks."""
        r = self.x_range if axis == 0 else self.y_range
        if len(r) == 3:
            return float(r[2])
        span = float(r[1]) - float(r[0])
        if self._scale(axis) == "log":
            return 1.0 if span <= 8 else float(math.ceil(span / 8))
        raw = span / 10.0
        mag = 10.0 ** math.floor(math.log10(raw))
        return next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw * (1 - 1e-9))

    def ticks(self, axis):
        lo, hi = self._range(axis)
        step = self._step(axis)
        r = self.x_range if axis == 0 else self.y_range
        if len(r) == 3:
            vals = lo + step * np.arange(int(math.floor((hi - lo) / step + 1e-9)) + 1)    # counted from the range start
        else:
            k0, k1 = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)             # multiples of the step
            vals = step * np.arange(k0, k1 + 1)
        return 10.0 ** vals if self._scale(axis) == "log" else vals

    # ---- where the axis lines sit ---------------------------------------------------------
    def _axis_cross(self):
        """Data point where the two axis lines meet: the origin, moved to the nearest edge of the range if it lies outside."""
        out = []
        for axis in (0, 1):
            lo, hi = self._limits(axis)
            edge = self.axis_position == "edge" or self._scale(axis) == "log"
            out.append(lo if edge else min(max(0.0, lo), hi))
        return tuple(out)

    def _crosses_inside(self, axis):
        """True if zero lies strictly inside the range of this axis, so the other axis line passes through the plot there."""
        lo, hi = self._limits(axis)
        return self.axis_position == "origin" and self._scale(axis) == "linear" and lo < 0 < hi

    def _arrow_tips_on(self):
        return self.arrow_tips if self.arrow_tips is not None else self.axis_position == "origin"

    _cell = None            # the card rectangle a layout gave this system (None: placed by the window's own margins)

    def _place_in_cell(self, cell):
        """Fit the plot rectangle inside a card given by a layout. The cell IS the card: the plot gets what is left
        after the insets (numbers, names, title) and the padding. With aspect="equal" the plot is centred in that room."""
        L, B, R, T = cell
        left, top, right, bottom = self._insets()
        x0, y0, x1, y1 = L + left + CARD_PAD, B + bottom + CARD_PAD, R - right - CARD_PAD, T - top - CARD_PAD
        x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
        if self.aspect == "equal":
            s = min((x1 - x0) / self._span(0), (y1 - y0) / self._span(1))
            w, h, cx, cy = s * self._span(0), s * self._span(1), (x0 + x1) / 2, (y0 + y1) / 2
            x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        self._cell, self._rect = (L, B, R, T), (x0, y0, x1, y1)

    def _insets(self):
        """Room (left, top, right, bottom), in DIP, that this system needs OUTSIDE its plot rectangle for tick numbers,
        axis names and the title. It is the single source of truth: the card behind the plot, and the default margins
        the window leaves around it, are both computed from it. The result is cached until something it depends on changes.
        """
        key = (self.show_ticks, self.axis_position, self.title, self.x_label, self.x_unit, self.y_label, self.y_unit,
               self.x_scale, self.y_scale, tuple(self.ticks(0)) if self.show_ticks else None,
               tuple(self.ticks(1)) if self.show_ticks else None, self._axis_cross())
        cached = self.__dict__.get("_inset_cache")
        if cached is not None and cached[0] == key:
            return cached[1]
        left = top = right = bottom = 0.0
        if self.show_ticks:
            xs = [_fmt(v) for v in self.ticks(0)]
            ys = [_fmt(v) for v in self.ticks(1)]
            tick_w = max((_text_wh(t, TICK_SIZE)[0] for t in ys), default=0)
            tick_h = max((_text_wh(t, TICK_SIZE)[1] for t in xs), default=0)
            cx, cy = self._axis_cross()
            if cx <= self._limits(0)[0]:                        # the y axis sits on the left edge: its numbers are outside
                left = TICK_LEN + 4 + tick_w
            if cy <= self._limits(1)[0]:                        # the x axis sits on the bottom edge: its numbers are outside
                bottom = TICK_LEN + 3 + tick_h
            if xs:
                right = _text_wh(xs[-1], TICK_SIZE)[0] / 2      # the last number is centred on the right end
            top = tick_h / 2
            if self.axis_position == "edge":                    # axis names are outside the plot only in this mode
                xl, yl = _axis_name(self.x_label, self.x_unit), _axis_name(self.y_label, self.y_unit)
                if xl:
                    bottom += 6 + _text_wh(xl, LABEL_SIZE)[1]
                if yl:
                    left += 8 + _text_wh(yl, LABEL_SIZE, rotate=True)[0]
        if self.title:
            top = max(top, 8 + _text_wh(self.title, TITLE_SIZE, True)[1])
        result = (left, top, right, bottom)
        self.__dict__["_inset_cache"] = (key, result)
        return result

    def _margins(self, base=None):
        """Default distances (left, right, top, bottom) from the content area to the plot rectangle: the insets, the
        card padding and the gap between the card and the window edge. `base` is ignored (kept for the window's call)."""
        left, top, right, bottom = self._insets()
        m = CARD_PAD + CARD_EDGE
        return left + m, right + m, top + m, bottom + m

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


def _axis_name(label, unit):
    if label and unit:
        return f"{label} [{unit}]"
    return label or (f"[{unit}]" if unit else None)


class NumberPlane(Axes):
    """Grid-only coordinate system: no ticks, labels, units or legend."""

    _PARAMS = tuple(p for p in Axes._PARAMS
                    if p not in ("x_label", "y_label", "x_unit", "y_unit", "legend", "show_ticks"))

    def __init__(self, x_range, y_range, title=None, x_scale="linear", y_scale="linear",
                 aspect=None, grid=True, outline=False, color=None, axis=False, axis_position="origin",
                 arrow_tips=None, **common):
        super().__init__(x_range, y_range, title=title, x_scale=x_scale, y_scale=y_scale, aspect=aspect,
                         grid=grid, outline=outline, legend=None, color=color, show_ticks=False, axis=axis,
                         axis_position=axis_position, arrow_tips=arrow_tips, **common)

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

    _PARAMS = Object._PARAMS + ("title", "color", "spacing", "step", "center", "pannable", "axis", "arrow_tips")
    BUTTON_W, BUTTON_H, BUTTON_MARGIN = 92.0, 26.0, 10.0

    def __init__(self, spacing=40, step=1, center=(0, 0), title=None, color=None, pannable=True, axis=False,
                 arrow_tips=None, **common):
        self.spacing, self.step, self.center, self.pannable = spacing, step, center, pannable
        super().__init__(x_range=[-1, 1, 1], y_range=[-1, 1, 1], title=title, grid=True, outline=False,
                         legend=None, color=color, show_ticks=False, axis=axis, arrow_tips=arrow_tips, **common)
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