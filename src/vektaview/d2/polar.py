"""PolarAxes: a polar coordinate system, a sibling of Axes with the same interface.

A point is (r, theta). Objects bound with .to_axes(polar) use these coordinates, so Dot((3, pi / 4)) sits on the
ring r = 3 at 45 degrees. Lines, Arrows and Vectors stay straight on screen; a Vector's magnitude is measured in
r units and its angle from the theta = 0 direction. An Arc has its radius in r units and follows the rings.
"""
import math
from fractions import Fraction
import numpy as np
from ..core.errors import fail
from .objects import Object, _num
from .systems import Axes, TICK_SIZE, TITLE_SIZE, _fmt, _text_wh


def _nice_step(span, target):
    raw = span / target
    mag = 10.0 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw * (1 - 1e-9))


class PolarAxes(Axes):
    """Polar plot area and coordinate system (r, theta).

    PolarAxes(r_range, theta_step=None, degrees=False, title=None, r_label=None, r_unit=None,
              grid=True, axis=True, outline=False, color=None, show_ticks=True)

    r_range      [0, r_max] or [0, r_max, r_step]: the outer radius, and the spacing of the rings.
    theta_step   spacing of the spokes, in the angle unit (default pi / 6, or 30 with degrees=True). Spokes run from
                 0 up to (not including) a full turn, and are labelled as multiples of pi (or in degrees).
    degrees      angles of points on these axes are in degrees instead of radians.
    axis         the horizontal and vertical axis lines through the pole.
    show_ticks   ring values along the theta = 0 spoke and angle labels near the rim.

    The plot is always a circle: the area you give it (.to_left(...) etc.) is shrunk to a centred square.
    """

    dimension = 2
    _PARAMS = Object._PARAMS + ("r_range", "theta_step", "degrees", "title", "r_label", "r_unit", "grid", "axis",
                                "outline", "color", "show_ticks")
    # fixed properties the shared Axes machinery (layout, clipping) reads
    aspect, legend, x_scale, y_scale = None, None, "linear", "linear"
    x_label = y_label = x_unit = y_unit = None
    axis_position, arrow_tips = "origin", False

    def __init__(self, r_range, theta_step=None, degrees=False, title=None, r_label=None, r_unit=None,
                 grid=True, axis=True, outline=False, color=None, show_ticks=True, **common):
        self.r_range, self.degrees, self.title = r_range, degrees, title
        self.theta_step = theta_step if theta_step is not None else (30.0 if degrees is True else math.pi / 6)
        self.r_label, self.r_unit = r_label, r_unit
        self.grid, self.axis, self.outline, self.color, self.show_ticks = grid, axis, outline, color, show_ticks
        self._rect = None
        Object.__init__(self, **common)

    def _validate_extra(self):
        r = self.r_range
        self._req(isinstance(r, (list, tuple)) and len(r) in (2, 3) and all(_num(v) for v in r),
                  "r_range must be [0, r_max] or [0, r_max, step]", "pass e.g. r_range=[0, 4] or [0, 4, 1]")
        self._req(r[0] == 0, "r_range must start at 0 (rings around a hole are not supported yet)", "pass e.g. [0, 4]")
        self._req(r[1] > 0 and (len(r) == 2 or r[2] > 0), f"r_range needs max > 0 and step > 0 (got {list(r)})",
                  "fix the range")
        for name in ("degrees", "grid", "axis", "outline", "show_ticks"):
            self._req(isinstance(getattr(self, name), bool), f"{name} must be True or False", f"pass {name}=True/False")
        full = 360.0 if self.degrees else 2 * math.pi
        self._req(_num(self.theta_step) and 0 < self.theta_step <= full,
                  f"theta_step must be in (0, {full:g}] (got {self.theta_step!r})",
                  "pass e.g. theta_step=math.pi / 6, or 30 with degrees=True")

    # ---- the shared coordinate-system interface -----------------------------------------------
    @property
    def r_max(self):
        return float(self.r_range[1])

    @property
    def x_range(self):                      # the Cartesian bounding box, for the machinery shared with Axes
        return [-self.r_max, self.r_max, self.r_max]

    y_range = x_range

    @property
    def rect(self):
        """(left, bottom, right, top) of the circle's bounding square, window coordinates (DIP)."""
        self.window._ensure_layout()
        L, B, R, T = self._rect
        s = max(min(R - L, T - B), 1.0)
        cx, cy = (L + R) / 2, (B + T) / 2
        return (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)

    def _insets(self):
        """Room needed outside the circle's square: the title above it and half the last ring value on the right."""
        top = 8 + _text_wh(self.title, TITLE_SIZE, True)[1] if self.title else 0.0
        right = _text_wh(_fmt(self.r_max), TICK_SIZE)[0] / 2 if self.show_ticks else 0.0
        return (0.0, top, right, 0.0)

    def _px_per_r(self):
        L, B, R, T = self.rect
        return (R - L) / 2 / self.r_max

    def _to_rad(self, theta):
        theta = np.asarray(theta, float)
        return np.radians(theta) if self.degrees else theta

    def to_window_array(self, r, theta):
        L, B, R, T = self.rect
        s = (R - L) / 2 / self.r_max
        a, r = self._to_rad(theta), np.asarray(r, float)
        return (L + R) / 2 + s * r * np.cos(a), (B + T) / 2 + s * r * np.sin(a)

    def to_window(self, point):
        X, Y = self.to_window_array(point[0], point[1])
        return (float(X), float(Y))

    def to_data(self, point):
        L, B, R, T = self.rect
        s = (R - L) / 2 / self.r_max
        dx, dy = point[0] - (L + R) / 2, point[1] - (B + T) / 2
        theta = math.atan2(dy, dx) % (2 * math.pi)
        return (math.hypot(dx, dy) / s, math.degrees(theta) if self.degrees else theta)

    def contains_window(self, x, y):
        L, B, R, T = self.rect
        return L <= x <= R and B <= y <= T

    # ---- how straight and curved objects behave here -------------------------------------------
    def _vector_tip(self, start_window, magnitude, angle):
        """A Vector stays straight on screen: magnitude in r units, angle (radians) from the theta = 0 direction."""
        s = self._px_per_r()
        return (start_window[0] + magnitude * s * math.cos(angle), start_window[1] + magnitude * s * math.sin(angle))

    def _arc_scale(self):
        """An Arc's radius is in r units: DIP per r unit."""
        return self._px_per_r()

    # ---- ticks ---------------------------------------------------------------------------------
    def r_step(self):
        r = self.r_range
        return float(r[2]) if len(r) == 3 else _nice_step(self.r_max, 5)

    def r_ticks(self):
        """Ring radii: r_step, 2 r_step, ... up to r_max."""
        step = self.r_step()
        n = int(math.floor(self.r_max / step + 1e-9))
        return step * np.arange(1, n + 1)

    def theta_ticks(self):
        """Spoke angles in the axes' angle unit: 0, step, 2 step, ... below a full turn."""
        full = 360.0 if self.degrees else 2 * math.pi
        n = int(math.floor(full / self.theta_step + 1e-9))
        ticks = self.theta_step * np.arange(0, n + 1)
        return ticks[ticks < full - 1e-9 * full]

    def theta_label(self, value):
        """'0', 'pi/6', '2pi/3', ... in radians (as multiples of pi), or '30deg' in degrees."""
        if self.degrees:
            return f"{value:g}\u00b0"
        if abs(value) < 1e-12:
            return "0"
        frac = Fraction(value / math.pi).limit_denominator(24)
        if abs(float(frac) - value / math.pi) > 1e-9:
            return f"{value:.3g}"
        n, d = frac.numerator, frac.denominator
        top = "\u03c0" if n == 1 else f"{n}\u03c0"
        return top if d == 1 else f"{top}/{d}"

    # ---- Cartesian-only helpers do not apply ------------------------------------------------------
    def graph(self, *a, **k):
        fail("PolarAxes", "graph() is not available on polar axes yet", "draw curves with vv.Bezier or vv.Trace for now")

    plot = graph
