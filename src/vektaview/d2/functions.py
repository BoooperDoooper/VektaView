import numpy as np
from ..core.errors import fail
from .objects import Object, _is_pair, _num


class ParametricFunction:
    """Curve described by a parameter: fn(t) -> (x, y). Never drawn by itself."""

    def __init__(self, fn):
        if not callable(fn):
            fail("ParametricFunction", "fn must be callable", "pass e.g. lambda t: (np.cos(t), np.sin(t))")
        self.fn = fn


class FunctionGraph:
    """y = f(x). Never drawn by itself."""

    def __init__(self, fn):
        if not callable(fn):
            fail("FunctionGraph", "fn must be callable", "pass e.g. lambda x: np.sin(x)")
        self.fn = fn


class Graph(Object):
    """Handle returned by <system>.graph(...)."""

    _PARAMS = Object._PARAMS + ("function", "range", "color", "thickness", "samples", "depends_on", "label")
    _ANCHOR = None

    def __init__(self, system, function, range=None, color=None, thickness=1, samples=300,
                 depends_on=None, label=None, id=None, **common):
        self.function, self.range, self.color, self.thickness = function, range, color, thickness
        self.samples, self.depends_on, self.label = samples, depends_on, label
        super().__init__(id=id, **common)
        self._system, self._bound = system, True

    def _validate_extra(self):
        from ..app.widgets import Widget
        self._req(isinstance(self.function, (ParametricFunction, FunctionGraph)),
                  "function must be a vv.FunctionGraph or vv.ParametricFunction",
                  "wrap your lambda, e.g. vv.FunctionGraph(lambda x: x**2)")
        self._req(isinstance(self.samples, int) and self.samples >= 2, "samples must be an integer >= 2", "pass e.g. samples=300")
        self._req(_num(self.thickness) and self.thickness >= 0, "thickness must be >= 0", "pass a DIP value")
        self._req(self.range is None or callable(self.range) or _is_pair(self.range),
                  "range must be [min, max] or a callable returning it", "pass e.g. range=[0, 10]")
        deps = self.depends_on or []
        self._req(all(isinstance(w, Widget) for w in deps), "depends_on must contain widgets", "pass e.g. depends_on=[slider]")

    def _range(self):
        r = self.range() if callable(self.range) else self.range
        if r is None:
            r = self._system._x_limits()
        self._req(_is_pair(r) and r[0] < r[1], f"range must satisfy min < max (got {r!r})", "check the range values")
        return float(r[0]), float(r[1])

    def points(self):
        """Evaluate and return (X, Y) arrays in window coordinates (DIP)."""
        lo, hi = self._range()
        t = np.linspace(lo, hi, self.samples)
        try:
            if isinstance(self.function, ParametricFunction):
                x, y = self.function.fn(t)
            else:
                x, y = t, self.function.fn(t)
            x = np.broadcast_to(np.asarray(x, float), t.shape)
            y = np.broadcast_to(np.asarray(y, float), t.shape)
        except Exception as e:
            fail("Graph", f"function failed ({type(e).__name__}: {e})", "check the function and its inputs")
        return self._system.to_window_array(x, y)


class Plot(Object):
    """Handle returned by <system>.plot(x, y, ...)."""

    _PARAMS = Object._PARAMS + ("x", "y", "color", "thickness", "marker", "label")
    _ANCHOR = None

    def __init__(self, system, x, y, color=None, thickness=1, marker=None, label=None, id=None, **common):
        self.x, self.y, self.color, self.thickness, self.marker, self.label = x, y, color, thickness, marker, label
        super().__init__(id=id, **common)
        self._system, self._bound = system, True

    def _validate_extra(self):
        try:
            x, y = np.asarray(self.x, float), np.asarray(self.y, float)
        except (TypeError, ValueError):
            fail("Plot", "x and y must be numeric sequences", "pass lists or numpy arrays")
        self._req(x.ndim == 1 and x.shape == y.shape, "x and y must be 1-D and of equal length", "check the array sizes")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        self._req(self.marker in (None, "dot", "cross", "square"), f"unknown marker {self.marker!r}",
                  "use None, 'dot', 'cross' or 'square'")
        self._req(_num(self.thickness) and self.thickness >= 0, "thickness must be >= 0 (0 = markers only)", "pass a DIP value")

    def points(self):
        return self._system.to_window_array(self.x, self.y)