import numpy as np
from .objects import Object, _num


class Trace(Object):
    """Polyline that records where `target` has been.

    delay=None : one point per frame in which the target moved (a smooth, high-resolution curve).
    delay=s    : one point every `s` seconds of animation-clock time, joined by straight segments.
    head=True  : also draw a live segment from the last recorded point to the target.
    The trace lives in the target's coordinate system (use .to_axes(...) to choose another).
    The path restarts when the clock is restarted (vv.restart()) or when target / delay change.

    The points are stored in one growing numpy array (amortised O(1) per new point), so a trace of 100,000
    points costs the painter an array view, not a conversion of 100,000 Python tuples every frame.
    """

    _PARAMS = Object._PARAMS + ("target", "color", "thickness", "delay", "head")
    _ANCHOR = None
    _POINTS = ("target",)

    def __init__(self, target, color=None, thickness=1, delay=None, head=False, **common):
        self.target, self.color, self.thickness, self.delay, self.head = target, color, thickness, delay, head
        self._buf, self._n = np.empty((256, 2)), 0                  # recorded points: _buf[:_n]
        self._slot, self._last_time, self._cfg = -1, 0.0, None
        super().__init__(**common)
        self._cfg = (id(target), delay)
        if isinstance(target, Object) and target._bound:      # live in the same coordinate system as the target
            self._system, self._bound = target._system, True

    def _validate_extra(self):
        self._req(isinstance(self.target, Object), "target must be a VektaView object",
                  "pass the object to follow, e.g. vv.Trace(ball)")
        self._req(self.delay is None or (_num(self.delay) and self.delay > 0),
                  f"delay must be None or a number of seconds > 0 (got {self.delay!r})",
                  "pass e.g. delay=0.5, or leave it out for a smooth curve")
        self._req(_num(self.thickness) and self.thickness >= 0, "thickness must be >= 0", "pass a DIP value")
        self._req(isinstance(self.head, bool), "head must be True or False", "pass head=True")

    def _changed(self):
        super()._changed()
        if (id(self.target), self.delay) != self._cfg:
            self.clear()

    @property
    def points(self):
        """The recorded path as a list of (x, y) in this object's coordinate system."""
        return [tuple(p) for p in self._buf[:self._n].tolist()]

    @property
    def points_array(self):
        """The recorded path as an (n, 2) array. A view of the internal buffer: do not modify it."""
        return self._buf[:self._n]

    def __len__(self):
        return self._n

    def clear(self):
        """Forget the recorded path and start again."""
        self._n, self._slot, self._cfg = 0, -1, (id(self.target), self.delay)
        self.window.dirty = True

    def extend(self, points):
        """Append many (x, y) points at once (for example a path computed with numpy)."""
        a = np.asarray(points, float).reshape(-1, 2)
        if len(a) == 0:
            return
        need = self._n + len(a)
        if need > len(self._buf):
            self._buf = np.resize(self._buf, (max(2 * len(self._buf), need), 2))
        self._buf[self._n:need] = a
        self._n = need
        self.window.dirty = True

    def _push(self, p):
        """Append one point unless it equals the last one (a target at rest adds nothing)."""
        n = self._n
        if n and p[0] == self._buf[n - 1, 0] and p[1] == self._buf[n - 1, 1]:
            return
        if n == len(self._buf):
            self._buf = np.resize(self._buf, (2 * n, 2))
        self._buf[n, 0], self._buf[n, 1] = p[0], p[1]
        self._n = n + 1
        self.window.dirty = True

    def to_axes(self, system):
        super().to_axes(system)
        self.clear()                       # recorded points are in the old system's units
        return self

    def _sample(self, t):
        """Called by the window after every update with the animation-clock time t (seconds)."""
        if t < self._last_time - 1e-12:    # the clock went backwards: vv.restart()
            self.clear()
        self._last_time = t
        if self.delay is None:
            self._push(self._to_own(self.target))
        else:
            slot = int(t / self.delay + 1e-9)
            if slot > self._slot:
                self._slot = slot
                self._push(self._to_own(self.target))

    def points_window(self):
        """Recorded points as (X, Y) arrays in window coordinates."""
        if not self._n:
            return np.empty(0), np.empty(0)
        a = self._buf[:self._n]
        return self._system.to_window_array(a[:, 0], a[:, 1])
