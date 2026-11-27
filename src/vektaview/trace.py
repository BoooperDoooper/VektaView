import numpy as np
from .objects import Object, _num


class Trace(Object):
    """Polyline that records where `target` has been.

    delay=None : one point per frame in which the target moved (a smooth, high-resolution curve).
    delay=s    : one point every `s` seconds of animation-clock time, joined by straight segments.
    head=True  : also draw a live segment from the last recorded point to the target.
    The trace lives in the target's coordinate system (use .to_axes(...) to choose another).
    The path restarts when the clock is restarted (vv.restart()) or when target / delay change.
    """

    _PARAMS = Object._PARAMS + ("target", "color", "thickness", "delay", "head")
    _ANCHOR = None
    _POINTS = ("target",)

    def __init__(self, target, color=None, thickness=1, delay=None, head=False, **common):
        self.target, self.color, self.thickness, self.delay, self.head = target, color, thickness, delay, head
        self._pts, self._slot, self._last_time, self._cfg = [], -1, 0.0, None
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
        return list(self._pts)

    def clear(self):
        """Forget the recorded path and start again."""
        self._pts, self._slot, self._cfg = [], -1, (id(self.target), self.delay)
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
            p = self._to_own(self.target)
            if not self._pts or p != self._pts[-1]:
                self._pts.append(p)
                self.window.dirty = True
        else:
            slot = int(t / self.delay + 1e-9)
            if slot > self._slot:
                self._slot = slot
                p = self._to_own(self.target)
                if not self._pts or p != self._pts[-1]:        # a target at rest adds nothing
                    self._pts.append(p)
                    self.window.dirty = True

    def points_window(self):
        """Recorded points as (X, Y) arrays in window coordinates."""
        if not self._pts:
            return np.empty(0), np.empty(0)
        a = np.asarray(self._pts, float)
        return self._system.to_window_array(a[:, 0], a[:, 1])