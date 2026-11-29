from ..core import _context
from ..core.errors import fail


class Clock:
    """Animation clock. Owns simulation-facing time, separate from real time."""

    def __init__(self):
        self.time = 0.0
        self.playing = True
        self.delay = 0.0

    def advance(self, dt):
        if not self.playing:
            return
        if self.delay > 0:
            used = min(self.delay, dt)
            self.delay -= used
            dt -= used
        if self.delay <= 0:
            self.time += dt


class FrameHandler:
    def __init__(self, fn, fps, view=None):
        self.fn, self.fps, self.acc, self.view = fn, float(fps), 0.0, view


class ChangeHandler:
    def __init__(self, fn, widgets, debounce, on_release):
        self.fn, self.widgets = fn, widgets
        self.debounce, self.on_release = debounce, on_release
        self.due, self.running = None, False

    def call(self):
        if self.running:
            return
        self.running, self.due = True, None
        try:
            self.fn()
        finally:
            self.running = False


def on_change(*widgets, debounce=0, on_release=False):
    from .widgets import Widget
    window = _context.current("on_change")
    if not widgets or not all(isinstance(w, Widget) for w in widgets):
        fail("on_change", "arguments must be widgets", "pass sliders, inputs, checkboxes, ...")
    if debounce < 0:
        fail("on_change", "debounce must be >= 0", "pass a number of seconds")

    def decorator(fn):
        window._change_handlers.append(ChangeHandler(fn, widgets, debounce, on_release))
        return fn
    return decorator


def every_frame(fps=60, view=None):
    """Call the decorated function `fps` times per second with the animation time in seconds.

    view=None   the function belongs to the window: it always runs and receives the window clock's time.
    view=axes   the function belongs to the view that shows this coordinate system (or to a View object). While that
                view is hidden, and window.views.animation_policy is "pause_hidden" (the default), the function does
                not run, and the time it receives stands still too, so the animation resumes exactly where it stopped
                when the view is shown again. With "continue_hidden" it keeps running with the window clock's time.
    """
    from .viewmanager import View
    window = _context.current("every_frame")
    if not isinstance(fps, (int, float)) or fps <= 0:
        fail("every_frame", f"fps must be positive (got {fps!r})", "pass e.g. fps=60")
    if view is not None and not (getattr(view, "_is_system", False) or isinstance(view, View)):
        fail("every_frame", f"view must be a coordinate system or a View (got {view!r})",
             "pass the Axes the function animates, e.g. @vv.every_frame(fps=60, view=axes)")

    def decorator(fn):
        window._frame_handlers.append(FrameHandler(fn, fps, view))
        return fn
    return decorator


def run(start_delay=1.0):
    _context.current("run").run(start_delay)


def play():
    w = _context.current("play")
    w.clock.playing = True
    w.dirty = True


def pause():
    w = _context.current("pause")
    w.clock.playing = False
    w.dirty = True


def restart():
    w = _context.current("restart")
    w.clock.time, w.clock.delay = 0.0, 0.0
    w._force_frame = True
    w.dirty = True


def step(n=1):
    w = _context.current("step")
    if not w.clock.playing:
        fps = w._frame_handlers[0].fps if w._frame_handlers else 60.0
        w.clock.time += n / fps
        w._force_frame = True
        w.dirty = True


def save_image(path):
    _context.current("save_image").save_image(path)