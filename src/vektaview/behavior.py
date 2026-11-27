from . import _context
from .errors import fail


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
    def __init__(self, fn, fps):
        self.fn, self.fps, self.acc = fn, float(fps), 0.0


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


def every_frame(fps=60):
    window = _context.current("every_frame")
    if not isinstance(fps, (int, float)) or fps <= 0:
        fail("every_frame", f"fps must be positive (got {fps!r})", "pass e.g. fps=60")

    def decorator(fn):
        window._frame_handlers.append(FrameHandler(fn, fps))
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