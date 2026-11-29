from ..core import _context
from ..core.errors import fail
from ..d2.objects import _num


class Widget:
    """A variable that also appears in the window. Subclasses own their value and their mouse logic.

    Mouse coordinates are window coordinates (DIP, origin at centre, +y up), like Widget.rect
    = (left, bottom, width, height).
    """

    HEIGHT = 40.0
    WIDTH = 216.0
    focusable = False

    def __init__(self, label=""):
        self.window = _context.current(type(self).__name__)
        self.section = self.window._current_section        # the control-panel card this widget belongs to
        self.label = label
        self._placement = {}
        self.rect = None
        self.hover = False
        self.pressed = False
        self.window._add_widget(self)

    def _name(self):
        return type(self).__name__

    def _req(self, cond, problem, fix):
        if not cond:
            fail(self._name(), problem, fix)

    # ---- placement -------------------------------------------------------------------
    def _place(self, side, d):
        self._req(_num(d), "distance must be a number", "pass a DIP distance such as 20")
        self._placement[side] = float(d)
        self.window._layout_dirty = True
        return self

    def to_left(self, d): return self._place("left", d)
    def to_right(self, d): return self._place("right", d)
    def to_top(self, d): return self._place("top", d)
    def to_bottom(self, d): return self._place("bottom", d)

    def _changed(self, released=True):
        self.window._widget_changed(self, released)

    # ---- interaction (called by Window) ------------------------------------------------
    def contains(self, x, y):
        r = self.rect
        return r is not None and r[0] <= x <= r[0] + r[2] and r[1] <= y <= r[1] + r[3]

    def mouse_down(self, x, y):
        """Return True to capture the mouse until the button is released."""
        return False

    def mouse_move(self, x, y):
        pass

    def mouse_up(self, x, y):
        pass

    def key(self, code):
        pass

    def blur(self):
        pass

    def leave(self):
        """The mouse left this widget."""
        self.hover = False


class Slider(Widget):
    HEIGHT = 52.0
    PAD = 10.0

    def __init__(self, label, min, max, value=None, step=1):
        super().__init__(label)
        self._req(_num(min) and _num(max) and min < max, "min must be less than max", "pass e.g. Slider('v', 0, 10)")
        self._req(_num(step) and step > 0, "step must be > 0", "pass e.g. step=1")
        self.min, self.max, self.step = float(min), float(max), float(step)
        self._value = self._snap(self.min if value is None else value)

    def _snap(self, v):
        self._req(_num(v), "value must be a number", "pass a number")
        v = min(max(float(v), self.min), self.max)
        return min(self.min + round((v - self.min) / self.step) * self.step, self.max)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        self.set_from_ui(v, released=True)

    def set_from_ui(self, v, released=True):
        new = self._snap(v)
        if new != self._value:
            self._value = new
            self._changed(released)

    @property
    def fraction(self):
        return (self._value - self.min) / (self.max - self.min)

    def track(self):
        """(x_start, x_end, y) of the slider track in window coordinates."""
        l, b, w, h = self.rect
        return l + self.PAD, l + w - self.PAD, b + 16

    def _from_x(self, x):
        x0, x1, _ = self.track()
        return self.min + min(max((x - x0) / (x1 - x0), 0.0), 1.0) * (self.max - self.min)

    def mouse_down(self, x, y):
        self.pressed = True
        self.set_from_ui(self._from_x(x), released=False)
        return True

    def mouse_move(self, x, y):
        if self.pressed:
            self.set_from_ui(self._from_x(x), released=False)

    def mouse_up(self, x, y):
        if not self.pressed:
            return
        self.pressed = False
        new = self._snap(self._from_x(x))
        if new != self._value:
            self.set_from_ui(new, released=True)
        else:
            self.window._widget_released(self)


class Input(Widget):
    HEIGHT = 52.0
    focusable = True

    def __init__(self, label, value, type=float):
        super().__init__(label)
        self._req(type in (float, int, str), "type must be float, int or str", "pass type=float")
        self.type, self._value = type, value
        self.text = str(value)
        self.focused = False

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        self.commit(str(v))

    def commit(self, text):
        """Convert text; invalid text is rejected and the previous value kept. Returns success."""
        try:
            new = self.type(text)
        except ValueError:
            self.text = str(self._value)
            self.window.dirty = True
            return False
        self.text = text
        self.window.dirty = True
        if new != self._value:
            self._value = new
            self._changed()
        return True

    def mouse_down(self, x, y):
        self.focused = True
        return False

    def blur(self):
        if self.focused:
            self.focused = False
            self.commit(self.text)

    def key(self, code):
        if code == 8:                       # backspace
            self.text = self.text[:-1]
        elif code == 13:                    # enter: commit, keep focus
            self.commit(self.text)
        elif code == 27:                    # escape: revert
            self.text = str(self._value)
        elif code >= 32:
            self.text += chr(code)
        self.window.dirty = True


class Button(Widget):
    def __init__(self, label, on_click=None):
        super().__init__(label)
        self._req(on_click is None or callable(on_click), "on_click must be callable", "pass e.g. lambda: ...")
        self.on_click = on_click

    def click(self):
        if self.on_click:
            self.on_click()

    def mouse_down(self, x, y):
        self.pressed = True
        return True

    def mouse_up(self, x, y):
        was, self.pressed = self.pressed, False
        if was and self.contains(x, y):
            self.click()


class Checkbox(Widget):
    HEIGHT = 32.0

    def __init__(self, label, value=False):
        super().__init__(label)
        self._value = bool(value)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        if bool(v) != self._value:
            self._value = bool(v)
            self._changed()

    def toggle(self):
        self.value = not self._value

    def mouse_down(self, x, y):
        self.pressed = True
        return True

    def mouse_up(self, x, y):
        was, self.pressed = self.pressed, False
        if was and self.contains(x, y):
            self.toggle()


class Dropdown(Widget):
    HEIGHT = 52.0
    BOX_H = 30.0
    ROW_H = 26.0

    def __init__(self, label, options, value=None):
        super().__init__(label)
        opts = dict(options) if isinstance(options, dict) else {o: o for o in options}
        self._req(len(opts) > 0, "options is empty", "pass a list or a {name: value} dict")
        self.options, self._is_dict = opts, isinstance(options, dict)
        self.key = next(iter(opts)) if value is None else value
        self._req(self.key in opts, f"unknown option {value!r}", f"choose one of {list(opts)}")
        self.open, self.hover_row = False, None

    @property
    def value(self):
        return self.options[self.key]

    def select(self, key):
        self._req(key in self.options, f"unknown option {key!r}", f"choose one of {list(self.options)}")
        if key != self.key:
            self.key = key
            self._changed()

    def box_rect(self):
        l, b, w, h = self.rect
        return l, b, w, self.BOX_H

    def popup_rect(self):
        l, b, w, _ = self.rect
        n = len(self.options)
        return l, b - n * self.ROW_H, w, n * self.ROW_H

    def _in(self, rect, x, y):
        return rect[0] <= x <= rect[0] + rect[2] and rect[1] <= y <= rect[1] + rect[3]

    def contains(self, x, y):
        if self.rect is None:
            return False
        return self._in(self.box_rect(), x, y) or (self.open and self._in(self.popup_rect(), x, y))

    def _row_at(self, x, y):
        l, b, w, h = self.popup_rect()
        if not self._in((l, b, w, h), x, y):
            return None
        return min(int((b + h - y) // self.ROW_H), len(self.options) - 1)

    def close(self):
        self.open, self.hover_row = False, None
        if self.window._open_dd is self:
            self.window._open_dd = None
        self.window.dirty = True

    def mouse_down(self, x, y):
        if self.open:
            row = self._row_at(x, y)
            if row is not None:
                self.select(list(self.options)[row])
            self.close()
        else:
            self.open = True
            self.window._open_dd = self
            self.window.dirty = True
        return False

    def mouse_move(self, x, y):
        row = self._row_at(x, y) if self.open else None
        if row != self.hover_row:
            self.hover_row = row
            self.window.dirty = True

    def blur(self):
        self.close()

    def leave(self):
        self.hover, self.hover_row = False, None


class Readout(Widget):
    HEIGHT = 44.0

    def __init__(self, label, text=""):
        super().__init__(label)
        self._text = str(text)

    @property
    def text(self):
        return self._text

    @text.setter
    def text(self, v):
        self._text = str(v)
        self.window.dirty = True


class Playback(Widget):
    """Play / pause / step / restart buttons driving the window clock."""

    HEIGHT = 40.0
    NAMES = ("play", "pause", "step", "restart")
    BTN_W, GAP = 44.0, 8.0

    def __init__(self):
        super().__init__("playback")
        self.hover_btn = None

    def buttons(self):
        """[(name, (left, bottom, width, height))] in window coordinates."""
        l, b, w, h = self.rect
        return [(n, (l + i * (self.BTN_W + self.GAP), b + 4, self.BTN_W, h - 8)) for i, n in enumerate(self.NAMES)]

    def _button_at(self, x, y):
        for name, (l, b, w, h) in self.buttons():
            if l <= x <= l + w and b <= y <= b + h:
                return name
        return None

    def contains(self, x, y):
        return self.rect is not None and self._button_at(x, y) is not None

    def leave(self):
        self.hover, self.hover_btn = False, None

    def play(self):
        from .behavior import play
        play()

    def pause(self):
        from .behavior import pause
        pause()

    def step(self, n=1):
        from .behavior import step
        step(n)

    def restart(self):
        from .behavior import restart
        restart()

    def mouse_down(self, x, y):
        self.pressed = self._button_at(x, y)
        return True

    def mouse_move(self, x, y):
        name = self._button_at(x, y)
        if name != self.hover_btn:
            self.hover_btn = name
            self.window.dirty = True

    def mouse_up(self, x, y):
        name, self.pressed = self.pressed, False
        if name and name == self._button_at(x, y):
            getattr(self, name)()