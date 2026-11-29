import time
import numpy as np
from ..core import _context
from .behavior import Clock
from ..core.canvas import CpuCanvas
from ..core.colors import THEMES, parse_color
from ..core.errors import fail
from ..d2.functions import Graph
from ..d2.objects import Object, _num, _order
from ..core._png import write_png
from ..paint.painter import Painter
from ._input import middle_down
from ..d3.scene3d import Scene3D
from .viewmanager import ViewManager


class FpsMeter:
    """Frames per second, averaged over `interval` seconds.

    Counts only frames in which the scene changed, so an idle window reads 0 fps.
    """

    def __init__(self, interval=0.5):
        self.interval = interval
        self.frames, self.elapsed, self.fps = 0, 0.0, 0.0

    def frame(self):
        self.frames += 1

    def advance(self, dt):
        """Add real time. Returns True when the number was refreshed."""
        self.elapsed += dt
        if self.elapsed < self.interval:
            return False
        self.fps = self.frames / self.elapsed
        self.frames, self.elapsed = 0, 0.0
        return True

    @property
    def text(self):
        return f"{self.fps:.0f} fps"


class Window:
    """Application window and default coordinate system (DIP, origin at center, +y up).

    Owns: the object list, the widget list, the clock and the registered behaviors.
    Does not own: native handles (created in run()) or pixels (CpuCanvas).
    """

    PANEL_W, PAD, MARGIN = 264.0, 12.0, 50.0
    PANEL_TOP_GAP = 6.0                           # DIP: with tabs, the control panel starts this far below the window's top margin
    WHEEL_STEP = 48.0                             # DIP the control panel scrolls per wheel notch
    MARGINS = (84.0, 36.0, 55.0, 76.0)            # default graph insets: left, right, top, bottom (room for labels + card)
    CARD_PAD, HEADER_H, WIDGET_GAP, CARD_GAP = 12.0, 44.0, 4.0, 12.0

    def __init__(self, title="VektaView", width=1600, height=900, theme="dark", background_color=None, panel="right", icon=None):
        def req(cond, problem, fix):
            if not cond:
                fail("Window", problem, fix)
        req(isinstance(title, str), "title must be a string", "pass e.g. title='My app'")
        req(_num(width) and width > 0 and _num(height) and height > 0, "width and height must be > 0", "pass sizes in DIP")
        req(theme in THEMES, f"unknown theme {theme!r}", "use 'light' or 'dark'")
        req(panel in ("right", "left", None), f"unknown panel {panel!r}", "use 'right', 'left' or None")
        if background_color is not None:
            parse_color(background_color, "Window")
        req(icon is None or isinstance(icon, str), "icon must be an image path or None", "pass e.g. icon='logo.png'")
        self.icon = icon
        self.title, self.width, self.height = title, float(width), float(height)
        self.theme, self.background_color, self.panel = theme, background_color, panel
        self.objects, self.widgets, self._ids = [], [], {}
        self._systems = []                            # the coordinate systems (Axes, Grid, Scene3D, ...), in creation order
        self._scene_drag = self._scene_btn = self._scene_pan = None   # a Scene3D being orbited / panned; one of its buttons pressed
        self._middle_probe = middle_down              # () -> is the middle mouse button down? (replaced by tests)
        self._last_scene = None                       # the Scene3D created last: where an Axes3D goes if it is not told
        self.clock = Clock()
        self._frame_handlers, self._change_handlers = [], []
        self._now, self._force_frame = 0.0, False
        self.dirty, self._layout_dirty, self.started = True, True, False
        self._content = None
        self._hovered, self._drag_state = None, None
        self._pan, self._pan_button, self._btn_hover = None, None, None     # Grid panning and its Recenter button
        self.fps_text, self._title_dirty = "", False
        self._fps, self._scene_changed = FpsMeter(), True
        self._hover_w, self._captured, self._focus, self._open_dd = None, None, None, None
        self.scale = 1.0              # device pixels per DIP; set by run() from the display scaling
        self._trace_state = {}        # per-Trace rasterisation state
        self._sections, self._current_section, self._cards = [], None, []     # control-panel cards (see sections.py)
        self._scroll, self._scroll_max = 0.0, 0.0     # control-panel scroll offset and its limit (DIP, 0 = top)
        self.views = ViewManager(self)               # tab strip + slots; stays empty (and unused) until views.add(...)
        _context.set_current(self)

    # ---- theme -------------------------------------------------------------------
    @property
    def background(self):
        return parse_color(self.background_color, "Window") if self.background_color else THEMES[self.theme]["background"]

    @property
    def foreground(self):
        return THEMES[self.theme]["foreground"]

    # ---- coordinate system (identity) ------------------------------------------
    def to_window(self, point):
        return (float(point[0]), float(point[1]))

    def to_data(self, point):
        return (float(point[0]), float(point[1]))

    def to_window_array(self, x, y):
        return np.asarray(x, float), np.asarray(y, float)

    def _x_limits(self):
        return (-self.width / 2, self.width / 2)

    def graph(self, function, range=None, color=None, thickness=1, samples=300, depends_on=None, label=None, id=None):
        return Graph(self, function, range, color, thickness, samples, depends_on, label, id)

    def draw(self, *objects):
        for o in objects:
            o.visible = True
            object.__setattr__(o, "_order", next(_order))

    # ---- registry ------------------------------------------------------------------
    def _register(self, obj):
        if obj.id is not None:
            if obj.id in self._ids:
                fail(obj._name(), f"id {obj.id!r} is already used", "ids must be unique within a window")
            self._ids[obj.id] = obj
        self.objects.append(obj)
        if obj._is_system:
            self._systems.append(obj)
        self._layout_dirty = self.dirty = True

    def _unregister(self, obj):
        if obj in self.objects:
            self.objects.remove(obj)
        if obj in self._systems:
            self._systems.remove(obj)
        if obj.id is not None:
            self._ids.pop(obj.id, None)
        self._layout_dirty = self.dirty = True

    def _add_section(self, section):
        self._sections.append(section)
        self._layout_dirty = self.dirty = True

    def _add_widget(self, w):
        self.widgets.append(w)
        if w.section is not None:
            w.section.widgets.append(w)
        self._layout_dirty = self.dirty = True

    def get(self, id):
        if id not in self._ids:
            fail("Window", f"no object with id {id!r}", "check the id passed at creation")
        return self._ids[id]

    def draw_order(self):
        hidden = self.views.hidden_ids()                      # systems that are only a tab right now (empty without views)
        vis = [o for o in self.objects if o.visible and not o._consumed and not (hidden and self._in_hidden(o, hidden))]
        return sorted(vis, key=lambda o: (o.z or 0, o._order))

    def _in_hidden(self, o, hidden):
        """Does this object belong to a view that is not shown? (its own system, or the one its points live in)"""
        system = o if o._is_system else o._system
        if system is self:
            system = o._clip_system()
        return system is not None and id(system) in hidden

    # ---- layout -----------------------------------------------------------------------
    def resize(self, width, height):
        self.width, self.height = float(width), float(height)
        self._layout_dirty = self.dirty = True

    def _ensure_layout(self):
        if not self._layout_dirty:
            return
        self._layout_dirty = False
        W, H = self.width, self.height
        self.views.refresh_auto()                     # several systems and no manual placement: one large view plus tabs
        self._layout_panel()
        if self.views.active:
            self.views.apply(self._content)
        for o in self.objects:
            if o._is_system:
                self._layout_axes(o)
            else:
                o._apply_placement(W, H)

    def _widget_place(self, w, W, H):
        p, ww, hh = w._placement, w.WIDTH, w.HEIGHT
        x = -W / 2 + p["left"] + ww / 2 if "left" in p else (W / 2 - p["right"] - ww / 2 if "right" in p else 0)
        y = H / 2 - p["top"] - hh / 2 if "top" in p else (-H / 2 + p["bottom"] + hh / 2 if "bottom" in p else 0)
        w.rect = (x - ww / 2, y - hh / 2, ww, hh)

    def _layout_panel(self):
        """Stack the panel widgets into cards and compute the content area left for the graphs.

        Widgets of one Section share a card; each run of consecutive loose widgets (no Section) gets a plain card.
        The stack is laid out from the top, then moved up by the scroll offset, which is clamped so the stack can
        never be scrolled past its first or last card.
        """
        W, H, pad = self.width, self.height, self.PAD
        stacked = [w for w in self.widgets if not w._placement]
        for w in self.widgets:
            if w._placement:
                self._widget_place(w, W, H)
        L, B, R, T = -W / 2, -H / 2, W / 2, H / 2
        self._cards, self._scroll_max = [], 0.0
        if stacked and self.panel:
            groups, index, run, after_section = [], {}, 0, False
            for w in stacked:                                       # cards in creation order
                if w.section is not None:
                    key, after_section = id(w.section), True
                else:
                    if after_section:                               # a new run of loose widgets: a new plain card
                        run, after_section = run + 1, False
                    key = ("loose", run)
                if key not in index:
                    index[key] = len(groups)
                    groups.append((w.section, []))
                groups[index[key]][1].append(w)
            card_w = self.PANEL_W - 2 * pad
            x = (W / 2 - self.PANEL_W + pad) if self.panel == "right" else (-W / 2 + pad)
            gap_top = self.PANEL_TOP_GAP if self.views.active else 0.0       # level with the tabs
            top_edge = y = H / 2 - pad - gap_top
            cp, gap = self.CARD_PAD, self.WIDGET_GAP
            for sec, ws in groups:
                titled = sec is not None and bool(sec.title or sec.icon)
                top, yy = y, y - (self.HEADER_H + 4 if titled else cp)
                for w in ws:
                    w.rect = (x + cp, yy - w.HEIGHT, card_w - 2 * cp, w.HEIGHT)
                    yy -= w.HEIGHT + gap
                bottom = yy + gap - (cp - 4)
                self._cards.append((sec, (x, bottom, card_w, top - bottom), titled))
                y = bottom - self.CARD_GAP
            last_bottom = y + self.CARD_GAP
            self._scroll_max = max(0.0, (top_edge - last_bottom) - (H - 2 * pad - gap_top))
            self._scroll = min(max(self._scroll, 0.0), self._scroll_max)
            if self._scroll:                                        # scrolling = moving every rectangle up
                s = self._scroll
                for w in stacked:
                    l, b, ww, hh = w.rect
                    w.rect = (l, b + s, ww, hh)
                self._cards = [(sec, (cx, cb + s, cw, ch), titled) for sec, (cx, cb, cw, ch), titled in self._cards]
            if self.panel == "right":
                R -= self.PANEL_W
            else:
                L += self.PANEL_W
        else:
            self._scroll = 0.0
        self._content = (L, B, R, T)

    def _layout_axes(self, ax):
        cell = self.views.cell_for(ax)
        if cell is not None:                                   # a view: its layout cell is its card
            ax._place_in_cell(cell)
            return
        W, H, p = self.width, self.height, ax._placement
        ML, MR, MT, MB = ax._margins(self.MARGINS)
        L, B, R, T = self._content
        left = -W / 2 + p["left"] if "left" in p else L + ML
        right = W / 2 - p["right"] if "right" in p else R - MR
        bottom = -H / 2 + p["bottom"] if "bottom" in p else B + MB
        top = H / 2 - p["top"] if "top" in p else T - MT
        right, top = max(right, left + 1), max(top, bottom + 1)
        if ax.aspect == "equal":
            s = min((right - left) / ax._span(0), (top - bottom) / ax._span(1))
            right, top = left + s * ax._span(0), bottom + s * ax._span(1)
        ax._rect = (left, bottom, right, top)

    # ---- behavior ----------------------------------------------------------------------
    def start(self, start_delay=1.0):
        for sec in self._sections:
            if not sec.entered:
                fail("Section", f"section {sec.title!r} was created but never opened as a block",
                     "write `with vv.Section(...):` and indent its widgets under it")
        for w in self.widgets:
            if not w._placement and not self.panel:
                fail(w._name(), "no place in the window because panel=None",
                     "place it with .to_left/.to_right/.to_top/.to_bottom")
        self._layout_dirty = True
        self._ensure_layout()
        self.clock.delay = float(start_delay)
        for h in self._change_handlers:
            h.call()
        self.started = True

    def _widget_changed(self, widget, released):
        self.dirty = True
        for h in self._change_handlers:
            if widget not in h.widgets:
                continue
            if h.on_release and not released:
                continue
            if h.debounce > 0:
                h.due = self._now + h.debounce
            else:
                h.call()

    MAX_FRAME_DT = 0.25                           # s: a longer loop pass is a stall, and counts as this much animation time

    @classmethod
    def _frame_dt(cls, elapsed, modal=0.0):
        """Real time the animation advances for one pass of the main loop.

        `elapsed` is the wall-clock time since the previous pass and `modal` the part of it spent inside Windows'
        resize / move loop, which blocks our loop. That part does not count: time stands still while the window is
        dragged, so objects resume where they were. Any other stall (a debugger break, a very slow frame) is capped.
        """
        return min(max(elapsed - modal, 0.0), cls.MAX_FRAME_DT)

    def update(self, real_dt):
        """One tick of the application: real_dt is elapsed real time in seconds."""
        self._now += real_dt
        for h in self._change_handlers:
            if h.due is not None and self._now >= h.due:
                h.call()
        self.clock.advance(real_dt)
        self.views.sync_time(self.clock.time)             # every shown view's own animation time moves on; hidden ones wait
        force, self._force_frame = self._force_frame, False
        for h in self._frame_handlers:
            if h.view is not None and not self.views.runs(h.view):
                continue                                  # the animation of a hidden view is paused (views.animation_policy)
            period = 1.0 / h.fps
            h.acc += real_dt
            if force or h.acc >= period:
                h.acc %= period
                h.fn(self.clock.time if h.view is None else self.views.time_for(h.view))
                self.dirty = True
        for o in self.objects:
            sample = getattr(o, "_sample", None)
            if sample is not None:
                sample(self.clock.time)

    # ---- mouse (window coordinates, DIP) ------------------------------------------------
    def _hit(self, x, y):
        for o in reversed(self.draw_order()):
            if o._is_system or not o.contains(x, y):
                continue
            system = o._clip_system()
            if system is not None and not system.contains_window(x, y):     # clipped away by its system: not clickable
                continue
            return o
        return None

    def _pannable_at(self, x, y):
        """The topmost pannable Grid under the point, if any."""
        for ax in reversed(self.draw_order()):
            if ax._is_system and ax.contains_window(x, y):
                return ax if getattr(ax, "pannable", False) else None
        return None

    def _object_move(self, x, y):
        if self.views.mouse_move(x, y):                         # hovering a tab
            return
        if self._scene_drag is not None:                        # orbiting a 3D scene with the left button
            scene, x0, y0 = self._scene_drag
            scene.orbit_drag(x - x0, y - y0)
            self._scene_drag = (scene, x, y)
            return
        over = self._scene_at(x, y)
        name = over.button_at(x, y) if over is not None else None
        for s in self._systems:                                 # highlight the button under the mouse
            if isinstance(s, Scene3D):
                want = name if s is over else None
                if s._hover_button != want:
                    s._hover_button = want
                    self.dirty = True
        if self._pan is not None:                               # a Grid is being panned: the plane follows the cursor
            grid, x0, y0, start, moved = self._pan
            moved = moved or abs(x - x0) + abs(y - y0) > 3      # a few DIP of slack so a click stays a click
            self._pan = (grid, x0, y0, start, moved)
            if moved:
                grid._pan_drag(start, x - x0, y - y0)
            return
        if self._drag_state:
            o, (dx, dy), moved = self._drag_state
            ox, oy = o._system.to_data((x + dx, y + dy))
            cx, cy = o.position
            new = (ox if o.draggable in (True, "x") else cx, oy if o.draggable in (True, "y") else cy)
            o.move_to(new)
            self._drag_state = (o, (dx, dy), True)
            for fn in o._drag:
                fn()
            return
        grid = self._pannable_at(x, y)                          # highlight the "Recenter" button under the mouse
        over = grid if grid is not None and grid._button_hit(x, y) else None
        if over is not self._btn_hover:
            if self._btn_hover is not None:
                self._btn_hover.hover_button = False
            if over is not None:
                over.hover_button = True
            self._btn_hover = over
            self.dirty = True
        hit = None if over is not None else self._hit(x, y)
        if hit is not self._hovered:
            if self._hovered is not None:
                for fn in self._hovered._hover:
                    fn(False)
            if hit is not None:
                for fn in hit._hover:
                    fn(True)
            self._hovered = hit

    def _object_down(self, x, y):
        if self.views.mouse_down(x, y):                         # a press on a tab
            return
        scene = self._scene_at(x, y)
        if scene is not None:                                   # a press inside a 3D scene: its Reset button, or the start of an orbit
            name = scene.button_at(x, y)
            if name is not None:
                self._scene_btn = (scene, name)
            else:
                self._scene_drag = (scene, x, y)
            return
        grid = self._pannable_at(x, y)
        if grid is not None and grid._button_hit(x, y):
            self._pan_button = grid                             # the "Recenter" button acts when the mouse is released on it
            return
        o = self._hit(x, y)
        self._press = (x, y, o)
        if o is not None and o.draggable:                       # a draggable object wins over panning
            ax, ay = o._anchor_window()
            self._drag_state = (o, (ax - x, ay - y), False)
            return
        if grid is not None:                                    # anything else on a pannable Grid starts a pan
            self._pan = (grid, x, y, (float(grid.center[0]), float(grid.center[1])), False)

    def _object_up(self, x, y):
        pressed, self._scene_btn = self._scene_btn, None
        dragged, self._scene_drag = self._scene_drag, None
        if pressed is not None:                                 # a 3D scene button acts when released on it
            if pressed[0].button_at(x, y) == pressed[1]:
                pressed[0].press_button(pressed[1])
                self.dirty = True
            return
        if dragged is not None:
            return
        button, self._pan_button = self._pan_button, None
        if button is not None:
            if button._button_hit(x, y):
                button.hover_button = False
                button.reset_view()
            return
        pan, self._pan = self._pan, None
        if pan is not None and pan[4]:
            return                                              # the mouse dragged the grid: not a click
        was_drag = bool(self._drag_state and self._drag_state[2])
        self._drag_state = None
        if was_drag:
            return
        o = self._hit(x, y)
        if o is not None:
            for fn in o._click:
                fn()
            return
        for ax in reversed(self.draw_order()):
            if ax._is_system and hasattr(ax, "to_data") and ax.contains_window(x, y):
                dx, dy = ax.to_data((x, y))
                for fn in ax._click:
                    fn(dx, dy)
                return


    # ---- mouse and keyboard (window coordinates: DIP, origin at centre, +y up) ----------------
    def _widget_at(self, x, y):
        if self._open_dd is not None and self._open_dd.contains(x, y):
            return self._open_dd
        for w in reversed(self.widgets):
            if w.contains(x, y):
                return w
        return None

    def _widget_released(self, widget):
        """A drag ended without changing the value: only `on_release=True` handlers care."""
        for h in self._change_handlers:
            if widget in h.widgets and h.on_release:
                h.call()

    def mouse_move(self, x, y):
        if self.views.dragging:                                 # a tab is being pressed or dragged: it owns the mouse
            self.views.mouse_move(x, y)
            return
        if self._middle_pan(x, y):                              # panning a 3D scene with the middle button
            return
        if self._captured is not None:
            self._captured.mouse_move(x, y)
            self.dirty = True
            return
        if self._scene_drag is not None:                        # keep orbiting even when the mouse passes over the panel
            self._object_move(x, y)
            return
        w = self._widget_at(x, y)
        if w is not self._hover_w:
            if self._hover_w is not None:
                self._hover_w.leave()
            if w is not None:
                w.hover = True
            self._hover_w = w
            self.dirty = True
        if w is not None:
            w.mouse_move(x, y)
        else:
            self._object_move(x, y)

    def mouse_down(self, x, y):
        w = self._widget_at(x, y)
        if self._open_dd is not None and w is not self._open_dd:
            self._open_dd.close()
        if self._focus is not None and w is not self._focus:
            self._focus.blur()
            self._focus = None
        self.dirty = True
        if w is None:
            self._object_down(x, y)
            return
        if w.focusable:
            self._focus = w
        if w.mouse_down(x, y):
            self._captured = w

    def mouse_up(self, x, y):
        if self.views.dragging:
            self.views.mouse_up(x, y)
            self.dirty = True
            return
        w, self._captured = self._captured, None
        if w is not None:
            w.mouse_up(x, y)
            self.dirty = True
        elif (self._widget_at(x, y) is None or self._pan is not None or self._pan_button is not None
              or self._scene_drag is not None or self._scene_btn is not None):
            self._object_up(x, y)

    def _over_panel(self, x):
        if self.panel == "right":
            return x >= self.width / 2 - self.PANEL_W
        return self.panel == "left" and x <= -self.width / 2 + self.PANEL_W

    def _scene_at(self, x, y):
        """The topmost visible 3D scene under the window point, or None (hidden views and tabs do not count)."""
        hidden = self.views.hidden_ids()
        for s in reversed(self._systems):
            if isinstance(s, Scene3D) and s.visible and id(s) not in hidden and s.contains_window(x, y):
                return s
        return None

    def _middle_pan(self, x, y):
        """Pan a 3D scene while the middle button is held. The native layer reports only the left button, so the middle
        button is read from the system at every mouse move: pressing it and then moving inside a scene starts a pan,
        and the first move without it ends the pan."""
        down = self._middle_probe()
        if self._scene_pan is not None:
            if not down:
                self._scene_pan = None
                return False
            scene, x0, y0 = self._scene_pan
            scene.pan_drag(x - x0, y - y0)
            self._scene_pan = (scene, x, y)
            return True
        if down and self._scene_drag is None and self._captured is None:
            scene = self._scene_at(x, y)
            if scene is not None:
                self._scene_pan = (scene, x, y)
                return True
        return False

    def mouse_wheel(self, x, y, notches):
        """Mouse wheel at window point (x, y). Over a 3D scene it zooms; elsewhere wheel up (positive notches)
        scrolls the control panel towards its top."""
        scene = self._scene_at(x, y)
        if scene is not None and self._captured is None:
            scene.wheel(notches)
            return
        if self._scroll_max <= 0 or self._captured is not None or not self._over_panel(x):
            return
        if self._open_dd is not None:
            self._open_dd.close()
        new = min(max(self._scroll - notches * self.WHEEL_STEP, 0.0), self._scroll_max)
        if new != self._scroll:
            self._scroll = new
            self._layout_dirty = self.dirty = True
            self._ensure_layout()
            self.mouse_move(x, y)                               # the widget under the cursor may have changed

    def char(self, code):
        """A typed character (or Backspace=8, Enter=13, Escape=27) for the focused widget."""
        if self._focus is not None:
            self._focus.key(code)
            self.dirty = True

    # ---- output -----------------------------------------------------------------------------
    def _paint(self, canvas):
        """Draw the scene into canvas. Returns True if the pixels changed (a blit is needed)."""
        painter = Painter(canvas, self)
        changed = painter.draw()
        self._scene_changed = painter.scene_changed
        return changed

    def _repaint(self, canvas):
        self._ensure_layout()
        changed = self._paint(canvas)
        if self._scene_changed:
            self._fps.frame()
        return changed

    def _tick(self, canvas, dt):
        """One application step: advance time, repaint if needed. True if the screen needs a blit."""
        self.update(dt)
        if self._fps.advance(dt) and self._fps.text != self.fps_text:
            self.fps_text = self._fps.text
            self._title_dirty = True
        if not self.dirty:
            return False
        self.dirty = False
        return self._repaint(canvas)

    def _sleep_time(self):
        """Seconds to sleep before the next frame handler is due (capped so messages stay responsive)."""
        cap = 1 / 240
        if not self._frame_handlers:
            return cap
        remaining = min(max(1.0 / h.fps - h.acc, 0.0) for h in self._frame_handlers)
        return min(cap, max(remaining - 0.0005, 0.0))

    def render(self):
        self._ensure_layout()
        canvas = CpuCanvas(round(self.width * self.scale), round(self.height * self.scale))
        self._paint(canvas)
        return canvas

    def save_image(self, path):
        c = self.render()
        write_png(path, np.ascontiguousarray(c.buffer[..., [2, 1, 0, 3]]))

    def run(self, start_delay=1.0):
        try:
            from ..platform._native import NativeWindow
        except (ImportError, AttributeError, OSError):
            fail("run", "the native window needs Windows", "run this program on Windows")
        from ..platform._icon import set_taskbar_identity, set_window_icon
        set_taskbar_identity()
        native = NativeWindow(self.title, int(self.width), int(self.height))     # sizes in DIP
        set_window_icon(native._hwnd, self.icon)
        from ..platform._frame import apply_default_frame
        apply_default_frame(native._hwnd)
        self.scale = native.scale
        canvas = CpuCanvas(round(self.width * self.scale), round(self.height * self.scale))

        def on_resize(w, h):                                       # device pixels
            if w > 0 and h > 0 and (w, h) != (canvas.width, canvas.height):
                self.resize(w / self.scale, h / self.scale)
                canvas.resize(w, h)
                if self._repaint(canvas):
                    native.invalidate()

        def on_mouse(kind, px, py):                                # device pixels -> window DIP
            x = px / self.scale - self.width / 2
            y = self.height / 2 - py / self.scale
            getattr(self, "mouse_" + kind)(x, y)

        native.on_resize = on_resize
        native.on_mouse = on_mouse
        def on_wheel(px, py, notches):                             # device pixels -> window DIP
            self.mouse_wheel(px / self.scale - self.width / 2, self.height / 2 - py / self.scale, notches)

        native.on_wheel = on_wheel
        native.on_char = self.char
        native.on_paint = lambda hdc: native.present(hdc, canvas)   # canvas is kept current by _repaint()
        native.on_draft = lambda hdc: native.present_stretched(hdc, canvas)
        self.start(start_delay)
        self._repaint(canvas)
        self._repaint(canvas)    # second pass moves the unchanged expensive objects into the cached layer
        native.show()
        last = time.perf_counter()
        while native.pump():
            now = time.perf_counter()
            if self._tick(canvas, self._frame_dt(now - last, native.take_modal_seconds())):
                native.invalidate()
            if self._title_dirty:
                self._title_dirty = False
                native.set_title(f"{self.title}   |   {self.fps_text}")
            last = now
            time.sleep(self._sleep_time())