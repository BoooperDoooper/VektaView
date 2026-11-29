"""ViewManager: the window's views (a coordinate system shown under a title), where each one is, and the mouse.

Who does what
  views.py      the rules (Arrangement) and the rectangles (card_rects, zone_at); pure Python, tested without a window
  viewmanager   (this file) turns those into window behaviour: it owns the View objects, computes the cell of every
                view from the window's content area, hit-tests the tab strip, and runs click and drag
  _views_paint  how the tab strip and the drag overlay look; it only reads the manager
  Axes          fits its own plot rectangle inside the cell it is given (Axes._place_in_cell)

One large view by default
  A window with ONE coordinate system works as it always did. As soon as there are two or more, and none of them was
  placed by hand (.to_left(...) and friends), they automatically become views: the first one is shown large, the others
  are tabs you can click or drag into the two small slots. Nothing has to be called. Calling window.views.add(...)
  yourself switches this off and gives you full control; window.views.auto = False switches it off without adding.

    window.views.add(axes, title="Curve")                    # explicit: the first view is the main one, later ones are tabs
    window.views.add(hodograph, title="Derivative", slot="top")
    window.views.show("Derivative")                           # what a click on its tab does

Hidden views and animation
  window.views.animation_policy = "pause_hidden"      (the default)  or  "continue_hidden"
  It applies to frame handlers that belong to a view:  @vv.every_frame(fps=60, view=axes)
  While their view is hidden such a handler does not run, and the time it is given (View.time, also read by
  views.time_for(...)) stands still, so the animation resumes exactly where it stopped. Handlers without a view always
  run: they belong to the window. Traces keep following their target either way.
"""
import math
from ..core import _text
from ..core.errors import fail
from .views import Arrangement, SLOTS, ViewError, card_rects, drop_zones, split_area, zone_at

POLICIES = ("pause_hidden", "continue_hidden")


class View:
    """One entry of the tab strip: a coordinate system and the title on its tab."""
    __slots__ = ("system", "title", "time")

    def __init__(self, system, title):
        self.system, self.title = system, title
        self.time = 0.0                                             # seconds this view has been animated (see the policy)

    def __repr__(self):
        return f"View({self.title!r})"


class ViewManager:
    STRIP_H, MARGIN, GAP, MAIN_SHARE = 34.0, 12.0, 12.0, 0.62      # tab strip height, outer margin, gap between cards, main width share
    TEXT_SIZE, TAB_PAD, GLYPH_W, TAB_GAP = 12, 12.0, 20.0, 4.0
    DRAG_START = 5.0                                                # DIP the mouse must move before a press becomes a drag

    def __init__(self, window):
        self.window = window
        self._arr, self._views, self._by_system = Arrangement(), [], {}
        self._version, self._hidden_cache = 0, (None, frozenset())
        self.strip = self.area = None                               # window rectangles (left, bottom, right, top)
        self._cells = {}                                            # id(system) -> its cell
        self._tabs = []                                             # [(view, rect)] in strip order
        self.hover, self._press, self.drag = None, None, None
        self.auto = True                                            # several systems -> views, automatically
        self._explicit = False                                      # the program called add() or remove() itself
        self._auto_views = set()
        self._policy = "pause_hidden"
        self._last_clock = 0.0

    # ---- the public API ------------------------------------------------------------------------
    @property
    def active(self):
        return bool(self._views)

    @property
    def views(self):
        return list(self._views)

    @property
    def main(self):
        return self._arr.view_in("main")

    def add(self, system, title=None, slot=None):
        """Show `system` (an Axes, NumberPlane, Grid, PolarAxes...) as a view. With no slot the first view is the main
        one and every later view starts as a tab. Returns the View. The first call switches the automatic views off."""
        self._take_over()
        return self._add(system, title, slot, auto=False)

    def remove(self, ref):
        self._take_over()
        self._remove_view(self._resolve(ref))

    def show(self, ref):
        """What a click on the tab of `ref` does: the view takes the main slot (or the single big card)."""
        self._arr.show(self._resolve(ref))
        self._changed()

    def move(self, ref, slot):
        """What dropping the tab of `ref` on `slot` ('main', 'top' or 'bottom') does."""
        if slot not in SLOTS:
            fail("views.move", f"unknown slot {slot!r}", f"use one of {SLOTS}")
        self._arr.drop(self._resolve(ref), slot)
        self._changed()

    def to_tab(self, ref):
        self._arr.to_tab(self._resolve(ref))
        self._changed()

    def slot_of(self, ref):
        return self._arr.slot_of(self._resolve(ref))

    def is_visible(self, ref):
        """Is the view of `ref` (a View, its coordinate system or its title) shown right now? A system that is not a
        view at all (a window without views) counts as visible."""
        v = self._lookup(ref)
        return True if v is None else self._arr.slot_of(v) is not None

    @property
    def animation_policy(self):
        return self._policy

    @animation_policy.setter
    def animation_policy(self, value):
        if value not in POLICIES:
            fail("views.animation_policy", f"unknown policy {value!r}", f"use one of {POLICIES}")
        self._policy = value

    # ---- animation of views -------------------------------------------------------------------------
    def runs(self, ref):
        """May the frame handlers of this view run now? (False only for a hidden view under pause_hidden.)"""
        v = self._lookup(ref)
        if v is None or self._policy == "continue_hidden":
            return True
        return self._arr.slot_of(v) is not None

    def time_for(self, ref):
        """The animation time a handler of this view is given: the view's own time, or the window clock if it is no view."""
        v = self._lookup(ref)
        return self.window.clock.time if v is None else v.time

    def sync_time(self, clock_time):
        """Called once per application tick: every view that runs gets the animation time that has passed."""
        dt = clock_time - self._last_clock
        self._last_clock = clock_time
        if dt < 0:                                                   # vv.restart(): the clock started again
            for v in self._views:
                v.time = 0.0
            return
        if dt == 0:
            return
        for v in self._views:
            if self._policy == "continue_hidden" or self._arr.slot_of(v) is not None:
                v.time += dt

    # ---- automatic views ---------------------------------------------------------------------------------
    def refresh_auto(self):
        """Keep the views in step with the coordinate systems while nothing was managed by hand: two or more systems,
        none placed manually, become one large view plus tabs; otherwise the window lays out as it always did."""
        if self._explicit or not self.auto:
            return
        systems = self.window._systems
        if len(systems) < 2 or any(s._placement for s in systems):
            for v in list(self._views):
                self._remove_view(v)
            return
        for v in list(self._views):
            if v.system not in systems:
                self._remove_view(v)
        for s in systems:
            if id(s) not in self._by_system:
                self._add(s, None, None, auto=True)

    def _take_over(self):
        if not self._explicit:
            self._explicit = True
            for v in list(self._auto_views):
                self._remove_view(v)

    # ---- internals ------------------------------------------------------------------------------------------
    def _add(self, system, title, slot, auto):
        if not getattr(system, "_is_system", False) or getattr(system, "window", None) is not self.window:
            fail("views.add", "needs a coordinate system of this window (Axes, NumberPlane, Grid, PolarAxes)",
                 "create it first, then pass it, e.g. window.views.add(axes, title='Curve')")
        if id(system) in self._by_system:
            fail("views.add", "this coordinate system is already a view", "add each system once")
        if title is None:
            title = getattr(system, "title", None) or f"View {len(self._views) + 1}"
        if not isinstance(title, str) or not title:
            fail("views.add", f"title must be a non-empty string (got {title!r})", "pass e.g. title='Curve'")
        if slot is not None and slot not in SLOTS:
            fail("views.add", f"unknown slot {slot!r}", f"use one of {SLOTS} or leave it out")
        view = View(system, title)
        view.time = self.window.clock.time                          # a new view starts in step with the window clock
        try:
            self._arr.add(view, slot)
        except ViewError as e:
            fail("views.add", str(e), "move() can place views that are already added")
        self._views.append(view)
        self._by_system[id(system)] = view
        if auto:
            self._auto_views.add(view)
        self._changed()
        return view

    def _remove_view(self, view):
        self._arr.remove(view)
        self._views.remove(view)
        self._auto_views.discard(view)
        del self._by_system[id(view.system)]
        if self.hover is view:
            self.hover = None
        self._changed()

    def _lookup(self, ref):
        """The View for a View, a coordinate system or a title; None if `ref` is not (part of) a view."""
        if isinstance(ref, View):
            return ref if ref in self._views else None
        v = self._by_system.get(id(ref))
        if v is not None:
            return v
        if isinstance(ref, str):
            for v in self._views:
                if v.title == ref:
                    return v
        return None

    def _resolve(self, ref):
        v = self._lookup(ref)
        if v is None:
            fail("views", f"unknown view {ref!r}", "pass the View, its coordinate system or its title")
        return v

    def _changed(self):
        self._version += 1
        self.window._layout_dirty = self.window.dirty = True

    # ---- what the window needs ---------------------------------------------------------------------
    def hidden_ids(self):
        """ids of the coordinate systems that are only tabs right now (their objects are neither drawn nor clickable)."""
        if not self._views:
            return frozenset()
        if self._hidden_cache[0] != self._version:
            self._hidden_cache = (self._version, frozenset(id(v.system) for v in self._arr.hidden))
        return self._hidden_cache[1]

    def cell_for(self, system):
        """The card rectangle of a view's system, or None if the system is not a view. Hidden views get a nominal
        cell (the main one), so conversions between window and data coordinates stay valid while they keep running."""
        return self._cells.get(id(system))

    def apply(self, content):
        """Lay everything out inside the window's content area (called by the window's layout pass)."""
        self.strip, self.area = split_area(content, self.STRIP_H, self.MARGIN)
        rects = card_rects(self.area, self._arr.shape, self.GAP, self.MAIN_SHARE)
        self._cells = {}
        for slot, rect in rects.items():
            view = self._arr.view_in(slot)
            if view is not None:
                self._cells[id(view.system)] = rect
        for view in self._arr.hidden:
            self._cells[id(view.system)] = rects["main"]
        self._layout_tabs()

    def ordered(self):
        """Tab order: the views in the slots first (main, top, bottom), then the tabs."""
        shown = [self._arr.view_in(s) for s in SLOTS if self._arr.view_in(s) is not None]
        return shown + self._arr.hidden

    def tab_width(self, view):
        return self.TAB_PAD * 2 + self.GLYPH_W + _text.measure(view.title, self.TEXT_SIZE, True)[0]

    def _layout_tabs(self):
        L, B, R, T = self.strip
        order = self.ordered()
        widths = [self.tab_width(v) for v in order]
        room = (R - L) - self.TAB_GAP * (len(order) - 1)
        if sum(widths) > room:                                          # too many tabs: shrink them evenly
            widths = [max(40.0, room / len(order))] * len(order)
        x, self._tabs = L, []
        for view, w in zip(order, widths):
            self._tabs.append((view, (x, B, x + w, T)))
            x += w + self.TAB_GAP

    def tab_rects(self):
        return list(self._tabs)

    def tab_at(self, x, y):
        for view, (l, b, r, t) in self._tabs:
            if l <= x <= r and b <= y <= t:
                return view
        return None

    def is_main(self, view):
        return self._arr.view_in("main") is view

    def zones(self):
        """The outlines drawn while dragging (always the three slots of the split layout)."""
        return drop_zones(self.area, self._arr.shape, self.GAP, self.MAIN_SHARE)

    # ---- mouse ---------------------------------------------------------------------------------------
    @property
    def dragging(self):
        return self.drag is not None or self._press is not None

    def mouse_down(self, x, y):
        view = self.tab_at(x, y) if self.active else None
        if view is None:
            return False
        self._press = (view, x, y)
        return True

    def mouse_move(self, x, y):
        if not self.active:
            return False
        if self._press is not None:
            view, x0, y0 = self._press
            if math.hypot(x - x0, y - y0) <= self.DRAG_START:
                return True
            self._press, self.drag = None, {"view": view, "x": x, "y": y, "hot": None}
        if self.drag is not None:
            self.drag.update(x=x, y=y, hot=self._hot(self.drag["view"], x, y))
            self.window.dirty = True
            return True
        over = self.tab_at(x, y)
        if over is not self.hover:
            self.hover = over
            self.window.dirty = True
        return over is not None

    def mouse_up(self, x, y):
        if self._press is not None:                                     # a click on a tab
            view, self._press = self._press[0], None
            self.show(view)
            return True
        if self.drag is None:
            return False
        view, hot = self.drag["view"], self._hot(self.drag["view"], x, y)
        self.drag = None
        self._drag_layer = None                                         # free the cached outlines (see _views_paint)
        if hot in SLOTS:
            self.move(view, hot)
        elif hot == "strip":
            self.to_tab(view)
        self.window.dirty = True
        return True

    def _hot(self, view, x, y):
        """Where a drop at (x, y) would go: a slot name, 'strip' (back to a tab), or None."""
        l, b, r, t = self.strip
        if l <= x <= r and b <= y <= t:
            return "strip" if self._arr.slot_of(view) is not None else None
        return zone_at((x, y), self.area, self.GAP, self.MAIN_SHARE)
