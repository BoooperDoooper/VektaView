"""Views: which view sits in which slot, and where each slot is on screen.

Pure Python. Nothing here draws, touches the window or knows what a view contains, so every rule can be tested with
plain objects. The window will later (1) ask an Arrangement what to show and (2) ask the solver functions where.

Vocabulary
  slot    one of the three places a view can be shown: "main" (left), "top" and "bottom" (right column, equal size)
  tab     a view that is not shown in a slot; it only has its tab in the strip
  shape   "big"   : only the main slot is used, and it fills the whole area
            "split" : the main slot plus the right column; used as soon as top or bottom holds a view
            (an empty small slot is not drawn at all)
"""
import random

SLOTS = ("main", "top", "bottom")


class ViewError(Exception):
    pass


class Arrangement:
    """Owns *which view is where*. A view can be any hashable object (later: a View holding an Axes or a scene).

    State: `_slots` (slot -> view or None) and `_order` (every view, in tab-strip order). A view is either in
    exactly one slot or hidden (a tab). Every command returns the list of changes it made as tuples
    (view, old_place, new_place), where a place is a slot name or None for "a tab", so the interface can
    animate them or the tests can check them.

    Policies (class attributes, easy to change in one place)
      side_click      "focus": clicking the tab of a view shown in a small slot only focuses it;
                      "swap_main": it swaps with the main view.
      displaced       what happens to the view that loses its slot when a tab is dropped on it while a small slot
                      is still free: "free_slot" (it moves there) or "tab" (it becomes a tab).
                      With all three slots full it always becomes a tab.
    """

    side_click = "focus"
    displaced = "free_slot"

    def __init__(self):
        self._slots = {s: None for s in SLOTS}
        self._order = []

    # ---- queries ----------------------------------------------------------------------------
    @property
    def views(self):
        return list(self._order)

    def view_in(self, slot):
        self._check_slot(slot)
        return self._slots[slot]

    def slot_of(self, view):
        for s in SLOTS:
            if self._slots[s] is view:
                return s
        return None

    @property
    def hidden(self):
        return [v for v in self._order if self.slot_of(v) is None]

    @property
    def shape(self):
        return "split" if (self._slots["top"] is not None or self._slots["bottom"] is not None) else "big"

    def free_slots(self):
        return [s for s in ("top", "bottom", "main") if self._slots[s] is None]

    def _check_slot(self, slot):
        if slot not in SLOTS:
            raise ViewError(f"unknown slot {slot!r}; use one of {SLOTS}")

    def _check_view(self, view):
        if view not in self._order:
            raise ViewError(f"{view!r} is not part of this arrangement")

    # ---- commands -----------------------------------------------------------------------------
    def add(self, view, slot=None):
        """Register a view. With no slot it takes main if main is free, otherwise it is a tab."""
        if view in self._order:
            raise ViewError(f"{view!r} is already part of this arrangement")
        self._order.append(view)
        if slot is None:
            slot = "main" if self._slots["main"] is None else None
        if slot is None:
            return [(view, None, None)]
        self._check_slot(slot)
        if self._slots[slot] is not None:
            raise ViewError(f"slot {slot!r} already holds {self._slots[slot]!r}; use drop() to swap")
        self._slots[slot] = view
        return self._normalize([(view, None, slot)])

    def remove(self, view):
        self._check_view(view)
        old = self.slot_of(view)
        if old is not None:
            self._slots[old] = None
        self._order.remove(view)
        return self._normalize([(view, old, "removed")])

    def show(self, view):
        """A click on the tab of `view`."""
        self._check_view(view)
        slot = self.slot_of(view)
        if slot == "main":
            return []
        if slot is not None and self.side_click == "focus":
            return []
        return self._swap_with_main(view)

    def drop(self, view, slot):
        """`view` was dragged onto `slot` (decided by the cursor position, see zone_at)."""
        self._check_view(view)
        self._check_slot(slot)
        src = self.slot_of(view)
        if src == slot:
            return []
        occupant = self._slots[slot]
        changes = []
        if occupant is None:                                        # an empty slot: just move there
            if src is not None:
                self._slots[src] = None
            self._slots[slot] = view
            changes.append((view, src, slot))
        elif src is not None:                                       # two shown views: they swap places
            self._slots[src], self._slots[slot] = occupant, view
            changes += [(view, src, slot), (occupant, slot, src)]
        else:                                                       # a tab dropped on a shown view
            self._slots[slot] = view
            changes.append((view, None, slot))
            free = self.free_slots()
            if free and self.displaced == "free_slot":
                self._slots[free[0]] = occupant
                changes.append((occupant, slot, free[0]))
            else:
                changes.append((occupant, slot, None))
        return self._normalize(changes)

    def to_tab(self, view):
        """`view` was dragged back to the tab strip. The last shown view cannot be hidden."""
        self._check_view(view)
        src = self.slot_of(view)
        if src is None or sum(v is not None for v in self._slots.values()) == 1:
            return []
        self._slots[src] = None
        return self._normalize([(view, src, None)])

    def move_tab(self, view, index):
        """Reorder the tab strip."""
        self._check_view(view)
        self._order.remove(view)
        self._order.insert(max(0, min(index, len(self._order))), view)

    # ---- helpers --------------------------------------------------------------------------------
    def _swap_with_main(self, view):
        main, src = self._slots["main"], self.slot_of(view)
        self._slots["main"] = view
        if src is not None:
            self._slots[src] = main
        return self._normalize([(view, src, "main"), (main, "main", src)])

    def _normalize(self, changes):
        """Invariants: main is filled whenever anything is shown, and something is shown whenever a view exists."""
        if self._slots["main"] is None:
            for s in ("top", "bottom"):
                if self._slots[s] is not None:
                    changes.append((self._slots[s], s, "main"))
                    self._slots["main"], self._slots[s] = self._slots[s], None
                    break
        if self._slots["main"] is None and self._order:
            first = self.hidden[0]
            self._slots["main"] = first
            changes.append((first, None, "main"))
        return changes


# ---- geometry (window coordinates, y up: rect = (left, bottom, right, top)) ---------------------------------------
def split_area(content, strip_h, margin=12.0):
    """Cut the content area into the tab strip (full width, on top) and the area for the cards below it."""
    L, B, R, T = content
    strip = (L + margin, T - margin - strip_h, R - margin, T - margin)
    cards = (L + margin, B + margin, R - margin, strip[1])
    return strip, cards


def zones(area, gap=12.0, main_share=0.62):
    """The three slot rectangles of the split shape. The right column is two equal halves, whatever they hold."""
    L, B, R, T = area
    mw = (R - L - gap) * main_share
    rx, h = L + mw + gap, (T - B - gap) / 2
    return {"main": (L, B, L + mw, T), "top": (rx, B + h + gap, R, T), "bottom": (rx, B, R, B + h)}


def card_rects(area, shape, gap=12.0, main_share=0.62):
    """Where the cards are drawn: one big card, or main + two small ones. Every card shares the same top and bottom edge."""
    if shape == "big":
        return {"main": tuple(area)}
    return zones(area, gap, main_share)


def zone_at(point, area, gap=12.0, main_share=0.62):
    """Which slot a drop at `point` means, as if the layout were split (None outside the area)."""
    x, y = point
    L, B, R, T = area
    if not (L <= x <= R and B <= y <= T):
        return None
    mw = (R - L - gap) * main_share
    if x < L + mw + gap / 2:
        return "main"
    return "top" if y >= (B + T) / 2 else "bottom"


def drop_zones(area, shape, gap=12.0, main_share=0.62):
    """The outlines drawn while dragging: always the three slots of the split shape, so a single big view shows
    where each part of it would go."""
    return zones(area, gap, main_share)


def fuzz(steps=5000, seed=1):
    """Random commands; checks the invariants after every step. Used by the tests."""
    rnd, arr, names, n = random.Random(seed), Arrangement(), [], 0
    for _ in range(steps):
        op = rnd.choice(["add", "add", "drop", "drop", "show", "to_tab", "remove", "move"])
        if op == "add" or not names:
            n += 1
            names.append(f"v{n}")
            arr.add(names[-1])
        else:
            v = rnd.choice(names)
            if op == "drop":
                arr.drop(v, rnd.choice(SLOTS))
            elif op == "show":
                arr.show(v)
            elif op == "to_tab":
                arr.to_tab(v)
            elif op == "move":
                arr.move_tab(v, rnd.randint(0, len(names)))
            elif op == "remove" and len(names) > 1:
                arr.remove(v)
                names.remove(v)
        shown = [arr.view_in(s) for s in SLOTS if arr.view_in(s) is not None]
        assert len(shown) == len(set(map(id, shown))), "a view sits in two slots"
        assert sorted(arr.views) == sorted(names), "the arrangement lost or invented a view"
        assert sorted(shown + arr.hidden) == sorted(names), "a view is neither shown nor a tab"
        assert (arr.view_in("main") is not None) == bool(names), "main must hold a view whenever views exist"
    return arr