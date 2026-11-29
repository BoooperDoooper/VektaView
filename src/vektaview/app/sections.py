"""Control-panel sections: titled, colour-accented cards that group widgets."""
from ..core import _context
from ..core.colors import parse_color
from ..core.errors import fail

ACCENTS = ("#8b5cf6", "#14b8a6", "#f97316", "#3b82f6", "#ec4899", "#22c55e")   # used in turn when no color is given
ICONS = ("play", "cube", "file", "sliders", "gear", "chart")


class Section:
    """A card in the control panel with a coloured header. Use it as a block: the widgets created inside it belong to it.

        with vv.Section("Ball", color="#14b8a6", icon="cube"):
            speed = vv.Slider("speed", 1, 10, value=4)
            size = vv.Slider("size", 4, 16, value=8)

    Widgets created outside every block are not part of any section: each run of consecutive loose widgets
    gets its own plain card without a header. Sections cannot be nested.

    Section(title, color=None, icon=None): color is a name or "#rrggbb" (default: next accent in turn),
    icon is one of ICONS or None.
    """

    def __init__(self, title="", color=None, icon=None):
        self.window = _context.current("Section")
        if not isinstance(title, str):
            fail("Section", f"title must be a string (got {title!r})", "pass e.g. vv.Section('Ball')")
        if icon is not None and icon not in ICONS:
            fail("Section", f"unknown icon {icon!r}", f"choose one of {list(ICONS)} or leave it out")
        self.index = len(self.window._sections)
        self.color = parse_color(color, "Section") if color is not None else parse_color(ACCENTS[self.index % len(ACCENTS)])
        self.title, self.icon, self.widgets = title, icon, []
        self.entered = False                  # becomes True when used as `with vv.Section(...):`
        self.window._add_section(self)

    def __enter__(self):
        window = self.window
        if window._current_section is not None:
            fail("Section", "a Section cannot be opened inside another Section",
                 "close the first `with` block before opening this one")
        self.entered = True
        window._current_section = self            # widgets created from now on read this in Widget.__init__
        return self

    def __exit__(self, exc_type, exc, tb):
        self.window._current_section = None
        return False