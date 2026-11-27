import numpy as np
from .errors import fail

NAMED = {
    "black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128),
    "grey": (128, 128, 128), "darkgray": (169, 169, 169), "silver": (192, 192, 192),
    "red": (255, 0, 0), "green": (0, 128, 0), "lime": (0, 255, 0), "blue": (0, 0, 255),
    "yellow": (255, 255, 0), "orange": (255, 165, 0), "purple": (128, 0, 128),
    "cyan": (0, 255, 255), "magenta": (255, 0, 255), "deepskyblue": (0, 191, 255),
    "pink": (255, 192, 203), "brown": (165, 42, 42), "gold": (255, 215, 0),
    "navy": (0, 0, 128), "teal": (0, 128, 128), "crimson": (220, 20, 60),
}

THEMES = {
    "light": {"background": (255, 255, 255), "foreground": (20, 20, 20)},
    "dark": {"background": (24, 24, 28), "foreground": (235, 235, 235)},
}


def parse_color(value, who="Color"):
    """Name or hex string -> (r, g, b) ints."""
    if isinstance(value, str):
        s = value.strip().lower()
        if s in NAMED:
            return NAMED[s]
        if s.startswith("#"):
            h = s[1:]
            if len(h) == 3:
                h = "".join(c * 2 for c in h)
            if len(h) == 6:
                try:
                    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
                except ValueError:
                    pass
    fail(who, f"unknown color {value!r}",
         "use a color name such as 'orange' or a hex string such as '#ff8800'")