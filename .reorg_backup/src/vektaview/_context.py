from .errors import fail

_current = None


def set_current(window):
    global _current
    _current = window


def current(who="Object"):
    if _current is None:
        fail(who, "no window exists", "create one first with vv.Window(...)")
    return _current