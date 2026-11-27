"""Dark-gray title bar for every VektaView window, set through the Desktop Window Manager (DWM).

The title-bar, title-text and border colours need Windows 11 (build 22000 or later); on older Windows those calls fail
quietly and the system colours stay. Dark mode (light caption buttons on a dark bar) also works on Windows 10.
"""
import ctypes as ct

FRAME_COLOR = (32, 32, 32)          # title bar and border: dark gray (#202020)
FRAME_TEXT_COLOR = (235, 235, 235)  # title text

DWMWA_USE_IMMERSIVE_DARK_MODE_OLD = 19       # Windows 10 before 20H1
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR = 34, 35, 36


def colorref(rgb):
    """(r, g, b) -> Windows COLORREF, 0x00BBGGRR."""
    r, g, b = (int(v) & 255 for v in rgb[:3])
    return (b << 16) | (g << 8) | r


def _set(hwnd, attribute, value):
    try:
        fn = ct.WinDLL("dwmapi").DwmSetWindowAttribute
        fn.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_uint32]
        fn.restype = ct.c_long
        v = ct.c_uint32(value)
        return fn(hwnd, attribute, ct.byref(v), ct.sizeof(v)) == 0
    except (AttributeError, OSError):
        return False


def apply_default_frame(hwnd):
    """Dark-gray title bar and border, light title text, dark caption buttons. Safe to call on any Windows version."""
    _set(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, 1) or _set(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE_OLD, 1)
    _set(hwnd, DWMWA_CAPTION_COLOR, colorref(FRAME_COLOR))
    _set(hwnd, DWMWA_TEXT_COLOR, colorref(FRAME_TEXT_COLOR))
    _set(hwnd, DWMWA_BORDER_COLOR, colorref(FRAME_COLOR))