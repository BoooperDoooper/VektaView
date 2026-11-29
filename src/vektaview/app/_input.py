"""Reading the mouse state the native window does not report."""
import sys


def middle_down():
    """Is the middle mouse button down right now? (Windows only; False elsewhere.) The native layer forwards only the
    left button, so Window asks the system on every mouse move instead."""
    if sys.platform != "win32":
        return False
    import ctypes
    return bool(ctypes.windll.user32.GetAsyncKeyState(0x04) & 0x8000)          # VK_MBUTTON
