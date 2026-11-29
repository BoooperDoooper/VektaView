import ctypes as ct
import time
from ctypes import wintypes as wt
from . import _win32 as w

_windows = {}
_class_registered = False
CLASS_NAME = "VektaViewWindow"

WM_ENTERSIZEMOVE, WM_EXITSIZEMOVE, WM_TIMER, WM_MOUSEWHEEL = 0x0231, 0x0232, 0x0113, 0x020A
SETTLE_TIMER = 1
SETTLE_MS = 150          # re-render at full quality when the mouse pauses this long; None = only on release

w.user32.SetTimer.argtypes = [wt.HWND, ct.c_size_t, wt.UINT, ct.c_void_p]
w.user32.SetTimer.restype = ct.c_size_t
w.user32.KillTimer.argtypes = [wt.HWND, ct.c_size_t]

_user32 = ct.WinDLL("user32", use_last_error=True)
_user32.ScreenToClient.argtypes = [wt.HWND, ct.POINTER(wt.POINT)]
_gdi32 = ct.WinDLL("gdi32", use_last_error=True)
_gdi32.SetStretchBltMode.argtypes = [wt.HDC, ct.c_int]
_gdi32.StretchDIBits.argtypes = [wt.HDC, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                                 ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, wt.UINT, wt.DWORD]


class _BMIH(ct.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG),
                ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


def _wndproc(hwnd, msg, wparam, lparam):
    win = _windows.get(hwnd)
    if win is not None:
        if msg == w.WM_ERASEBKGND:
            return 1
        if msg == w.WM_SIZE:
            win._width, win._height = lparam & 0xFFFF, (lparam >> 16) & 0xFFFF
            if win._live:
                if SETTLE_MS:
                    w.user32.SetTimer(hwnd, SETTLE_TIMER, SETTLE_MS, None)   # restarts the countdown
                w.user32.InvalidateRect(hwnd, None, False)
            else:
                win._apply_size()
            return 0
        if msg == WM_ENTERSIZEMOVE:
            win._live = True
            win._modal_since = time.perf_counter()
            return 0
        if msg == WM_EXITSIZEMOVE:
            win._live = False
            win._end_modal()
            w.user32.KillTimer(hwnd, SETTLE_TIMER)
            win._apply_size()
            return 0
        if msg == WM_TIMER and wparam == SETTLE_TIMER:
            w.user32.KillTimer(hwnd, SETTLE_TIMER)
            win._apply_size()                      # full render while the mouse is paused, still dragging
            return 0
        if msg == w.WM_PAINT:
            draft = win._live and win.on_draft and (win._width, win._height) != win._applied
            ps = w.PAINTSTRUCT()
            hdc = w.user32.BeginPaint(hwnd, ct.byref(ps))
            callback = win.on_draft if draft else win.on_paint
            if callback:
                callback(hdc)
            w.user32.EndPaint(hwnd, ct.byref(ps))
            return 0
        if msg == w.WM_CLOSE:
            if win.on_close is None or win.on_close() is not False:
                w.user32.DestroyWindow(hwnd)
            return 0
        if msg == w.WM_DESTROY:
            _windows.pop(hwnd, None)
            win._hwnd = None
            w.user32.PostQuitMessage(0)
            return 0
        if msg in (w.WM_MOUSEMOVE, w.WM_LBUTTONDOWN, w.WM_LBUTTONUP):
            x = ct.c_short(lparam & 0xFFFF).value
            y = ct.c_short((lparam >> 16) & 0xFFFF).value
            kind = {w.WM_MOUSEMOVE: "move", w.WM_LBUTTONDOWN: "down", w.WM_LBUTTONUP: "up"}[msg]
            if msg == w.WM_LBUTTONDOWN:
                w.user32.SetCapture(hwnd)          # keep receiving events while dragging outside the window
            elif msg == w.WM_LBUTTONUP:
                w.user32.ReleaseCapture()
            if win.on_mouse:
                win.on_mouse(kind, x, y)
            return 0
        if msg == WM_MOUSEWHEEL:
            if win.on_wheel:
                pt = wt.POINT(ct.c_short(lparam & 0xFFFF).value, ct.c_short((lparam >> 16) & 0xFFFF).value)   # screen coordinates
                _user32.ScreenToClient(hwnd, ct.byref(pt))
                notches = ct.c_short((wparam >> 16) & 0xFFFF).value / 120.0       # +1 per notch away from the user
                win.on_wheel(pt.x, pt.y, notches)
            return 0
        if msg == w.WM_CHAR:
            if win.on_char:
                win.on_char(wparam)
            return 0
    return w.user32.DefWindowProcW(hwnd, msg, wparam, lparam)


_WNDPROC_REF = w.WNDPROC(_wndproc)   # module-level: must outlive every window


def _register_class():
    global _class_registered
    if _class_registered:
        return
    wc = w.WNDCLASSEXW()
    wc.cbSize = ct.sizeof(w.WNDCLASSEXW)
    wc.style = w.CS_HREDRAW | w.CS_VREDRAW | w.CS_OWNDC
    wc.lpfnWndProc = _WNDPROC_REF
    wc.hInstance = w.kernel32.GetModuleHandleW(None)
    wc.hCursor = w.user32.LoadCursorW(None, w.IDC_ARROW)
    wc.hbrBackground = ct.cast(w.COLOR_WINDOW + 1, wt.HBRUSH)
    wc.lpszClassName = CLASS_NAME
    if not w.user32.RegisterClassExW(ct.byref(wc)):
        raise ct.WinError(ct.get_last_error())
    _class_registered = True


class NativeWindow:
    """Thin wrapper over one Win32 window. Knows nothing about objects or widgets."""

    def __init__(self, title="VektaView", width=800, height=600):
        """width and height are the size of the drawable (client) area in DIP."""
        self.on_close = self.on_resize = self.on_paint = None
        self.on_mouse = self.on_char = self.on_wheel = None
        self._modal_since, self._modal_total = None, 0.0     # time spent in Windows' blocking resize / move loop

        w.user32.SetProcessDPIAware()                     # must run before any window exists
        try:
            self.scale = max(1.0, w.user32.GetDpiForSystem() / 96.0)    # device pixels per DIP
        except (AttributeError, OSError):                 # Windows older than 10 (1607)
            self.scale = 1.0
        self._width, self._height = round(width * self.scale), round(height * self.scale)

        rect = wt.RECT(0, 0, self._width, self._height)   # client size in device pixels
        w.user32.AdjustWindowRectEx(ct.byref(rect), w.WS_OVERLAPPEDWINDOW, False, 0)
        outer_w, outer_h = rect.right - rect.left, rect.bottom - rect.top

        self.on_draft = None
        self._live = False
        self._applied = (self._width, self._height)

        _register_class()
        self._hwnd = w.user32.CreateWindowExW(
            0, CLASS_NAME, title, w.WS_OVERLAPPEDWINDOW, w.CW_USEDEFAULT, w.CW_USEDEFAULT,
            outer_w, outer_h, None, None, w.kernel32.GetModuleHandleW(None), None)
        if not self._hwnd:
            raise ct.WinError(ct.get_last_error())
        _windows[self._hwnd] = self

    @property
    def is_open(self):
        return self._hwnd is not None

    @property
    def is_minimized(self):
        return bool(self.is_open and w.user32.IsIconic(self._hwnd))

    def show(self):
        w.user32.ShowWindow(self._hwnd, w.SW_SHOWNORMAL)
        w.user32.UpdateWindow(self._hwnd)

    def minimize(self): w.user32.ShowWindow(self._hwnd, w.SW_MINIMIZE)
    def maximize(self): w.user32.ShowWindow(self._hwnd, w.SW_MAXIMIZE)
    def restore(self): w.user32.ShowWindow(self._hwnd, w.SW_RESTORE)

    def close(self):
        if self.is_open:
            w.user32.DestroyWindow(self._hwnd)

    def set_title(self, text):
        w.user32.SetWindowTextW(self._hwnd, text)

    def invalidate(self):
        if self.is_open:
            w.user32.InvalidateRect(self._hwnd, None, False)

    def present(self, hdc, canvas):
        w.blit_bgra(hdc, canvas.buffer)

    def _end_modal(self):
        if self._modal_since is not None:
            self._modal_total += time.perf_counter() - self._modal_since
            self._modal_since = None

    def take_modal_seconds(self):
        """Seconds spent in the resize / move loop since the last call (the main loop must not count them as animation time)."""
        total, self._modal_total = self._modal_total, 0.0
        return total

    def pump(self):
        msg = wt.MSG()
        while w.user32.PeekMessageW(ct.byref(msg), None, 0, 0, w.PM_REMOVE):
            if msg.message == w.WM_QUIT:
                return False
            w.user32.TranslateMessage(ct.byref(msg))
            w.user32.DispatchMessageW(ct.byref(msg))
        return True

    def _apply_size(self):
        """Tell the application the final client size, then repaint at full quality."""
        self._applied = (self._width, self._height)
        if self.on_resize:
            self.on_resize(*self._applied)
        self.invalidate()

    def present_stretched(self, hdc, canvas):
        """Cheap draft: stretch the last rendered frame to the current client size."""
        buf = canvas.buffer
        h, wd = buf.shape[:2]
        bmi = _BMIH(ct.sizeof(_BMIH), wd, -h, 1, 32, 0, 0, 0, 0, 0, 0)       # negative height = top-down
        _gdi32.SetStretchBltMode(hdc, 3)                                      # COLORONCOLOR: fastest
        _gdi32.StretchDIBits(hdc, 0, 0, self._width, self._height, 0, 0, wd, h,
                             buf.ctypes.data_as(ct.c_void_p), ct.byref(bmi), 0, 0x00CC0020)