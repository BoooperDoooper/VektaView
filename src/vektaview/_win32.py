import ctypes as ct
from ctypes import wintypes as wt

user32 = ct.WinDLL("user32", use_last_error=True)
kernel32 = ct.WinDLL("kernel32", use_last_error=True)
gdi32 = ct.WinDLL("gdi32", use_last_error=True)

LRESULT = ct.c_ssize_t
WNDPROC = ct.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

WM_DESTROY, WM_SIZE, WM_PAINT, WM_CLOSE, WM_QUIT, WM_ERASEBKGND = 0x0002, 0x0005, 0x000F, 0x0010, 0x0012, 0x0014
SW_SHOWNORMAL, SW_MINIMIZE, SW_MAXIMIZE, SW_RESTORE = 1, 6, 3, 9
WS_OVERLAPPEDWINDOW = 0x00CF0000
CS_HREDRAW, CS_VREDRAW, CS_OWNDC = 0x0002, 0x0001, 0x0020
CW_USEDEFAULT = ct.c_int(0x80000000).value
IDC_ARROW = 32512
PM_REMOVE = 0x0001
COLOR_WINDOW = 5
SRCCOPY, DIB_RGB_COLORS, BI_RGB = 0x00CC0020, 0, 0
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_CHAR = 0x0200, 0x0201, 0x0202, 0x0102



class WNDCLASSEXW(ct.Structure):
    _fields_ = [
        ("cbSize", wt.UINT), ("style", wt.UINT), ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ct.c_int), ("cbWndExtra", ct.c_int),
        ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON), ("hCursor", wt.HANDLE),
        ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR),
        ("lpszClassName", wt.LPCWSTR), ("hIconSm", wt.HICON),
    ]


class PAINTSTRUCT(ct.Structure):
    _fields_ = [("hdc", wt.HDC), ("fErase", wt.BOOL), ("rcPaint", wt.RECT),
                ("fRestore", wt.BOOL), ("fIncUpdate", wt.BOOL), ("rgbReserved", ct.c_byte * 32)]


class BITMAPINFOHEADER(ct.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", ct.c_long), ("biHeight", ct.c_long),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", ct.c_long),
                ("biYPelsPerMeter", ct.c_long), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


def _sig(func, restype, *argtypes):
    func.restype, func.argtypes = restype, list(argtypes)


_sig(kernel32.GetModuleHandleW, wt.HMODULE, wt.LPCWSTR)
_sig(user32.RegisterClassExW, wt.ATOM, ct.POINTER(WNDCLASSEXW))
_sig(user32.CreateWindowExW, wt.HWND, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
     ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID)
_sig(user32.DefWindowProcW, LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
_sig(user32.ShowWindow, wt.BOOL, wt.HWND, ct.c_int)
_sig(user32.UpdateWindow, wt.BOOL, wt.HWND)
_sig(user32.DestroyWindow, wt.BOOL, wt.HWND)
_sig(user32.PostQuitMessage, None, ct.c_int)
_sig(user32.PeekMessageW, wt.BOOL, ct.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT)
_sig(user32.TranslateMessage, wt.BOOL, ct.POINTER(wt.MSG))
_sig(user32.DispatchMessageW, LRESULT, ct.POINTER(wt.MSG))
_sig(user32.LoadCursorW, wt.HANDLE, wt.HINSTANCE, ct.c_void_p)
_sig(user32.SetWindowTextW, wt.BOOL, wt.HWND, wt.LPCWSTR)
_sig(user32.IsIconic, wt.BOOL, wt.HWND)
_sig(user32.SetProcessDPIAware, wt.BOOL)
_sig(user32.InvalidateRect, wt.BOOL, wt.HWND, ct.c_void_p, wt.BOOL)
_sig(user32.BeginPaint, wt.HDC, wt.HWND, ct.POINTER(PAINTSTRUCT))
_sig(user32.EndPaint, wt.BOOL, wt.HWND, ct.POINTER(PAINTSTRUCT))
_sig(gdi32.StretchDIBits, ct.c_int, wt.HDC, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
     ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, wt.UINT, wt.DWORD)
_sig(user32.SetCapture, wt.HWND, wt.HWND)
_sig(user32.ReleaseCapture, wt.BOOL)
_sig(user32.AdjustWindowRectEx, wt.BOOL, ct.POINTER(wt.RECT), wt.DWORD, wt.BOOL, wt.DWORD)
try:
    _sig(user32.GetDpiForSystem, wt.UINT)      # Windows 10 1607 and later
except AttributeError:
    pass


def blit_bgra(hdc, buffer):
    h, w = buffer.shape[:2]
    bih = BITMAPINFOHEADER()
    bih.biSize = ct.sizeof(BITMAPINFOHEADER)
    bih.biWidth, bih.biHeight = w, -h          # negative height = top-down rows
    bih.biPlanes, bih.biBitCount, bih.biCompression = 1, 32, BI_RGB
    gdi32.StretchDIBits(hdc, 0, 0, w, h, 0, 0, w, h,
                        buffer.ctypes.data, ct.byref(bih), DIB_RGB_COLORS, SRCCOPY)