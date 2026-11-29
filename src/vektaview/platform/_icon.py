"""Window icon (title bar, taskbar, Alt+Tab) from the packaged logo, or from any image file you pass."""
import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path

import numpy as np

WM_SETICON, ICON_SMALL, ICON_BIG = 0x0080, 0, 1
SM_CXICON, SM_CXSMICON = 11, 49
LOGO = Path(__file__).parent / "assets" / "logo.png"     # shipped inside the package (see pyproject package-data)


def load_image(path):
    """Read any image Pillow understands and return a square RGBA array ready to be scaled into icons.

    - An image without transparency (for example a JPG) gets its white outer background removed.
    - Transparent or white margins are trimmed, then the logo is centred on a square with a small border.
    """
    from PIL import Image, ImageDraw
    im = Image.open(path).convert("RGBA")
    if im.getchannel("A").getextrema()[0] == 255:                      # opaque: knock out the background from the corners
        w, h = im.size
        for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if sum(im.getpixel(corner)[:3]) > 700:                      # near white
                ImageDraw.floodfill(im, corner, (255, 255, 255, 0), thresh=60)
    box = im.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
    if box:
        im = im.crop(box)
    side = int(round(max(im.size) * 1.08))
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return np.asarray(square, np.uint8)


def resized(rgba, size):
    from PIL import Image
    return np.asarray(Image.fromarray(rgba, "RGBA").resize((size, size), Image.LANCZOS), np.uint8)


class _BITMAPINFOHEADER(ct.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                ("biClrImportant", wt.DWORD)]


class _ICONINFO(ct.Structure):
    _fields_ = [("fIcon", wt.BOOL), ("xHotspot", wt.DWORD), ("yHotspot", wt.DWORD),
                ("hbmMask", wt.HBITMAP), ("hbmColor", wt.HBITMAP)]


def _apis():
    user32, gdi32 = ct.WinDLL("user32", use_last_error=True), ct.WinDLL("gdi32", use_last_error=True)
    user32.GetDC.argtypes, user32.GetDC.restype = [wt.HWND], wt.HDC
    user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
    user32.CreateIconIndirect.argtypes, user32.CreateIconIndirect.restype = [ct.POINTER(_ICONINFO)], wt.HICON
    user32.SendMessageW.argtypes, user32.SendMessageW.restype = [wt.HWND, wt.UINT, wt.WPARAM, ct.c_ssize_t], ct.c_ssize_t
    user32.GetSystemMetrics.argtypes = [ct.c_int]
    gdi32.CreateDIBSection.argtypes = [wt.HDC, ct.c_void_p, wt.UINT, ct.POINTER(ct.c_void_p), wt.HANDLE, wt.DWORD]
    gdi32.CreateDIBSection.restype = wt.HBITMAP
    gdi32.CreateBitmap.argtypes = [ct.c_int, ct.c_int, wt.UINT, wt.UINT, ct.c_void_p]
    gdi32.CreateBitmap.restype = wt.HBITMAP
    gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
    return user32, gdi32


def _hicon(user32, gdi32, rgba):
    h, w = rgba.shape[:2]
    bmi = _BITMAPINFOHEADER(ct.sizeof(_BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)     # top-down 32-bit BGRA
    bits = ct.c_void_p()
    dc = user32.GetDC(None)
    color = gdi32.CreateDIBSection(dc, ct.byref(bmi), 0, ct.byref(bits), None, 0)
    user32.ReleaseDC(None, dc)
    bgra = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])
    ct.memmove(bits, bgra.ctypes.data, bgra.nbytes)
    mask = gdi32.CreateBitmap(w, h, 1, 1, ct.create_string_buffer(((w + 15) // 16 * 2) * h))      # ignored: the colour bitmap has alpha
    handle = user32.CreateIconIndirect(ct.byref(_ICONINFO(True, 0, 0, mask, color)))
    gdi32.DeleteObject(color)
    gdi32.DeleteObject(mask)
    return handle


def set_window_icon(hwnd, source=None):
    """Give the window an icon: `source` is an image path, or None for the packaged logo. Returns True on success."""
    try:
        path = Path(source) if source else LOGO
        if not path.is_file():
            return False
        base = load_image(path)
        user32, gdi32 = _apis()
        small, big = user32.GetSystemMetrics(SM_CXSMICON), user32.GetSystemMetrics(SM_CXICON)    # DPI-aware sizes
        for kind, size in ((ICON_SMALL, small), (ICON_BIG, big)):                                # small first, then big
            handle = _hicon(user32, gdi32, resized(base, size))
            if not handle:
                return False
            user32.SendMessageW(hwnd, WM_SETICON, kind, handle)
        return True
    except (AttributeError, OSError):
        return False


def set_taskbar_identity(app_id="VektaView.App"):
    """Without its own identity, a window run by python.exe is grouped under Python's taskbar icon."""
    try:
        ct.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except (AttributeError, OSError):
        pass