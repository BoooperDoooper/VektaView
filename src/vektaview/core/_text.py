"""Text measurement and rasterisation.

render() returns an anti-aliased coverage mask (float32, 0..1); the Painter tints and blends it.
Backends:  GdiText (Windows, the real one)  >  PilText (non-Windows test fallback)  >  EstimateText.
"""
import math
import sys
import numpy as np

_MAX_CACHE = 1024


class EstimateText:
    """Last resort: sizes only, draws nothing."""
    def measure(self, text, size, bold=False):
        lines = text.split("\n")
        return math.ceil(0.6 * size * max(len(s) for s in lines)), math.ceil(1.3 * size * len(lines))

    def render(self, text, size, bold=False):
        w, h = self.measure(text, size, bold)
        return np.zeros((h, w), np.float32)


class PilText:
    """Non-Windows fallback for tests (needs Pillow). Not used on Windows."""
    def __init__(self):
        from PIL import ImageFont
        self._ImageFont, self._fonts = ImageFont, {}

    def _font(self, size, bold):
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = self._ImageFont.load_default(size)
        return self._fonts[key]

    def measure(self, text, size, bold=False):
        f = self._font(size, bold)
        asc, desc = f.getmetrics()
        lines = text.split("\n")
        return max(1, math.ceil(max(f.getlength(s) for s in lines))), (asc + desc) * len(lines)

    def render(self, text, size, bold=False):
        from PIL import Image, ImageDraw
        f = self._font(size, bold)
        w, h = self.measure(text, size, bold)
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).multiline_text((0, 0), text, fill=255, font=f)
        return np.asarray(im, np.float32) / 255.0


class GdiText:
    """Windows GDI text: font on a memory DC, white text on a 32-bit DIB section, grayscale AA."""
    FACE = "Segoe UI"

    def __init__(self):
        import ctypes as ct
        from ctypes import wintypes as wt
        from ..platform import _win32 as w32
        self.ct, self.wt, self.w32 = ct, wt, w32
        g = self.g = ct.WinDLL("gdi32", use_last_error=True)
        class SIZE(ct.Structure):
            _fields_ = [("cx", ct.c_long), ("cy", ct.c_long)]
        self.SIZE = SIZE
        V = ct.c_void_p
        def sig(fn, res, *args):
            fn.restype, fn.argtypes = res, list(args)
        sig(g.CreateCompatibleDC, V, V)
        sig(g.DeleteDC, wt.BOOL, V)
        sig(g.CreateFontW, V, *([ct.c_int] * 13), wt.LPCWSTR)
        sig(g.SelectObject, V, V, V)
        sig(g.DeleteObject, wt.BOOL, V)
        sig(g.SetTextColor, wt.DWORD, V, wt.DWORD)
        sig(g.SetBkMode, ct.c_int, V, ct.c_int)
        sig(g.TextOutW, wt.BOOL, V, ct.c_int, ct.c_int, wt.LPCWSTR, ct.c_int)
        sig(g.GetTextExtentPoint32W, wt.BOOL, V, wt.LPCWSTR, ct.c_int, ct.POINTER(SIZE))
        sig(g.CreateDIBSection, V, V, V, wt.UINT, ct.POINTER(V), V, wt.DWORD)
        sig(g.GdiFlush, wt.BOOL)
        self._fonts = {}
        self._dc = g.CreateCompatibleDC(None)

    def _font(self, size, bold):
        key = (size, bold)
        if key not in self._fonts:
            # negative height = character height in pixels; quality 4 = ANTIALIASED_QUALITY (grayscale)
            self._fonts[key] = self.g.CreateFontW(-int(round(size)), 0, 0, 0, 700 if bold else 400,
                                                  0, 0, 0, 1, 0, 0, 4, 0, self.FACE)
        return self._fonts[key]

    def _extent(self, line, font):
        old = self.g.SelectObject(self._dc, font)
        s = self.SIZE()
        self.g.GetTextExtentPoint32W(self._dc, line, len(line), self.ct.byref(s))
        self.g.SelectObject(self._dc, old)
        return s.cx, s.cy

    def measure(self, text, size, bold=False):
        font = self._font(size, bold)
        ext = [self._extent(s, font) for s in text.split("\n")]
        return max(1, max(e[0] for e in ext)), max(1, max(e[1] for e in ext)) * len(ext)

    def render(self, text, size, bold=False):
        ct, g = self.ct, self.g
        font = self._font(size, bold)
        lines = text.split("\n")
        w, h = self.measure(text, size, bold)
        lh = h // len(lines)
        bih = self.w32.BITMAPINFOHEADER()
        bih.biSize = ct.sizeof(self.w32.BITMAPINFOHEADER)
        bih.biWidth, bih.biHeight, bih.biPlanes, bih.biBitCount = w, -h, 1, 32
        bits = ct.c_void_p()
        bmp = g.CreateDIBSection(self._dc, ct.byref(bih), 0, ct.byref(bits), None, 0)
        old_bmp = g.SelectObject(self._dc, bmp)
        old_font = g.SelectObject(self._dc, font)
        g.SetBkMode(self._dc, 1)              # TRANSPARENT
        g.SetTextColor(self._dc, 0x00FFFFFF)
        for i, line in enumerate(lines):
            if line:
                g.TextOutW(self._dc, 0, i * lh, line, len(line))
        g.GdiFlush()
        raw = (ct.c_ubyte * (w * h * 4)).from_address(bits.value)
        cov = np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., 1].astype(np.float32) / 255.0
        g.SelectObject(self._dc, old_font)
        g.SelectObject(self._dc, old_bmp)
        g.DeleteObject(bmp)
        return cov


_backend = None
_cache = {}


def _get_backend():
    global _backend
    if _backend is None:
        if sys.platform == "win32":
            try:
                _backend = GdiText()
            except Exception:
                _backend = EstimateText()
        else:
            try:
                _backend = PilText()
            except Exception:
                _backend = EstimateText()
    return _backend


def set_backend(backend):
    global _backend
    _backend = backend
    _cache.clear()


def measure(text, size, bold=False):
    key = ("m", str(text), size, bold)
    if key not in _cache:
        _cache[key] = _get_backend().measure(str(text), size, bold)
    return _cache[key]


def render(text, size, bold=False):
    """Coverage mask (h, w), float32 in [0, 1]. Cached; do not modify the returned array."""
    key = ("r", str(text), size, bold)
    if key not in _cache:
        if len(_cache) > _MAX_CACHE:
            _cache.clear()
        _cache[key] = _get_backend().render(str(text), size, bold)
    return _cache[key]