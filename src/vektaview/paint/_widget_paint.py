"""Drawing of the control panel and its widgets. Mixed into Painter; uses its primitives and to_px().

Look: neutral rounded cards on the window background; every Section is a card with a wavy, accent-coloured header.
Everything here is static between frames, so the painter's dirty-rectangle cache only redraws it when it changes.
"""
import math
import numpy as np

CARD_R = 14.0               # corner radius of cards (DIP)
ACCENT = (64, 156, 255)     # accent of widgets that belong to no Section
TEXT_SIZE, TITLE_SIZE = 12, 15
WHITE = (255, 255, 255)


def mix(a, b, t):
    return tuple(int(round(a[i] * (1 - t) + b[i] * t)) for i in range(3))


def _build_header(w, h, rgb, seed, r):
    """Gradient header block with a wavy lower edge and rounded top corners.

    Returns (img, cov): img is BGR float32 (h, w, 3), cov is the coverage (h, w); cov is 0 below the wave.
    """
    u = (np.arange(w) + 0.5) / w
    yy = (np.arange(h) + 0.5)[:, None]
    ph = 1.7 * seed
    edge = h * (0.76 + 0.075 * np.sin(2 * np.pi * 1.15 * u + ph) + 0.04 * np.sin(2 * np.pi * 2.9 * u + 2 * ph))
    cov = np.clip(edge[None, :] - yy + 0.5, 0, 1)
    dark, light = np.array(mix(rgb, (0, 0, 0), 0.45), np.float32), np.array(mix(rgb, WHITE, 0.2), np.float32)
    img = dark[None, None, :] * (1 - u)[None, :, None] + light[None, None, :] * u[None, :, None]
    img = np.broadcast_to(img, (h, w, 3)).copy()
    edge2 = h * (0.50 + 0.07 * np.sin(2 * np.pi * 0.8 * u + ph + 2.0))      # a second, lighter wave behind the title
    m2 = np.clip(edge2[None, :] - yy + 0.5, 0, 1)[:, :, None]
    img = img * (1 - 0.16 * m2) + 255.0 * 0.16 * m2
    rr = int(math.ceil(r))
    if rr > 0:
        xs, ys = (np.arange(rr) + 0.5)[None, :], (np.arange(rr) + 0.5)[:, None]
        corner = np.clip(0.5 - (np.hypot(np.maximum(r - xs, 0), np.maximum(r - ys, 0)) - r), 0, 1)
        rr = min(rr, w, h)
        cov[:rr, :rr] *= corner[:rr, :rr]
        cov[:rr, w - rr:] *= corner[:rr, :rr][:, ::-1]
    return img[:, :, ::-1].astype(np.float32), cov.astype(np.float32)


class WidgetPaint:
    # ---- palette ------------------------------------------------------------------------
    def _palette(self, w=None):
        bg, fg = tuple(self.window.background), tuple(self.window.foreground)
        section = getattr(w, "section", None)
        return {"panel": mix(bg, fg, 0.04), "field": mix(bg, fg, 0.13), "hover": mix(bg, fg, 0.21),
                "press": mix(bg, fg, 0.29), "border": mix(bg, fg, 0.30), "dim": mix(bg, fg, 0.62),
                "fg": fg, "accent": section.color if section is not None else ACCENT}

    # ---- items: (key, drawing function), drawn above the scene, in this order ----------------
    def _widget_items(self):
        win = self.window
        items = []
        if win._cards:
            items.append((-1, self._section_cards))
        for w in win.widgets:
            if w.rect is not None:
                items.append((id(w), lambda w=w: self._draw_widget(w)))
        if win._scroll_max > 0:
            items.append((-5, self._scrollbar))
        dd = win._open_dd
        if dd is not None and dd.open and dd.rect is not None:
            items.append((-2, lambda: self._dropdown_popup(dd)))
        return items

    # ---- geometry helpers -------------------------------------------------------------------
    def _px_rect(self, rect):
        l, b, w, h = rect
        x0, y0 = self.to_px(l, b + h)
        return float(x0), float(y0), float(x0) + w, float(y0) + h

    def _fill(self, x0, y0, x1, y1, color, alpha=1.0, r=0, lim=None):
        self.rrect(x0, y0, x1, y1, r, color, alpha, lim or (0, 0, self.W, self.H))

    def _stroke(self, x0, y0, x1, y1, color, thickness=1.0, r=0, lim=None):
        self.rstroke(x0, y0, x1, y1, r, thickness, color, 1.0, lim or (0, 0, self.W, self.H))

    def _label(self, s, x, y, color, anchor=(0.0, 0.5), lim=None, size=TEXT_SIZE, bold=False):
        self.text(s, x, y, size, color, 1.0, lim or (0, 0, self.W, self.H), anchor=anchor, bold=bold)

    def _scrollbar(self):
        """A thin thumb at the outer edge of the panel; drawn only while the cards do not all fit."""
        win, pal = self.window, self._palette()
        W, H, pad = win.width, win.height, win.PAD
        track = H - 2 * pad
        thumb = max(28.0, track * track / (track + win._scroll_max))
        top = H / 2 - pad - (win._scroll / win._scroll_max) * (track - thumb)      # window y of the thumb's top edge
        x0, y0 = self.to_px((W / 2 - 5) if win.panel == "right" else (-W / 2 + 2), top)
        x0, y0 = float(x0), float(y0)
        self._fill(x0, y0, x0 + 3, y0 + thumb, pal["border"], r=1.5)

    # ---- cards ---------------------------------------------------------------------------------
    def _section_cards(self):
        pal = self._palette()
        for sec, rect, titled in self.window._cards:
            x0, y0, x1, y1 = self._px_rect(rect)
            self._fill(x0, y0, x1, y1, pal["panel"], r=CARD_R)
            if titled:
                self._header(sec, x0, y0, x1)

    def _header(self, sec, x0, y0, x1):
        s, hh = self.scale, self.window.HEADER_H
        xd, yd = int(round(x0 * s)), int(round(y0 * s))
        wd, hd = int(round(x1 * s)) - xd, int(round(hh * s))
        cache = self.window.__dict__.setdefault("_img_cache", {})
        key = (wd, hd, sec.color, sec.index, round(CARD_R * s, 1))
        built = cache.get(key)
        if built is None:
            if len(cache) > 48:
                cache.clear()
            built = cache[key] = _build_header(wd, hd, sec.color, sec.index, CARD_R * s)
        self.image(key, xd, yd, built[0], built[1], 1.0, (x0, y0, x1, y0 + hh))
        cy, tx = y0 + 0.38 * hh, x0 + 16
        if sec.icon:
            self._icon(sec.icon, x0 + 26, cy)
            tx = x0 + 46
        if sec.title:
            self._label(sec.title, tx, cy, WHITE, size=TITLE_SIZE, bold=True)

    def _icon(self, name, cx, cy):
        lim, c, t = (0, 0, self.W, self.H), WHITE, 1.8

        def line(pts, closed=False):
            xs, ys = [cx + p[0] for p in pts], [cy + p[1] for p in pts]
            if closed:
                xs.append(xs[0]); ys.append(ys[0])
            self.polyline(xs, ys, t, c, 1.0, lim)
        if name == "play":
            line([(-5, -7), (-5, 7), (7, 0)], closed=True)
        elif name == "cube":
            line([(0, -9), (8, -4.5), (8, 4.5), (0, 9), (-8, 4.5), (-8, -4.5)], closed=True)
            line([(-8, -4.5), (0, 0), (8, -4.5)])
            line([(0, 0), (0, 9)])
        elif name == "file":
            line([(-6, -9), (2, -9), (7, -4), (7, 9), (-6, 9)], closed=True)
            line([(2, -9), (2, -4), (7, -4)])
        elif name == "sliders":
            for y, x in ((-6, -3), (0, 4), (6, -1)):
                line([(-8, y), (8, y)])
                self.disc(cx + x, cy + y, 3, c, 1.0, lim)
        elif name == "gear":
            self.ring(cx, cy, 6, t, c, 1.0, lim)
            for k in range(8):
                a = k * math.pi / 4
                line([(7 * math.cos(a), 7 * math.sin(a)), (10 * math.cos(a), 10 * math.sin(a))])
        elif name == "chart":
            line([(-8, -8), (-8, 8), (8, 8)])
            line([(-4, 3), (0, -2), (3, 1), (7, -6)])

    # ---- widgets ---------------------------------------------------------------------------------
    def _draw_widget(self, w):
        getattr(self, "_w_" + type(w).__name__.lower())(w, self._palette(w), self._px_rect(w.rect))

    def _w_slider(self, w, pal, box):
        x0, y0, x1, y1 = box
        self._label(w.label, x0 + 2, y0 + 10, pal["fg"])
        self._label(f"{w.value:g}", x1 - 2, y0 + 10, pal["dim"], anchor=(1.0, 0.5))
        xa, xb, yt = x0 + w.PAD, x1 - w.PAD, y1 - 16
        xv = xa + w.fraction * (xb - xa)
        lim = (0, 0, self.W, self.H)
        self.polyline([xa, xb], [yt, yt], 4, pal["border"], 1.0, lim)
        if xv > xa:
            self.polyline([xa, xv], [yt, yt], 4, pal["accent"], 1.0, lim)
        thumb = mix(pal["accent"], WHITE, 0.3) if (w.pressed or w.hover) else mix(pal["accent"], WHITE, 0.12)
        self.disc(xv, yt, 8 if w.pressed else 7.5, thumb, 1.0, lim)

    def _field_box(self, x0, y0, x1, y1):
        return x0 + 1, y0 + 20, x1 - 1, y1 - 2

    def _w_input(self, w, pal, box):
        x0, y0, x1, y1 = box
        self._label(w.label, x0 + 2, y0 + 10, pal["fg"])
        fx0, fy0, fx1, fy1 = self._field_box(*box)
        self._fill(fx0, fy0, fx1, fy1, pal["field"], r=7)
        if w.focused:
            self._stroke(fx0, fy0, fx1, fy1, pal["accent"], 1.5, r=7)
        lim = (int(fx0) + 2, int(fy0), int(fx1) - 2, int(fy1))
        self._label(w.text, fx0 + 10, (fy0 + fy1) / 2, pal["fg"], lim=lim)
        if w.focused:
            from ..core import _text
            cx = fx0 + 10 + _text.measure(w.text, TEXT_SIZE)[0] + 1 if w.text else fx0 + 10
            self.polyline([cx, cx], [fy0 + 6, fy1 - 6], 1, pal["fg"], 1.0, lim)

    def _w_button(self, w, pal, box):
        x0, y0, x1, y1 = box
        fill = pal["press"] if w.pressed else (pal["hover"] if w.hover else pal["field"])
        self._fill(x0 + 1, y0 + 4, x1 - 1, y1 - 4, fill, r=(y1 - y0 - 8) / 2)
        self._label(w.label, (x0 + x1) / 2, (y0 + y1) / 2, pal["fg"], anchor=(0.5, 0.5), size=13)

    def _w_checkbox(self, w, pal, box):
        x0, y0, x1, y1 = box
        cy = (y0 + y1) / 2
        bx0, by0 = x0 + 3, cy - 8
        lim = (0, 0, self.W, self.H)
        if w.value:
            self._fill(bx0, by0, bx0 + 16, by0 + 16, pal["accent"], r=4)
            self.polyline([bx0 + 3.5, bx0 + 7, bx0 + 12.5], [cy, cy + 3.5, cy - 3.5], 2, WHITE, 1.0, lim)
        else:
            self._fill(bx0, by0, bx0 + 16, by0 + 16, pal["hover"] if w.hover else pal["field"], r=4)
        self._label(w.label, bx0 + 26, cy, pal["fg"])

    def _w_dropdown(self, w, pal, box):
        x0, y0, x1, y1 = box
        self._label(w.label, x0 + 2, y0 + 10, pal["fg"])
        fx0, fy0, fx1, fy1 = self._field_box(*box)
        self._fill(fx0, fy0, fx1, fy1, pal["hover"] if w.hover else pal["field"], r=8)
        if w.open:
            self._stroke(fx0, fy0, fx1, fy1, pal["accent"], 1.5, r=8)
        lim = (int(fx0) + 2, int(fy0), int(fx1) - 22, int(fy1))
        self._label(str(w.key), fx0 + 10, (fy0 + fy1) / 2, pal["fg"], lim=lim)
        cx, cy = fx1 - 14, (fy0 + fy1) / 2
        self.polygon([cx - 4, cx + 4, cx], [cy - 2, cy - 2, cy + 3], pal["dim"], 1.0, (0, 0, self.W, self.H))

    def _dropdown_popup(self, w):
        pal = self._palette(w)
        x0, y0, x1, y1 = self._px_rect(w.popup_rect())
        self._fill(x0, y0, x1, y1, pal["field"], r=8)
        self._stroke(x0, y0, x1, y1, pal["accent"], 1.5, r=8)
        lim = (int(x0), int(y0), int(x1), int(y1))
        for i, name in enumerate(w.options):
            ry0, ry1 = y0 + i * w.ROW_H, y0 + (i + 1) * w.ROW_H
            if i == w.hover_row:
                self._fill(x0 + 3, ry0 + 1, x1 - 3, ry1 - 1, pal["accent"], 0.4, r=5, lim=lim)
            self._label(str(name), x0 + 10, (ry0 + ry1) / 2, pal["fg"], lim=lim)
            if name == w.key:
                self.polygon([x1 - 16, x1 - 10, x1 - 13], [(ry0 + ry1) / 2 - 3, (ry0 + ry1) / 2 - 3, (ry0 + ry1) / 2 + 3],
                             pal["accent"], 1.0, lim)

    def _w_readout(self, w, pal, box):
        x0, y0, x1, y1 = box
        self._label(w.label, x0 + 2, y0 + 10, pal["dim"])
        lim = (int(x0), int(y0), int(x1), int(y1))
        self._label(w.text, x0 + 2, y0 + 28, pal["fg"], lim=lim, size=13)

    def _w_playback(self, w, pal, box):
        playing = w.window.clock.playing
        lim = (0, 0, self.W, self.H)
        for name, rect in w.buttons():
            bx0, by0, bx1, by1 = self._px_rect(rect)
            active = (name == "play" and playing) or (name == "pause" and not playing)
            fill = pal["press"] if w.pressed == name else (pal["hover"] if w.hover_btn == name else pal["field"])
            if active:
                fill = pal["accent"] if w.pressed != name else mix(pal["accent"], (0, 0, 0), 0.2)
            self._fill(bx0, by0, bx1, by1, fill, r=(by1 - by0) / 2)
            cx, cy, c = (bx0 + bx1) / 2, (by0 + by1) / 2, WHITE if active else pal["fg"]
            if name == "play":
                self.polygon([cx - 4, cx - 4, cx + 6], [cy - 6, cy + 6, cy], c, 1.0, lim)
            elif name == "pause":
                for dx in (-6, 2):
                    self.polygon([cx + dx, cx + dx + 4, cx + dx + 4, cx + dx], [cy - 6, cy - 6, cy + 6, cy + 6], c, 1.0, lim)
            elif name == "step":
                self.polygon([cx - 6, cx - 6, cx + 3], [cy - 6, cy + 6, cy], c, 1.0, lim)
                self.polygon([cx + 4, cx + 7, cx + 7, cx + 4], [cy - 6, cy - 6, cy + 6, cy + 6], c, 1.0, lim)
            else:
                self.polygon([cx - 7, cx - 4, cx - 4, cx - 7], [cy - 6, cy - 6, cy + 6, cy + 6], c, 1.0, lim)
                self.polygon([cx + 6, cx + 6, cx - 3], [cy - 6, cy + 6, cy], c, 1.0, lim)