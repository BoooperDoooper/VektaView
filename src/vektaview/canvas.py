from abc import ABC, abstractmethod
import numpy as np


class Canvas(ABC):
    @abstractmethod
    def resize(self, width, height): ...
    @abstractmethod
    def clear(self, color): ...
    @abstractmethod
    def fill_rect(self, x, y, w, h, color): ...
    @abstractmethod
    def draw_image(self, image, x, y): ...


class CpuCanvas(Canvas):
    def __init__(self, width, height):
        self.resize(width, height)

    @property
    def width(self):
        return self.buffer.shape[1]

    @property
    def height(self):
        return self.buffer.shape[0]

    def resize(self, width, height):
        self.buffer = np.zeros((max(1, int(height)), max(1, int(width)), 4), np.uint8)

    @staticmethod
    def _bgra(color):
        r, g, b, *a = color
        return (b, g, r, a[0] if a else 255)

    def clear(self, color):
        self.buffer[:] = self._bgra(color)

    def fill_rect(self, x, y, w, h, color):
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.width, x + w), min(self.height, y + h)
        if x0 < x1 and y0 < y1:
            self.buffer[y0:y1, x0:x1] = self._bgra(color)

    def draw_image(self, image, x, y):
        h, w = image.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.width, x + w), min(self.height, y + h)
        if x0 >= x1 or y0 >= y1:
            return
        sub = image[y0 - y:y1 - y, x0 - x:x1 - x]
        out = self.buffer[y0:y1, x0:x1]
        out[..., 0], out[..., 1], out[..., 2] = sub[..., 2], sub[..., 1], sub[..., 0]
        out[..., 3] = sub[..., 3] if sub.shape[2] == 4 else 255