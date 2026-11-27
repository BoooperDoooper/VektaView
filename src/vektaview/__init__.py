"""VektaView: interactive, animated visualizations of mathematics and physics in one desktop window."""
from .errors import Error
from .window import Window
from .systems import Axes, NumberPlane, Grid
from .objects import Dot, Circle, Ellipse, Rectangle, Polygon, Line, Arrow, Vector, Arc, Text, Label, Box
from .trace import Trace
from .sections import Section
from .functions import ParametricFunction, FunctionGraph
from .widgets import Slider, Input, Button, Checkbox, Dropdown, Readout, Playback
from .behavior import on_change, every_frame, run, play, pause, step, restart, save_image

__version__ = "0.1.0"
__all__ = [
    "Error", "Window", "Axes", "NumberPlane", "Grid", "Section",
    "Dot", "Circle", "Ellipse", "Rectangle", "Polygon", "Line", "Arrow", "Vector", "Arc", "Text", "Label", "Box",
    "Trace", "ParametricFunction", "FunctionGraph",
    "Slider", "Input", "Button", "Checkbox", "Dropdown", "Readout", "Playback",
    "on_change", "every_frame", "run", "play", "pause", "step", "restart", "save_image",
]