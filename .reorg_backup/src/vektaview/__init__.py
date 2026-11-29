"""VektaView: interactive, animated visualizations of mathematics and physics in one desktop window."""
from .errors import Error
from .window import Window
from .systems import Axes, NumberPlane, Grid
from .polar import PolarAxes
from .camera3d import Camera3D
from .scene3d import Scene3D
from .axes3d import Axes3D
from .space3d import Space3D
from .objects import Dot, Circle, Ellipse, Rectangle, Polygon, Line, Arrow, Vector, Arc, Bezier, Text, Label, Box
from .objects3d import Arrow, Arrow3D, Box3D, Cone3D, Cylinder3D, Dot, Dot3D, Line, Line3D, Sphere3D
from .surfaces3d import ParametricSurface3D, Polygon, Polygon3D, Surface3D
from .curves3d import Bezier, Bezier3D, Vector, Vector3D
from .trace import Trace
from .trace3d import Trace
from .fields3d import VectorField
from .dots import Dots, backend as dots_backend, dots_threads
from .dots3d import Dots, Dots3D
from .sections import Section
from .functions import ParametricFunction, FunctionGraph
from .widgets import Slider, Input, Button, Checkbox, Dropdown, Readout, Playback
from .behavior import on_change, every_frame, run, play, pause, step, restart, save_image

__version__ = "0.2.0"
__all__ = [
    "Error", "Window", "Camera3D", "Scene3D", "Space3D",
    "Axes", "Axes3D", "PolarAxes", "NumberPlane", "Grid", "Section", "Dots", "dots_backend", "dots_threads",
    "Dot", "Circle", "Ellipse", "Rectangle", "Polygon", "Line", "Arrow", "Vector", "Arc", "Bezier", "Text", "Label", "Box",
    "Arrow", "Arrow3D", "Box3D", "Cone3D", "Cylinder3D", "Dot", "Dot3D", "Line", "Line3D", "Sphere3D",
    "ParametricSurface3D", "Polygon", "Polygon3D", "Surface3D",
    "Dots", "Dots3D", "Bezier3D", "Vector3D", "VectorField",
    "Trace", "ParametricFunction", "FunctionGraph",
    "Slider", "Input", "Button", "Checkbox", "Dropdown", "Readout", "Playback",
    "on_change", "every_frame", "run", "play", "pause", "step", "restart", "save_image",
]