"""VektaView: interactive, animated visualizations of mathematics and physics in one desktop window."""
from .core.errors import Error
from .app.window import Window
from .d2.systems import Axes, NumberPlane, Grid
from .d2.polar import PolarAxes
from .d3.camera3d import Camera3D
from .d3.scene3d import Scene3D
from .d3.axes3d import Axes3D
from .d3.space3d import Space3D
from .d2.objects import Dot, Circle, Ellipse, Rectangle, Polygon, Line, Arrow, Vector, Arc, Bezier, Text, Label, Box
from .d3.objects3d import Arrow, Arrow3D, Box3D, Cone3D, Cylinder3D, Dot, Dot3D, Line, Line3D, Sphere3D
from .d3.surfaces3d import ParametricSurface3D, Polygon, Polygon3D, Surface3D
from .d3.curves3d import Bezier, Bezier3D, Vector, Vector3D
from .d2.trace import Trace
from .d3.trace3d import Trace
from .d3.fields3d import VectorField
from .d2.dots import Dots, backend as dots_backend, dots_threads
from .d3.dots3d import Dots, Dots3D
from .app.sections import Section
from .d2.functions import ParametricFunction, FunctionGraph
from .app.widgets import Slider, Input, Button, Checkbox, Dropdown, Readout, Playback
from .app.behavior import on_change, every_frame, run, play, pause, step, restart, save_image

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