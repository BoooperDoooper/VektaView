<p align="center">
  <img src="https://raw.githubusercontent.com/BoooperDoooper/VektaView/main/src/vektaview/assets/logo.png" alt="VektaView logo" width="160">
</p>

# VektaView

[![PyPI](https://img.shields.io/pypi/v/vektaview)](https://pypi.org/project/vektaview/)
[![Python](https://img.shields.io/pypi/pyversions/vektaview)](https://pypi.org/project/vektaview/)
[![License: MIT](https://img.shields.io/pypi/l/vektaview)](https://pypi.org/project/vektaview/)

VektaView is a small Python library for building **interactive, animated visualizations of mathematics and physics in a single desktop window**, in 2D and in 3D. You create objects (dots, arrows, vectors, axes, graphs, spheres, surfaces), connect them to widgets (sliders, checkboxes, dropdowns), and describe how they change over time. Objects appear the moment they are created: there is no separate render step.

It draws with its own CPU renderers into a native Windows window. The only required dependencies are NumPy and Pillow; the 3D renderer also needs [numba](https://numba.pydata.org/) (`pip install vektaview[3d]`).

<!-- Add a screenshot after uploading it to the repository, using its absolute URL so PyPI can show it:
![VektaView feature tour](https://raw.githubusercontent.com/BoooperDoooper/VektaView/main/docs/screenshot.png)
-->

## Features

- **2D objects:** Dot, Circle, Ellipse, Rectangle, Polygon, Line, Arrow, Vector, Arc, Bezier, Text, Label, Box and Trace (a path that follows a moving object).
- **2D coordinate systems:** `Axes` (ticks, labels, grid, legend, log scales, equal aspect), `PolarAxes`, `NumberPlane` and `Grid` (an endless plane you can drag to pan, with a Recenter button).
- **3D scenes:** `Scene3D` with an orbiting camera (perspective or orthographic), `Axes3D` in cartesian, cylindrical or spherical coordinates, and `Space3D`, a clean workspace without axis numbers and letters.
- **3D objects:** Sphere3D, Box3D, Cylinder3D, Cone3D, Line3D, Arrow3D, Dot3D, Polygon3D, Bezier3D, Vector3D, Surface3D and ParametricSurface3D (with colour maps and wireframes), and `VectorField`.
- **Many points:** `Dots` and `Dots3D` draw large point clouds.
- **Plotting:** function graphs, parametric curves and static data with markers, clipped to the plot area.
- **Live references:** pass an object wherever a position is expected and the new object follows it, with no callback.
- **Widgets:** Slider, Input (text, float or int), Button, Checkbox, Dropdown, Readout and Playback (play, pause, step, restart), grouped into colourful cards that scroll when they don't fit.
- **Behaviour:** `on_change` for widgets (with debounce and release modes), `every_frame` for animation, `restart`, `save_image`.
- **Mouse interaction:** click, hover and drag on any 2D object, click on any coordinate system in its own data units, and orbit, pan and zoom in 3D.
- **Themes:** light and dark, with an optional background colour.
- **Helpful errors:** every mistake raises `vv.Error` with the problem and how to fix it.
- **Sharp on any screen:** all lengths are in device-independent pixels (DIP), so a 100 DIP circle looks the same size on every display.

## Installation

```
pip install vektaview
pip install vektaview[3d]      # adds numba, needed for 3D drawing
```

Requirements: **Windows**, Python 3.10 or newer, NumPy and Pillow (both installed automatically). Numba is optional for 2D programs.

## Quick start

An orange dot circles the origin, and an arrow follows it because it references the dot as its end point:

```python
import numpy as np
import vektaview as vv

window = vv.Window(title="Hello", width=800, height=600, theme="dark")

dot = vv.Dot((0, 0), radius=6, fill="orange")
arrow = vv.Arrow((0, 0), dot)

@vv.every_frame(fps=60)
def animate(time):
    dot.move_to((100 * np.cos(time), 100 * np.sin(time)))

vv.run()
```

A program usually has four parts, in this order:

1. **Window:** `vv.Window(...)` creates the window and makes it current.
2. **Widgets and objects:** create the controls the user changes and the things that are drawn.
3. **Behaviour:** functions decorated with `vv.on_change` and `vv.every_frame`.
4. **Run:** `vv.run()` shows the window and blocks until it is closed.

## Quick start in 3D

A sphere circles inside a 3D coordinate system and leaves a trail. Drag with the left mouse button to orbit, with the middle button to pan, and use the wheel to zoom:

```python
import numpy as np
import vektaview as vv

window = vv.Window(title="3D", theme="dark")
scene = vv.Scene3D(title="Orbit")
axes = vv.Axes3D(x_range=(-5, 5, 1), y_range=(-5, 5, 1), z_range=(0, 6, 2), grid="xy")

ball = vv.Sphere3D(position=(3, 0, 1), radius=0.4, color="cyan").to_axes(axes)
trail = vv.Trace(ball, color="orange", thickness=2)

@vv.every_frame(fps=60)
def animate(time):
    ball.move_to((3 * np.cos(time), 3 * np.sin(time), 1 + 0.5 * np.sin(2 * time)))

vv.run()
```

## Core ideas

| Topic | Rule |
| --- | --- |
| Naming | Capitalised names are objects, drawn on creation. Lowercase names are actions (`vv.run`, `vv.restart`, `axes.graph`). |
| Length unit | DIP. Sizes (radius, width, thickness, offsets) are always DIP in 2D, even inside axes. |
| Window origin | Centre of the window, x to the right, y up. |
| Angles | 0 points right, counterclockwise is positive, radians. Pass `degrees=True` for degrees. |
| Z-order | Creation order: later objects are on top. Override with `z=<number>`. |
| Shape colours | `color` is the outline, `fill` is the fill, `fill=None` means no fill. |
| Positions | A tuple, or another object (a live reference). |
| One name, two dimensions | `vv.Dot`, `vv.Line`, `vv.Arrow`, `vv.Polygon` and `vv.Trace` pick the 2D or 3D version from the number of coordinates, or from the target. |
| Errors | `vv.Error`, in the form `[vektaview] Object: problem. how to fix`. |

## Coordinate systems

`Axes`, `NumberPlane` and `Grid` are coordinate systems. Bind an object to one with `.to_axes(system)` and its positions are read in that system's data units, while its size stays in DIP. Everything bound to a system is clipped to its plot area.

```python
axes = vv.Axes(
    x_range=[0, 10, 2], y_range=[0, 6, 2], title="Bouncing ball",
    x_label="x", x_unit="m", y_label="y", y_unit="m",
    grid=True, legend="upper right",
).to_left(60).to_bottom(60)

ball = vv.Dot((5, 3), radius=8, fill="orange").to_axes(axes)
axes.on_click(lambda x, y: ball.move_to((x, y)))       # callbacks receive data units
```

- `axes.to_window((x, y))` and `axes.to_data((px, py))` convert between data units and window DIP.
- `x_scale="log"` and `y_scale="log"` give logarithmic axes (ranges are then given as powers).
- `aspect="equal"` makes one x unit and one y unit the same length on screen, so angles look right.
- `vv.NumberPlane(...)` is a grid-only system with no ticks or labels.
- `vv.Grid(spacing=40, step=1, center=(0, 0))` is an endless plane. Drag it to pan, use `pan_by`, `pan_to` and `reset_view` from code, and click the Recenter button that appears once the view has moved.

## 3D scenes

A `Scene3D` is a 3D view inside the window. Every scene has a camera, and 3D objects belong to a coordinate system inside it.

```python
scene = vv.Scene3D(title="Orbit")
axes = vv.Axes3D(x_range=(-5, 5, 1), y_range=(-5, 5, 1), z_range=(0, 6, 2), grid="xy")        # cartesian
tube = vv.Axes3D(coordinates="cylindrical", r_range=(0, 4, 1), theta_range=(0, 360, 45),
                 z_range=(0, 5, 1), angle_unit="degrees")
space = vv.Space3D(grid="xy", extent=10, spacing=1)        # a floor grid with no numbers or letters

scene.camera.set(position=(8, 8, 5), target=(0, 0, 1))
scene.camera.set(projection="orthographic")
```

- **Mouse:** left button drag orbits the camera around its target, middle button drag pans, the wheel zooms. A Reset button restores the home view.
- **Camera:** `camera.set(...)`, `orbit`, `pan`, `zoom`, `look_at`, `fit`, `reset`. The position is either `position` and `target`, or `azimuth`, `elevation` and `distance` (use `degrees=True` for degrees).
- **Coordinate systems:** `Axes3D` and `Space3D` take `coordinates="cartesian"`, `"cylindrical"` or `"spherical"`. In a curved system a point is `(r, theta, z)` or `(r, theta, phi)`.
- **Raw geometry:** `scene.points(...)`, `scene.lines(a, b, ...)` and `scene.mesh(vertices, faces, ...)` draw NumPy arrays directly, with flat shading for meshes.

| 3D object | Purpose |
| --- | --- |
| `Sphere3D(position, radius, color, resolution)` | Sphere |
| `Box3D(position, size, color, outline)` | Axis-aligned box |
| `Cylinder3D(position, radius, height, axis, color)` | Cylinder along any axis |
| `Cone3D(position, radius, height, axis, color)` | Cone along any axis |
| `Line3D(start, end, color, thickness)` | Line segment |
| `Arrow3D(start, end, color, thickness)` | Line with a cone head |
| `Dot3D(position, radius, fill, color)` | A disc a fixed number of pixels wide at a 3D point |
| `Polygon3D(points, fill, color, thickness, closed)` | Polygon in space |
| `Surface3D(function, x_range, y_range, resolution, colormap)` | Surface `z = f(x, y)` |
| `ParametricSurface3D(function, u_range, v_range, resolution, colormap)` | Surface `(x, y, z) = f(u, v)` |

3D objects accept `visible`, `id` and `opacity`, and have `.set(...)`, `.move_to(...)` and `.to_axes(...)`. `vv.Trace(target)` leaves the path of a moving 3D object, with `point`, `delay`, `head` and `max_points` options.

## Objects (2D)

| Object | Purpose |
| --- | --- |
| `Dot(position, radius, fill, color)` | A point |
| `Circle(center, radius, fill, color, thickness)` | Circle |
| `Ellipse(center, width, height, ...)` | Ellipse |
| `Rectangle(center, width, height, ..., corner_radius)` | Rectangle with optional rounded corners |
| `Polygon(points, fill, color, thickness, closed)` | Polygon or polyline |
| `Line(start, end, color, thickness, dashed)` | Line segment |
| `Arrow(start, end, color, thickness)` | Line with an arrow head |
| `Vector(start, magnitude, angle, color, thickness, degrees)` | Maths-style vector |
| `Arc(center, radius, start_angle, end_angle, ...)` | Circular arc |
| `Text(text, position, color, size)` | Text |
| `Label(text, at, offset, color, size)` | Text that follows an object |
| `Box(child, color, thickness, padding)` | Border around a text or object |
| `Trace(target, color, thickness, delay, head)` | The path a moving object leaves behind |

Every 2D object also accepts `visible`, `id`, `opacity`, `z`, `draggable` (`True`, `"x"` or `"y"`), and has `.set(...)`, `.remove()`, `.position`, `.to_axes(...)`, `.to_left/.to_right/.to_top/.to_bottom(distance)`, `.on_click(fn)`, `.on_hover(fn)` and `.on_drag(fn)`.

## Plotting

```python
axes.graph(vv.FunctionGraph(lambda x: np.sin(x)), color="gray", thickness=1.5, label="sin x")
axes.graph(vv.ParametricFunction(lambda t: (np.cos(t), np.sin(t))), range=[0, 2 * np.pi])
axes.plot(xs, ys, marker="cross", thickness=0, label="data")      # thickness=0 gives a scatter plot
```

`axes.graph(..., depends_on=[slider, ...])` re-evaluates the function whenever one of those widgets changes. `marker` can be `"dot"`, `"cross"` or `"square"`.

## Widgets and the control panel

Widgets are variables that also appear in the window. Read them with `.value`, which is a normal Python value.

```python
with vv.Section("Physics", color="#14b8a6", icon="sliders"):
    v0 = vv.Slider("v0 [m/s]", 10, 40, value=20, step=1)
    planet = vv.Dropdown("planet", {"Earth": 9.81, "Mars": 3.71}, value="Earth")

with vv.Section("Output", color="#3b82f6", icon="file"):
    status = vv.Readout("status", "ready")
    vv.Button("Save PNG", on_click=lambda: vv.save_image("out.png"))
```

- **Sections:** widgets created inside a `with vv.Section(...)` block share one card with a coloured header. Each run of widgets created outside any block gets a plain card. Sections cannot be nested. Icons: `play`, `cube`, `file`, `sliders`, `gear`, `chart`.
- **Panel position:** `vv.Window(panel="right")` (default), `"left"` or `None`.
- **Scrolling:** when the cards don't fit the window height, scroll the panel with the mouse wheel.
- **Widgets:** `Slider`, `Input(label, value, type=float|int|str)`, `Button`, `Checkbox`, `Dropdown` (a list, or a `{name: value}` dict), `Readout` and `Playback`.
- **Free placement:** any widget can be taken out of the panel with `.to_left(d)`, `.to_right(d)`, `.to_top(d)` or `.to_bottom(d)`.

## Behaviour and animation

```python
@vv.on_change(v0, planet, debounce=0.2)      # runs once at start, then when a listed widget changes
def recompute():
    ...

@vv.every_frame(fps=60)                      # receives the seconds on the animation clock
def animate(time):
    ball.move_to((time, 0))

vv.run(start_delay=1.0)
```

- `on_change(*widgets, debounce=0, on_release=False)` is meant for recomputing a solution, not for drawing.
- The animation clock reads 0 during the start delay and after every `vv.restart()`. Also available: `vv.play()`, `vv.pause()`, `vv.step(n)` and `vv.save_image(path)`.
- Update existing objects by handle (`obj.set(...)`, `obj.move_to(...)`) instead of creating new ones every frame. Objects that reference each other follow automatically.

## Themes and colours

`vv.Window(theme="light" | "dark")` sets the default background and foreground. Every object's default colour is the theme foreground. `background_color` overrides only the background (leave it out if you want the whole window to change with the theme). Colours are names (`"orange"`, `"deepskyblue"`) or hex strings (`"#ff8800"`).

## Project layout

```
src/vektaview/
    core/       errors, colours, the current window, text, PNG output, the pixel canvas
    d2/         2D objects, coordinate systems, functions, polar axes, traces, dots
    d3/         camera, software renderer, scene, 3D axes and objects, surfaces, fields, traces, dots
    paint/      the CPU painter and the drawing code of widgets, polar axes and views
    app/        window, behaviour, widgets, sections, views and input
    platform/   the native Windows window, title bar, icon and frame
```

Each layer imports only from the layers before it: `core`, then `d2` and `platform`, then `d3`, then `paint`, then `app`. Everything you need is available as `vv.<Name>`; the folders matter only if you work on the library itself.

## Examples

The `examples/` folder in the repository contains complete programs, including a feature tour with switchable scenes that shows nearly everything above.

## Development

```
pip install -e .[3d]
python -m unittest discover -s tests
```

## Known limitations

- Windows only: the window, input and display layer use the Win32 API.
- Axes ranges are fixed. They do not follow the data automatically.
- On axes with unequal scales, angles in data space differ from angles on screen. Use `aspect="equal"` when true angles matter.
- 3D drawing is software-rendered and needs numba. It has no GPU backend, textures or shadows yet.
- Spline curves, mathematical typesetting in text and tweening helpers are not included yet.

## License

MIT. See the `LICENSE` file in the repository.
