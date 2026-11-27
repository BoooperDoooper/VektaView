<p align="center">
  <img src="https://raw.githubusercontent.com/BoooperDoooper/VektaView/main/src/vektaview/assets/logo.png" alt="VektaView logo" width="160">
</p>

# VektaView

[![PyPI](https://img.shields.io/pypi/v/vektaview)](https://pypi.org/project/vektaview/)
[![Python](https://img.shields.io/pypi/pyversions/vektaview)](https://pypi.org/project/vektaview/)
[![License: MIT](https://img.shields.io/pypi/l/vektaview)](https://pypi.org/project/vektaview/)

VektaView is a small Python library for building **interactive, animated visualizations of mathematics and physics in a single desktop window**. You create objects (dots, arrows, vectors, axes, graphs), connect them to widgets (sliders, checkboxes, dropdowns), and describe how they change over time. Objects appear the moment they are created: there is no separate render step.

It draws with its own CPU rasteriser into a native Windows window, so the only dependencies are NumPy and Pillow.

<!-- Add a screenshot after uploading it to the repository, using its absolute URL so PyPI can show it:
![VektaView feature tour](https://raw.githubusercontent.com/YOUR-USER/VektaView/main/docs/screenshot.png)
-->

## Features

- **Objects:** Dot, Circle, Ellipse, Rectangle, Polygon, Line, Arrow, Vector, Arc, Text, Label, Box and Trace (a path that follows a moving object).
- **Coordinate systems:** `Axes` (ticks, labels, grid, legend, log scales, equal aspect), `NumberPlane` and `Grid` (an endless plane you can drag to pan, with a Recenter button).
- **Plotting:** function graphs, parametric curves and static data with markers, clipped to the plot area.
- **Live references:** pass an object wherever a position is expected and the new object follows it, with no callback.
- **Widgets:** Slider, Input (text, float or int), Button, Checkbox, Dropdown, Readout and Playback (play, pause, step, restart), grouped into colourful cards that scroll when they don't fit.
- **Behaviour:** `on_change` for widgets (with debounce and release modes), `every_frame` for animation, `restart`, `save_image`.
- **Mouse interaction:** click, hover and drag on any object, and click on any coordinate system in its own data units.
- **Themes:** light and dark, with an optional background colour.
- **Helpful errors:** every mistake raises `vv.Error` with the problem and how to fix it.
- **Sharp on any screen:** all lengths are in device-independent pixels (DIP), so a 100 DIP circle looks the same size on every display.

## Installation

```
pip install vektaview
```

Requirements: **Windows**, Python 3.10 or newer, NumPy and Pillow (both installed automatically).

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

## Core ideas

| Topic | Rule |
| --- | --- |
| Naming | Capitalised names are objects, drawn on creation. Lowercase names are actions (`vv.run`, `vv.restart`, `axes.graph`). |
| Length unit | DIP. Sizes (radius, width, thickness, offsets) are always DIP, even inside axes. |
| Window origin | Centre of the window, x to the right, y up. |
| Angles | 0 points right, counterclockwise is positive, radians. Pass `degrees=True` for degrees. |
| Z-order | Creation order: later objects are on top. Override with `z=<number>`. |
| Shape colours | `color` is the outline, `fill` is the fill, `fill=None` means no fill. |
| Positions | A tuple, or another object (a live reference). |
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

## Objects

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

Every object also accepts `visible`, `id`, `opacity`, `z`, `draggable` (`True`, `"x"` or `"y"`), and has `.set(...)`, `.remove()`, `.position`, `.to_axes(...)`, `.to_left/.to_right/.to_top/.to_bottom(distance)`, `.on_click(fn)`, `.on_hover(fn)` and `.on_drag(fn)`.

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

## Examples

The `examples/` folder in the repository contains complete programs, including a feature tour with four switchable scenes that shows nearly everything above.

## Known limitations

- Windows only: the window, input and display layer use the Win32 API.
- Axes ranges are fixed. They do not follow the data automatically.
- On axes with unequal scales, angles in data space differ from angles on screen. Use `aspect="equal"` when true angles matter.
- 3D, spline curves, mathematical typesetting in text and tweening helpers are not included yet.

## License

MIT. See the `LICENSE` file in the repository.

