# VektaView Documentation

**Version:** 0.1 (draft specification)
**Status:** API design. Behavior described here is the intended behavior of the library.

VektaView is a Python library for building interactive, animated visualizations of mathematics and physics in a single desktop window. You create objects (dots, arrows, vectors, axes, graphs), connect them to widgets (sliders, checkboxes, dropdowns), and describe how they change over time. Objects appear when they are created; there is no separate "render" step.

---

## Contents

1. [Getting started](#1-getting-started)
2. [Core concepts](#2-core-concepts)
3. [Window](#3-window)
4. [Coordinate systems](#4-coordinate-systems)
5. [Objects](#5-objects)
6. [Functions and plotting](#6-functions-and-plotting)
7. [Widgets](#7-widgets)
8. [Behavior and animation](#8-behavior-and-animation)
9. [Common object interface](#9-common-object-interface)
10. [Themes and colors](#10-themes-and-colors)
11. [Errors](#11-errors)
12. [Complete example](#12-complete-example)
13. [Conventions summary](#13-conventions-summary)

---

## 1. Getting started

### 1.1 Installation

```
pip install vektaview
```

VektaView requires Python 3.10 or newer and `numpy`. (Packaging details are not final.)

### 1.2 First program

```python
import numpy as np
import vektaview as vv

window = vv.Window(title="Hello", width=800, height=600)

dot = vv.Dot((0, 0), radius=6, fill="orange")
arrow = vv.Arrow((0, 0), dot)

@vv.every_frame(fps=60)
def animate(time):
    dot.move_to((100 * np.cos(time), 100 * np.sin(time)))

vv.run()
```

This opens a window with an orange dot circling the origin. The arrow follows the dot automatically because it references it as its end point.

### 1.3 How a program is structured

A VektaView program has four parts, usually in this order:

1. **Window.** `vv.Window(...)` creates the window and makes it current.
2. **Widgets and objects.** Create widgets (variables the user controls) and objects (things drawn).
3. **Behavior.** Functions decorated with `@vv.on_change` and `@vv.every_frame`.
4. **Run.** `vv.run()` shows the window and blocks until it is closed.

---

## 2. Core concepts

### 2.1 Objects and actions

- **Objects** have capitalized names (`vv.Circle`, `vv.Slider`, `vv.Axes`). They are drawn automatically when created, and each object is its own handle: you keep the variable and call methods on it.
- **Actions** have lowercase names (`vv.run`, `vv.restart`, `axes.graph`). They do something and may return a handle.

### 2.2 Units

All lengths are in **DIP** (device-independent pixels, also called logical pixels). The operating system's display scale factor maps one DIP to physical pixels, so a 100 DIP circle appears about the same size on a 1080p and a 3K display. "px" in any comment or documentation means DIP. DIP is not the same as DPI (dots per inch).

Positions follow the coordinate system of the object (see section 2.3). **Sizes** (radius, width, height, thickness, label offsets) are always in DIP, even for objects bound to axes.

### 2.3 Coordinate systems

Every object lives in one coordinate system:

| System | Units | Origin | Bound with |
|---|---|---|---|
| Window (default) | DIP | center of the window, +x right, +y up | nothing |
| Axes or NumberPlane | data units | the system's own origin | `.to_axes(system)` |

The window origin is re-centered automatically when the window is resized.

Binding an object with `.to_axes(system)` makes every position (and every `Vector` magnitude) be read in that system's units. Binding does not change sizes.

### 2.4 Angles

All angles follow mathematical convention:

- 0 points horizontally right (+x).
- Positive angles are counterclockwise.
- Angles are in **radians** by default. Pass `degrees=True` to the object that takes the angle to use degrees.

### 2.5 Draw order (z-order)

Draw order is z-order. Whatever is created or drawn later appears on top. Pass `z=<number>` to any object to override (higher is on top).

### 2.6 References

Wherever an object takes a **position**, you may pass either a coordinate tuple or another object. A reference is **live**: the new object follows the referenced object whenever it moves, with no callback needed.

```python
a = vv.Dot((0, 0))
b = vv.Dot((50, 50))
line = vv.Line(a, b)          # follows both dots
```

Rules:

- A reference is resolved through screen position, so it works across coordinate systems. A window-space `Arrow` can point at a `Dot` placed in axes.
- Circular references (A follows B and B follows A) raise `vv.Error`.
- Removing an object that others reference raises `vv.Error` naming the dependent objects.

### 2.7 Current window

`vv.Window(...)` makes that window the current window for the whole program. Objects created afterwards, anywhere in the program, are drawn into it. Creating an object before any window exists raises `vv.Error` telling you to create one first.

### 2.8 Layout

Objects and widgets are positioned in window coordinates by default. `.to_left(d)`, `.to_right(d)`, `.to_top(d)` and `.to_bottom(d)` place an object so that its nearest side is `d` DIP from that side of the window. They return the object, so calls chain. Layout is resolved at `vv.run()` and on window resize, so objects never appear in the wrong place first.

`.to_left/.to_right/.to_top/.to_bottom` cannot be combined with `.to_axes(...)` on the same object, in either order; doing so raises `vv.Error`.

---

## 3. Window

### `vv.Window(title, width, height, theme, background_color, panel, icon)`

Creates the application window and makes it current. It is also the default coordinate system.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `title` | str | `"VektaView Window"` | Title bar text. |
| `width` | float | `800` | Width in DIP. |
| `height` | float | `600` | Height in DIP. |
| `theme` | `"light"` or `"dark"` | `"light"` | Sets default colors. See section 10. |
| `background_color` | color or None | `None` | Overrides only the theme background. |
| `panel` | `"right"`, `"left"`, `"bottom"` or None | `"right"` | Where widgets are stacked automatically. `None` disables the panel. |
| `icon` | `*.png` | None | Customize window icon. |

**Methods**

- `window.graph(function, range, ...)`: draw a function in window coordinates. See section 6.
- `window.draw(obj, ...)`: draw objects created with `visible=False`, in the order given.
- `window.to_window(point)`, `window.to_data(point)`: identity conversions, provided so code can treat all coordinate systems alike.

---

## 4. Coordinate systems

### 4.1 `vv.Axes`

A rectangular plot area with ticks, labels and optional grid and legend. Once drawn it is also a coordinate system: bind objects to it with `.to_axes(axes)`.

```python
axes = vv.Axes(
    x_range=[0, 45, 5], y_range=[0, 12, 2],
    title="Projectile",
    x_label="x", x_unit="m", y_label="y", y_unit="m",
    grid=True, legend="upper right",
).to_left(50).to_bottom(50)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `x_range` | `[min, max, step]` | required | Range and tick spacing of the x axis. For a log scale, values are powers (see `x_scale`). |
| `y_range` | `[min, max, step]` | required | Same for the y axis. |
| `title` | str or None | `None` | Centered above the axes. |
| `x_label`, `y_label` | str or None | `None` | Axis labels. |
| `x_unit`, `y_unit` | str or None | `None` | Shown in brackets after the label: `x [m]`. |
| `x_scale`, `y_scale` | `"linear"` or `"log"` | `"linear"` | With `"log"`, the range is given as powers: `[0, 3, 1]` spans 1 to 1000. |
| `aspect` | None or `"equal"` | `None` | With `"equal"`, one x unit and one y unit have the same length in DIP. |
| `grid` | bool | `False` | Grid lines at tick spacing. |
| `outline` | bool | `False` | Border line around the plot area. |
| `legend` | None or corner | `None` | One of `"upper right"`, `"upper left"`, `"lower right"`, `"lower left"`. Entries come from graphs created with `label=`. |
| `color` | color or None | `None` | `None` uses the theme foreground. |
| `show_ticks` | bool | `True` | Draw tick marks and tick labels. |

Plus the common object parameters (section 9).

**Methods**

| Method | Description |
|---|---|
| `axes.graph(function, range=None, color=None, thickness=1, samples=300, depends_on=None, label=None, id=None)` | Draw a `ParametricFunction` or `FunctionGraph`. Returns a handle. |
| `axes.plot(x, y, color=None, thickness=1, marker=None, label=None, id=None)` | Draw static data arrays. Returns a handle. |
| `axes.to_window((x, y))` | Convert data units to window coordinates (DIP). |
| `axes.to_data((px, py))` | Convert window coordinates (DIP) to data units. |
| `axes.on_click(fn)` | Call `fn(x, y)` with the clicked position in data units. |
| `axes.draw(obj, ...)` | Draw objects created with `visible=False` into the axes, in order. |

Graphs and bound objects are clipped to the plot rectangle.

**Note on unequal scales.** When `aspect` is `None` and the x and y scales differ, a data-space direction is not the on-screen direction. A 45 degree `Vector` bound to such axes appears steeper or flatter than 45 degrees. Use `aspect="equal"` when true on-screen angles matter. See `Vector` (section 5.8).

### 4.2 `vv.NumberPlane`

A grid-only coordinate system: no ticks and no labels. Takes the same parameters as `Axes` except the label, unit, tick and legend parameters.

```python
plane = vv.NumberPlane(x_range=[-5, 5, 1], y_range=[-5, 5, 1])
dot = vv.Dot((2, 3)).to_axes(plane)
```

It supports `.graph`, `.plot`, `.to_window`, `.to_data`, `.on_click` and `.to_axes(plane)` for bound objects.

### 4.3 Binding: `.to_axes(system)`

```python
dot = vv.Dot((3, 4)).to_axes(axes)
```

Returns the object. Positions (and `Vector` magnitudes) are then read in the system's units. Sizes stay in DIP.

---

## 5. Objects

All objects accept the **common parameters** `visible`, `id`, `opacity`, `z`, `draggable`, and have the **common interface** of section 9. Parameters below are those specific to each object.

**Color rule for shapes.** `color` is the outline color. `fill` is the fill color, and `None` means no fill. `color=None` means the theme foreground.

### 5.1 `vv.Dot(position, radius, fill, color)`

A point.

| Parameter | Default | Description |
|---|---|---|
| `position` | required | Tuple or object. |
| `radius` | `4` | DIP. |
| `fill` | same as `color` | Fill color. |
| `color` | theme foreground | Outline color. |

Method: `dot.move_to(position)` places the dot at a tuple or on another object (once, not live).

### 5.2 `vv.Circle(center, radius, fill, color, thickness)`

| Parameter | Default | Description |
|---|---|---|
| `center` | required | Tuple or object. |
| `radius` | required | DIP. |
| `fill` | `None` | No fill. |
| `color` | theme foreground | Outline. |
| `thickness` | `1` | Outline width, DIP. |

### 5.3 `vv.Ellipse(center, width, height, fill, color, thickness)`

Same as `Circle` with a `width` and `height` in DIP instead of a radius.

### 5.4 `vv.Rectangle(center, width, height, fill, color, thickness, corner_radius)`

| Parameter | Default | Description |
|---|---|---|
| `center` | required | Tuple or object. |
| `width`, `height` | required | DIP. |
| `fill` | `None` | No fill. |
| `color` | theme foreground | Outline. |
| `thickness` | `1` | DIP. |
| `corner_radius` | `0` | Rounded corners, DIP. |

### 5.5 `vv.Polygon(points, fill, color, thickness, closed)`

| Parameter | Default | Description |
|---|---|---|
| `points` | required | List of at least 2 points; each a tuple or an object. |
| `fill` | `None` | No fill. |
| `color` | theme foreground | Outline. |
| `thickness` | `1` | DIP. |
| `closed` | `True` | If `False`, a polyline with no closing segment and no fill. |

```python
vv.Polygon([(0, 0), (4, 0), (2, 3)], fill="purple", color="white").to_axes(axes)
```

### 5.6 `vv.Line(start, end, color, thickness, dashed)`

| Parameter | Default | Description |
|---|---|---|
| `start`, `end` | required | Tuple or object. |
| `color` | theme foreground | |
| `thickness` | `1` | DIP. |
| `dashed` | `False` | Dashed line. |

Update with `line.set(start=..., end=...)`.

### 5.7 `vv.Arrow(start, end, color, thickness)`

A line with an arrow head at `end`. Takes the same `start` and `end` as `Line`, tuples or object references.

```python
vv.Arrow(origin, ball, color="cyan")
```

An `Arrow` joining two moving objects follows them with no callback. Update with `arrow.set(start=..., end=...)`.

### 5.8 `vv.Vector(start, magnitude, angle, color, thickness, degrees)`

A mathematical vector, drawn like an arrow but described the way it is in mathematics: a start point, a magnitude and an angle.

| Parameter | Default | Description |
|---|---|---|
| `start` | required | Tuple or object. |
| `magnitude` | required | Length, in the vector's coordinate system. |
| `angle` | required | Direction. 0 is right, counterclockwise is positive. |
| `color` | theme foreground | |
| `thickness` | `1` | DIP. |
| `degrees` | `False` | If `True`, `angle` is in degrees. |

The tip is at `start + magnitude * (cos(angle), sin(angle))`, computed in the vector's coordinate system:

- Bound with `.to_axes(axes)`: a horizontal magnitude of 1 is 1 unit on the x axis, and a vertical magnitude of 1 is 1 unit on the y axis.
- In window space: 1 is 1 DIP.

Update with `vector.set(start=..., magnitude=..., angle=...)`, any subset.

**Magnitude must be non-negative.** To draw an axis-aligned component that can change sign, set the angle from the sign:

```python
vy_vec.set(magnitude=0.3 * abs(vy), angle=np.pi / 2 if vy >= 0 else -np.pi / 2)
```

**Unequal axis scales.** With data units, on-screen components are `(sx * m * cos(a), sy * m * sin(a))`, where `sx` and `sy` are DIP per data unit. For a velocity vector whose components are proportional to `(vx, vy)`, the arrow is exactly tangent to the drawn trajectory and equals the sum of the on-screen component arrows, but its on-screen angle is `atan((sy / sx) * tan(a))`, not `a`. Use `Axes(aspect="equal")` for true angles.

### 5.9 `vv.Arc(center, radius, start_angle, end_angle, color, thickness, degrees)`

A circular arc drawn counterclockwise from `start_angle` to `end_angle`.

| Parameter | Default | Description |
|---|---|---|
| `center` | required | Tuple or object. |
| `radius` | required | DIP, so the arc stays circular on unequal axes. |
| `start_angle`, `end_angle` | required | Screen angles; 0 is right. |
| `color` | theme foreground | |
| `thickness` | `1` | DIP. |
| `degrees` | `False` | If `True`, angles are in degrees. |

Update with `arc.set(start_angle=..., end_angle=...)`.

### 5.10 `vv.Text(text, position, color, size, id)`

Text, centered in the window by default. Assign to `.text` to change it. Font size scales with DIP.

| Parameter | Default | Description |
|---|---|---|
| `text` | required | The string. |
| `position` | `(0, 0)` | Tuple or object. |
| `color` | theme foreground | |
| `size` | `14` | Font size in DIP. |

### 5.11 `vv.Label(text, at, offset, color, size)`

Text anchored to an object or position, offset in DIP. It follows the anchor.

```python
speed_label = vv.Label("", at=ball, offset=(14, 14))
speed_label.text = "12.3 m/s"
```

`offset` is `(dx, dy)` in DIP, +x right and +y up. Unlike `Text`, a `Label` is meant to track moving objects.

### 5.12 `vv.Box(child, color, thickness, padding)`

A border around the object it wraps. The wrapped object is consumed by the `Box` and is not drawn separately. `padding` is in DIP, default `8`.

```python
readout = vv.Box(vv.Text("", id="readout")).to_top(50)
```

---

## 6. Functions and plotting

### 6.1 `vv.ParametricFunction(fn)`

Describes a curve by a parameter. `fn` maps a scalar or numpy array `t` to an `(x, y)` pair of arrays. Never drawn by itself.

```python
fn = vv.ParametricFunction(lambda t: (np.cos(t), np.sin(t)))
```

### 6.2 `vv.FunctionGraph(fn)`

Describes `y = f(x)`. `fn` maps a scalar or numpy array `x` to `y`. Never drawn by itself.

```python
fn = vv.FunctionGraph(lambda x: np.sin(x))
```

### 6.3 `<system>.graph(function, ...)`

Draws a `ParametricFunction` or `FunctionGraph` and returns a handle.

| Parameter | Default | Description |
|---|---|---|
| `function` | required | The function description. |
| `range` | the system's x range | `[min, max]` of the parameter (or x). Outside it nothing is drawn. May be a callable returning `[min, max]`. |
| `color` | theme foreground | |
| `thickness` | `1` | DIP. |
| `samples` | `300` | Evaluation points across the range. |
| `depends_on` | `None` | Widgets; the function is re-evaluated whenever any change. |
| `label` | `None` | Legend entry. |
| `id` | `None` | Unique name for finding or removing the graph. |

- `axes.graph(...)`: output is in data units, clipped to the plot rectangle.
- `window.graph(...)`: output is in window coordinates (DIP).

### 6.4 `<system>.plot(x, y, ...)`

Draws static arrays.

| Parameter | Default | Description |
|---|---|---|
| `x`, `y` | required | Equal-length sequences. |
| `color` | theme foreground | |
| `thickness` | `1` | `0` draws markers only (scatter). |
| `marker` | `None` | One of `None`, `"dot"`, `"cross"`, `"square"`. |
| `label` | `None` | Legend entry. |
| `id` | `None` | |

Arrays are fixed when drawn. Use `.set(x=..., y=...)` on the returned handle to replace them.

---

## 7. Widgets

Widgets are **variables that also appear in the window**. Each is stacked, in creation order, in the panel (`Window(panel=...)`). Read a widget with `.value`, a normal Python value usable in any numpy expression.

Widgets can be taken out of the panel and placed like objects with `.to_left(d)`, `.to_right(d)`, `.to_top(d)`, `.to_bottom(d)`.

### 7.1 `vv.Slider(label, min, max, value, step)`

| Parameter | Default | Description |
|---|---|---|
| `label` | required | Text next to the slider. |
| `min`, `max` | required | Range. |
| `value` | `min` | Starting value. |
| `step` | `1` | Increment. |

`.value` is a float.

### 7.2 `vv.Input(label, value, type)`

A text field converted to a type.

| Parameter | Default | Description |
|---|---|---|
| `label` | required | |
| `value` | required | Starting value. |
| `type` | `float` | `float`, `int` or `str`. Invalid text is rejected and the previous value is kept. |

### 7.3 `vv.Button(label, on_click)`

Calls `on_click()` when clicked.

```python
vv.Button("Save PNG", on_click=lambda: vv.save_image("out.png"))
```

### 7.4 `vv.Checkbox(label, value)`

`.value` is a bool. `value` defaults to `False`.

### 7.5 `vv.Dropdown(label, options, value)`

| Parameter | Description |
|---|---|
| `options` | A list, or a `{name: value}` dict. |
| `value` | The initially selected name. Defaults to the first option. |

- `.key` is the selected name.
- `.value` is the mapped value for a dict, or the name for a list.

```python
planet = vv.Dropdown("planet", {"Earth": 9.81, "Jupiter": 24.79}, value="Earth")
g = planet.value
```

### 7.6 `vv.Readout(label, text)`

A read-only display in the panel. Assign to `.text` to update.

### 7.7 `vv.Playback()`

A group of controls in the panel: play, pause, step and restart. They control the animation clock; the same operations are available as actions (section 8.4).

---

## 8. Behavior and animation

### 8.1 `@vv.on_change(*widgets, debounce=0, on_release=False)`

Runs the function whenever one of the listed widgets changes, and once at start. Use it for recomputing a solution, not for drawing.

| Parameter | Default | Description |
|---|---|---|
| `debounce` | `0` | Seconds to wait after the last change. |
| `on_release` | `False` | If `True`, sliders trigger only when released. |

### 8.2 `@vv.every_frame(fps)`

Runs on every animation frame and receives the seconds elapsed on the animation clock. The clock reads 0 during the start delay and after each `vv.restart()`. Update existing objects by handle; do not create new objects every frame. Objects that reference each other follow automatically and need no code here.

```python
@vv.every_frame(fps=60)
def animate(time):
    ball.move_to((time, 0))
```

### 8.3 `vv.run(start_delay=1.0)`

Shows the current window and starts the event loop. Blocks until the window is closed. The animation clock starts `start_delay` seconds after the window is shown; until then `every_frame` receives `time = 0`.

### 8.4 Clock actions

| Action | Description |
|---|---|
| `vv.restart()` | Reset the clock to 0, with no start delay. |
| `vv.play()` | Resume the clock. |
| `vv.pause()` | Stop the clock; `every_frame` keeps receiving the same time. |
| `vv.step(n=1)` | While paused, advance the clock by `n / fps` seconds. |

### 8.5 `vv.save_image(path)`

Writes the current window contents to a PNG file.

### 8.6 Mouse interaction

Any object supports `draggable`, `.on_click`, `.on_hover` and `.on_drag` (section 9). Coordinate systems support `.on_click(fn)` with the position in data units.

---

## 9. Common object interface

### Parameters (every object)

| Parameter | Default | Description |
|---|---|---|
| `visible` | `True` | If `False`, the object is created but not drawn until `<system>.draw(obj)`. |
| `id` | `None` | Unique name, for finding or removing the object later. |
| `opacity` | `1.0` | 0 transparent to 1 opaque. |
| `z` | creation order | Higher is on top. |
| `draggable` | `False` | `True`, `"x"` or `"y"`. Lets the user drag the object. |

### Methods and properties

| Name | Description |
|---|---|
| `.set(**kwargs)` | Update any constructor parameter of that object. |
| `.remove()` | Remove from the window. Raises `vv.Error` if other objects reference it. |
| `.position` | Current position as a tuple, in the object's own coordinate system. |
| `.visible` | Read or assign to show or hide. |
| `.to_axes(system)` | Bind to a coordinate system. Returns the object. |
| `.to_left(d)`, `.to_right(d)`, `.to_top(d)`, `.to_bottom(d)` | Place relative to window sides. Return the object. |
| `.on_click(fn)` | Call `fn()` on click. |
| `.on_hover(fn)` | Call `fn(is_hovering)` when the pointer enters or leaves. |
| `.on_drag(fn)` | Call `fn()` while the object is being dragged. May be used as a decorator. |

---

## 10. Themes and colors

`Window(theme=...)` selects `"light"` or `"dark"`. A theme sets the default background and foreground. Every object's default color is the theme foreground. `background_color` overrides only the background.

Colors are given as a name (`"orange"`, `"deepskyblue"`) or a hex string (`"#ff8800"`).

---

## 11. Errors

All library errors raise `vv.Error` with the form:

```
[vektaview] <Object>: <problem>. <how to fix>
```

Raised for:

- Creating an object before a window exists.
- Circular references.
- Removing an object that others reference.
- Combining `.to_axes(...)` with `.to_left/.to_right/.to_top/.to_bottom`.
- Invalid arguments (for example, a negative `Vector` magnitude).

---

## 12. Complete example

A projectile with a launch angle, initial speed and planet. It draws the velocity vector and its x and y components on the ball, the launch angle, and a draggable target.

```python
import numpy as np
import vektaview as vv

window = vv.Window(title="VektaView Projectile", width=1000, height=700, theme="dark")

v0 = vv.Slider("v0 [m/s]", 10, 40, value=20, step=1)
angle = vv.Slider("angle [deg]", 5, 85, value=45, step=5)
planet = vv.Dropdown("planet", {"Earth": 9.81, "Venus": 8.87, "Jupiter": 24.79}, value="Earth")
show_vectors = vv.Checkbox("show vectors", value=True)
show_angle = vv.Checkbox("show launch angle", value=True)
speed_readout = vv.Readout("speed", "")
vv.Playback()
vv.Button("Save PNG", on_click=lambda: vv.save_image("projectile.png"))

def trajectory(v0, angle_deg, g, n=300):
    th = np.deg2rad(angle_deg)
    T = 2 * v0 * np.sin(th) / g
    t = np.linspace(0, T, n)
    return t, v0 * np.cos(th) * t, v0 * np.sin(th) * t - 0.5 * g * t**2, T

axes = vv.Axes(
    x_range=[0, 45, 5], y_range=[0, 12, 2],
    title="Projectile", x_label="x", x_unit="m", y_label="y", y_unit="m",
    grid=True, legend="upper right",
).to_left(50).to_bottom(50)

path_fn = vv.FunctionGraph(
    lambda x: x * np.tan(np.deg2rad(angle.value))
    - planet.value * x**2 / (2 * v0.value**2 * np.cos(np.deg2rad(angle.value)) ** 2)
)
axes.graph(path_fn, range=lambda: [0, state["X"][-1]], color="gray", thickness=2,
           depends_on=[v0, angle, planet], label="trajectory")

origin = vv.Dot((0, 0), radius=4, fill="white").to_axes(axes)
ball = vv.Dot((0, 0), radius=6, fill="orange").to_axes(axes)
shadow = vv.Dot((0, 0), radius=0, visible=False).to_axes(axes)
vv.Line(ball, shadow, color="gray", dashed=True).to_axes(axes)
vv.Arrow(origin, ball, color="cyan").to_axes(axes)

velocity = vv.Vector(ball, 0, 0, color="lime", thickness=2).to_axes(axes)
vx_vec = vv.Vector(ball, 0, 0, color="red", thickness=2).to_axes(axes)
vy_vec = vv.Vector(ball, 0, np.pi / 2, color="deepskyblue", thickness=2).to_axes(axes)

launch_arc = vv.Arc(origin, radius=40, start_angle=0, end_angle=45,
                    color="yellow", thickness=2, degrees=True).to_axes(axes)
target = vv.Rectangle((35, 0), 36, 12, fill="red", color="red",
                      corner_radius=2, draggable="x").to_axes(axes)

speed_label = vv.Label("", at=ball, offset=(14, 14))
range_label = vv.Label("range", at=target, offset=(0, 18))
readout = vv.Box(vv.Text("", id="readout")).to_top(50)

state = {}

def check_hit():
    hit = abs(state["X"][-1] - target.position[0]) < 1.5
    target.set(fill="green" if hit else "red", color="green" if hit else "red")
    range_label.text = f"range {state['X'][-1]:.1f} m"

@vv.on_change(v0, angle, planet)
def recompute():
    t, X, Y, T = trajectory(v0.value, angle.value, planet.value)
    th = np.deg2rad(angle.value)
    VX = v0.value * np.cos(th) * np.ones_like(t)
    VY = v0.value * np.sin(th) - planet.value * t
    state.update(t=t, X=X, Y=Y, VX=VX, VY=VY, T=T)
    launch_arc.set(end_angle=angle.value)
    check_hit()
    vv.restart()

@vv.on_change(show_vectors, show_angle)
def toggle():
    for vec in (velocity, vx_vec, vy_vec):
        vec.visible = show_vectors.value
    launch_arc.visible = show_angle.value

@target.on_drag
def moved():
    check_hit()

@vv.every_frame(fps=60)
def animate(time):
    t = min(time, state["T"])
    i = min(int(np.searchsorted(state["t"], t)), len(state["t"]) - 1)
    x, y = state["X"][i], state["Y"][i]
    vx, vy = state["VX"][i], state["VY"][i]
    speed = float(np.hypot(vx, vy))
    ball.move_to((x, y))
    shadow.move_to((x, 0))
    velocity.set(magnitude=0.3 * speed, angle=np.arctan2(vy, vx))
    vx_vec.set(magnitude=0.3 * abs(vx), angle=0 if vx >= 0 else np.pi)
    vy_vec.set(magnitude=0.3 * abs(vy), angle=np.pi / 2 if vy >= 0 else -np.pi / 2)
    speed_label.text = f"{speed:.1f} m/s"
    speed_readout.text = f"{speed:.2f} m/s"
    readout.text = f"x={x:6.2f} m   y={y:6.2f} m   vx={vx:6.2f}   vy={vy:6.2f}"

vv.run()
```

---

## 13. Conventions summary

| Topic | Rule |
|---|---|
| Naming | Capitalized = object (drawn on creation). lowercase = action. |
| Length unit | DIP. Sizes are always DIP. |
| Window origin | Center of the window; +x right, +y up. |
| Angle | 0 is right, counterclockwise positive, radians (`degrees=True` for degrees). |
| Vector magnitude | In the vector's coordinate system (data units in axes, DIP in window). |
| Arrow vs Vector | `Arrow(start, end)` joins two points. `Vector(start, magnitude, angle)` is the maths form. |
| Shape colors | `color` is the outline, `fill` is the fill, `None` is no fill. |
| Positions | A tuple or an object (live reference). |
| Z-order | Creation order; override with `z`. |
| Errors | `vv.Error`, `[vektaview] <Object>: <problem>. <how to fix>`. |

### Known limitations of this draft

- Axes clip graphs and objects outside the plot rectangle.
- Axes ranges are fixed; they do not follow data automatically.
- On unequal axis scales, data-space angles differ from on-screen angles (use `aspect="equal"`).
- 3D, curves such as beziers and splines, math typesetting in text, and tweening helpers are not part of version 0.1.
