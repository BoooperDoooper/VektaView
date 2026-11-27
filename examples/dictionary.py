import numpy as np
import vektaview as vv

# ================================================================ rules (summary)
# Names: Capitalized = objects (drawn on creation). lowercase = actions.
# Units: lengths in DIP. Positions/sizes: positions follow the object's coordinate system,
#        sizes (radius, width, height, thickness, offset) are always DIP.
# Angles: 0 = right (+x), counterclockwise positive, radians; pass degrees=True for degrees.
# Z-order: creation order, later is on top; override with z=<number> (higher is on top).
# References: any position argument accepts a tuple or an object (live follow, cross-system,
#        circular references and removing a referenced object raise errors).
# Common to ALL objects: visible, id, opacity, z, .set(...), .remove(), .position,
#        .to_axes(axes), .to_left/.to_right/.to_top/.to_bottom(d),
#        .on_click(fn), .on_hover(fn), draggable=False|True|"x"|"y", .on_drag(fn).
# Errors: all raise vv.Error with "[vektaview] <Object>: <problem>. <how to fix>".
# Themes: "light" / "dark" set defaults for every object; background_color overrides only
#        the background. Every new object's default color is the theme foreground.



# ================================================================ window and widgets
window = vv.Window(
    title="VektaView Projectile", width=1000, height=700,
    theme="dark", panel="right",
)

v0 = vv.Slider("v0 [m/s]", 10, 40, value=20, step=1)
angle = vv.Slider("angle [deg]", 5, 85, value=45, step=5)

# vv.Dropdown(label, options, value): options is a list or a {name: value} dict.
#   .key is the selected name, .value is the mapped value (or the name for a list).
planet = vv.Dropdown("planet", {"Earth": 9.81, "Venus": 8.87, "Jupiter": 24.79}, value="Earth")

# vv.Checkbox(label, value): .value is a bool.
show_vectors = vv.Checkbox("show vectors", value=True)
show_angle = vv.Checkbox("show launch angle", value=True)

# vv.Readout(label, text): read-only widget in the panel; assign .text to update.
speed_readout = vv.Readout("speed", "")

# vv.Playback(): play / pause / step / restart buttons controlling the animation clock.
#   Also available as actions: vv.play(), vv.pause(), vv.step(n=1), vv.restart().
#   step advances the clock by n frames (n / fps seconds) while paused.
vv.Playback()

vv.Button("Save PNG", on_click=lambda: vv.save_image("projectile.png"))
# vv.save_image(path): writes the current window contents to a PNG.



# ================================================================ pure functions
def trajectory(v0, angle_deg, g, n=300):
    th = np.deg2rad(angle_deg)
    T = 2 * v0 * np.sin(th) / g
    t = np.linspace(0, T, n)
    return t, v0 * np.cos(th) * t, v0 * np.sin(th) * t - 0.5 * g * t**2, T



# ================================================================ display
# Axes options added:
#   x_scale / y_scale: "linear" (default) or "log" (ranges then give powers: [1, 1000, 10])
#   aspect:  None (default, fill the area) or "equal" (1 x unit and 1 y unit have the same DIP length)
#   legend:  None (default) or a corner: "upper right", "upper left", "lower right", "lower left"
axes = vv.Axes(
    x_range=[0, 45, 5], y_range=[0, 12, 2],
    title="Projectile",
    x_label="x", x_unit="m", y_label="y", y_unit="m",
    grid=True, legend="upper right",
    x_scale="linear", y_scale="linear", aspect=None,
).to_left(50).to_bottom(50)

# Grid-only coordinate system (no ticks, no labels), same arguments minus the labels:
#   plane = vv.NumberPlane(x_range=[-5, 5, 1], y_range=[-5, 5, 1])
# It is a coordinate system like Axes: .graph(), .plot(), .to_axes(plane), conversions.

# Coordinate conversion, on any coordinate system (axes, NumberPlane, window):
#   axes.to_window((x, y))   data units -> window coordinates (DIP)
#   axes.to_data((px, py))   window coordinates (DIP) -> data units
# Mouse callbacks on a coordinate system receive the position in its own units:
#   axes.on_click(lambda x, y: ...)

# Curves:
#   vv.ParametricFunction(lambda s: (x(s), y(s)))   curve described by a parameter
#   vv.FunctionGraph(lambda x: y)                   y = f(x), x over the range
#   axes.graph(fn, range, color, thickness, samples, depends_on, label, id)   draws either
#   axes.plot(x_array, y_array, color, thickness, marker, label, id)          static data
#       marker: None (line only), "dot", "cross", "square"; marker=... with thickness=0 gives a scatter plot
#   label=... adds the entry to the axes legend.
path_fn = vv.FunctionGraph(
    lambda x: x * np.tan(np.deg2rad(angle.value))
    - planet.value * x**2 / (2 * v0.value**2 * np.cos(np.deg2rad(angle.value)) ** 2)
)
path = axes.graph(
    path_fn,
    range=lambda: [0, state["X"][-1]],
    color="gray", thickness=2, samples=300,
    depends_on=[v0, angle, planet], label="trajectory", id="path",
)

origin = vv.Dot((0, 0), radius=4, fill="white", color="white").to_axes(axes)
ball = vv.Dot((0, 0), radius=6, fill="orange", color="orange", id="ball").to_axes(axes)
shadow = vv.Dot((0, 0), radius=0, visible=False).to_axes(axes)     # ground point under the ball


# vv.Line(start, end, color, thickness, dashed): start/end are tuples or objects.
drop_line = vv.Line(ball, shadow, color="gray", thickness=1, dashed=True).to_axes(axes)

# vv.Arrow(start, end, color, thickness): arrow between two points.
position_arrow = vv.Arrow(origin, ball, color="cyan", thickness=1).to_axes(axes)

# vv.Vector(start, magnitude, angle, color, thickness, degrees): maths-style vector.
velocity = vv.Vector(ball, magnitude=0, angle=0, color="lime", thickness=2).to_axes(axes)
vx_vec = vv.Vector(ball, magnitude=0, angle=0, color="red", thickness=2).to_axes(axes)
vy_vec = vv.Vector(ball, magnitude=0, angle=np.pi / 2, color="deepskyblue", thickness=2).to_axes(axes)

# vv.Arc(center, radius, start_angle, end_angle, color, thickness, degrees):
#   radius in DIP; counterclockwise from start_angle to end_angle (0 = right).
launch_arc = vv.Arc(origin, radius=40, start_angle=0, end_angle=45,
                    color="yellow", thickness=2, degrees=True).to_axes(axes)

# vv.Rectangle(center, width, height, fill, color, thickness, corner_radius): width/height in DIP.
#   draggable="x" restricts dragging to the x direction.
target = vv.Rectangle((35, 0), width=36, height=12, fill="red", color="red",
                      corner_radius=2, draggable="x").to_axes(axes)

# vv.Polygon(points, fill, color, thickness, closed): points are tuples or objects.
flag = vv.Polygon([(0, 0), (4, 0), (2, 3)], fill="purple", color="white", thickness=1).to_axes(axes)

# vv.Label(text, at, offset, color): text anchored to an object (or position) with a DIP offset.
speed_label = vv.Label("", at=ball, offset=(14, 14), color="white")
range_label = vv.Label("range", at=target, offset=(0, 18), color="white")

readout = vv.Box(vv.Text("", color="white", id="readout")).to_top(50)



# ================================================================ behavior
state = {}

def check_hit():
    hit = abs(state["X"][-1] - target.position[0]) < 1.5
    target.set(fill="green" if hit else "red", color="green" if hit else "red")
    range_label.text = f"range {state['X'][-1]:.1f} m"

@vv.on_change(v0, angle, planet)
def recompute():
    g = planet.value
    t, X, Y, T = trajectory(v0.value, angle.value, g)
    th = np.deg2rad(angle.value)
    VX = v0.value * np.cos(th) * np.ones_like(t)
    VY = v0.value * np.sin(th) - g * t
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