"""VektaView in one small scene: a bouncing ball, plus (almost) every feature of the library.

Objects      Dot, Circle, Ellipse, Rectangle, Polygon, Line, Arrow, Vector, Arc, Text, Label, Box, Trace
Systems      Axes (grid, legend, units), NumberPlane (aspect="equal"), Grid (endless, drag to pan),
             .to_axes, to_window / to_data, Axes.on_click, Grid.on_click
Plots        FunctionGraph, ParametricFunction, plot markers
Options      z, opacity, draggable, dashed, corner_radius, visible, .set, .move_to, .position, .remove (with its error)
Panel        Section (coloured cards), Playback, Dropdown, Slider, Checkbox, Input (str / float / int), Readout, Button
Behaviour    every_frame, on_change (plain / debounce / on_release), on_click / on_hover / on_drag, restart, save_image
Window       title (with live fps), theme, background_color, panel, icon
"""
import math
import numpy as np
import vektaview as vv

window = vv.Window(title="VektaView in one scene", theme="dark",
                   background_color="#0b0e14", panel="right")

# ---------------------------------------------------------------- control panel: one coloured card per Section
with vv.Section("Playback", color="#8b5cf6", icon="play"):
    vv.Playback()                                               # play / pause / step / restart (restart also resets the grid view)

with vv.Section("Ball", color="#14b8a6", icon="cube"):
    mood = vv.Dropdown("ball colour", {"Orange": "orange", "Cyan": "cyan", "Pink": "pink"}, value="Orange")
    speed = vv.Slider("speed", 1, 10, value=4, step=1)
    size = vv.Slider("ball size", 4, 16, value=8, step=1)
    show_trail = vv.Checkbox("show trail", value=True)
    name_in = vv.Input("ball name", "ball", type=str)
    step_in = vv.Input("trail step [s]", 0.5, type=float)
    ring_in = vv.Input("ring radius", 18, type=int)

with vv.Section("Output", color="#f97316", icon="file"):
    status = vv.Readout("status", "ready")
    remove_btn = vv.Button("Try removing ball")
    save_btn = vv.Button("Save PNG")

# ---------------------------------------------------------------- the arena (Axes) and its contents
arena = vv.Axes(x_range=[0, 10, 2], y_range=[0, 6, 2], title="Bouncing ball", x_label="x", x_unit="m",
                y_label="y", y_unit="m", grid=True, legend="upper right")
arena.graph(vv.FunctionGraph(lambda x: 0.4 * x + 1), range=[0, 10], color="gray", thickness=1, label="guide")
arena.plot([1, 3, 5, 7, 9], [5.2, 4.6, 5.2, 4.6, 5.2], marker="cross", thickness=0, color="gold", label="pegs")

vv.Rectangle((8.6, 0.6), width=60, height=30, fill="green", opacity=0.5, corner_radius=6).to_axes(arena)
vv.Polygon([(1.2, 0.3), (2.4, 0.3), (1.8, 1.4)], fill="teal", color="white", thickness=2).to_axes(arena)
vv.Ellipse((5, 5.2), width=90, height=26, color="orange", thickness=2).to_axes(arena)
vv.Line((0, 3), (10, 3), color="gray", thickness=1, dashed=True).to_axes(arena)
vv.Arc((0, 0), radius=34, start_angle=0, end_angle=45, color="yellow", thickness=1.5, degrees=True).to_axes(arena)
vv.Text("goal", position=(8.6, 1.3), size=12, color="white").to_axes(arena)

ball = vv.Dot((5, 3), radius=8, fill="orange", color="white", z=1, id="ball").to_axes(arena)
ring = vv.Circle(ball, radius=18, color="white", thickness=1, z=-1).to_axes(arena)        # follows the ball
heading = vv.Vector(ball, magnitude=1, angle=34, degrees=True, color="lime", thickness=2, z=1).to_axes(arena)
tag = vv.Label("ball", at=ball, offset=(0, 26), color="white")
trail = vv.Trace(ball, color="orange", thickness=4, id="trail")                          # smooth path
steps = vv.Trace(ball, color="lime", thickness=1.5, delay=0.5, head=True, id="steps")    # one vertex per step

target = vv.Dot((8, 5), radius=7, fill="gold", color="white", draggable=True, z=1).to_axes(arena)
pull = vv.Arrow(ball, target, color="white", thickness=1.5).to_axes(arena)               # live arrow ball -> target

info = vv.Text("", color="white")
vv.Box(info, color="gray", padding=8).to_left(84).to_top(14)

# ---------------------------------------------------------------- a second system: NumberPlane
plane = vv.NumberPlane(x_range=[-3, 3, 1], y_range=[-3, 3, 1], aspect="equal", title="click the plane")
plane.graph(vv.ParametricFunction(lambda t: (2 * np.cos(t), 2 * np.sin(t))), range=[0, 2 * np.pi],
            color="deepskyblue", thickness=2)
probe = vv.Dot((1, 1), radius=7, fill="crimson", color="white", draggable=True, z=1).to_axes(plane)
probe_label = vv.Label("", at=probe, offset=(0, 20), color="white")

# ---------------------------------------------------------------- a third system: an endless Grid you can pan
grid = vv.Grid(spacing=30, title="Grid: drag to pan, click to mark")
origin = vv.Dot((0, 0), radius=5, fill="gold", color="white").to_axes(grid)              # sits on the intersection
vv.Label("origin", at=origin, offset=(0, 16), color="white")
crate = vv.Rectangle((3, 2), width=54, height=26, fill="teal", color="white", thickness=2, corner_radius=5).to_axes(grid)
vv.Arrow(origin, crate, color="gold", thickness=1.5).to_axes(grid)
marks = []                                                      # clicks leave red markers that stay on their cell while you pan


def layout():
    """Arena on the left; NumberPlane above the Grid on the right. Widths follow the window size."""
    W = window.width
    usable = W - window.PANEL_W - 84 - 40 - 90
    w1 = usable * 0.6
    right = dict(left=84 + w1 + 90, right=window.PANEL_W + 40)
    arena.to_left(84).to_right(W - 84 - w1).to_top(90).to_bottom(76)
    plane.to_left(right["left"]).to_right(right["right"]).to_top(90).to_bottom(window.height - 90 - 240)
    grid.to_left(right["left"]).to_right(right["right"]).to_top(90 + 240 + 70).to_bottom(76)


layout()
last_size = [(window.width, window.height)]
state = {"x": 5.0, "y": 3.0, "vx": 1, "vy": 1, "time": 0.0, "bounces": 0}


def describe():
    tx, ty = target.position
    gx, gy = grid.center
    info.set(text=f"bounces {state['bounces']}   target ({tx:.1f}, {ty:.1f})   "
                  f"trail points {len(trail.points)} / {len(steps.points)}   grid centre ({gx:.1f}, {gy:.1f})")


def probe_moved():
    x, y = probe.position
    wx, wy = plane.to_window((x, y))                           # data units -> window DIP
    bx, by = plane.to_data((wx, wy))                           # ... and back
    probe_label.set(text=f"({bx:.1f}, {by:.1f})  win ({wx:.0f}, {wy:.0f})")


# ---------------------------------------------------------------- animation (runs 60 times per second)
@vv.every_frame(fps=60)
def animate(time):
    dt = min(time - state["time"], 0.1)
    state["time"] = time
    if dt < 0:                                                 # the clock was restarted
        state.update(x=5.0, y=3.0, vx=1, vy=1, bounces=0)
        grid.reset_view()
        dt = 0
    state["x"] += state["vx"] * 0.6 * speed.value * dt
    state["y"] += state["vy"] * 0.4 * speed.value * dt
    for axis, top in (("x", 10), ("y", 6)):                    # bounce off the four walls
        if not 0 <= state[axis] <= top:
            state[axis] = min(max(state[axis], 0), top)
            state["v" + axis] *= -1
            state["bounces"] += 1
    ball.move_to((state["x"], state["y"]))
    vx_m, vy_m = state["vx"] * 0.6 * speed.value, state["vy"] * 0.4 * speed.value        # m/s
    heading.set(magnitude=0.4 * math.hypot(vx_m, vy_m), angle=math.degrees(math.atan2(vy_m, vx_m)))
    describe()


@vv.every_frame(fps=15)
def keep_layout(time):
    size_now = (window.width, window.height)
    if size_now != last_size[0]:
        last_size[0] = size_now
        layout()


# ---------------------------------------------------------------- reactions to widgets and the mouse
@vv.on_change(mood)                                            # also runs once at start
def recolour():
    ball.set(fill=mood.value)
    trail.set(color=mood.value)
    tag.set(color=mood.value)


@vv.on_change(speed, debounce=0.2)                             # fires 0.2 s after you stop sliding
def speed_changed():
    status.text = f"speed set to {speed.value:g}"


@vv.on_change(size, on_release=True)                           # fires when you let go of the slider
def size_changed():
    ball.set(radius=size.value)
    status.text = f"ball radius {size.value:g} DIP"


@vv.on_change(name_in, show_trail, step_in, ring_in)
def options_changed():
    tag.set(text=name_in.value)
    trail.set(visible=show_trail.value)
    steps.set(visible=show_trail.value)
    ring.set(radius=ring_in.value)
    if step_in.value > 0:
        steps.set(delay=step_in.value)
    else:
        status.text = "trail step must be > 0"


target.on_hover(lambda inside: target.set(radius=10 if inside else 7))
target.on_drag(describe)


@target.on_click
def target_clicked():
    target.set(fill="lime" if target.fill == "gold" else "gold")


probe.on_drag(probe_moved)
plane.on_click(lambda x, y: (probe.move_to((x, y)), probe_moved()))        # Axes.on_click gets data units
probe_moved()


@grid.on_click                                                 # a click (not a drag) marks the nearest grid intersection
def mark_cell(x, y):
    marks.append(vv.Dot((round(x), round(y)), radius=5, fill="crimson", color="white").to_axes(grid))
    if len(marks) > 8:
        marks.pop(0).remove()
    status.text = f"marked cell ({round(x)}, {round(y)})"


def try_remove():
    try:
        ball.remove()                                          # other objects depend on the ball
    except vv.Error as error:
        status.text = "Error: " + str(error).split(": ", 1)[1][:40]

remove_btn.on_click = try_remove
save_btn.on_click = lambda: (vv.save_image("scene.png"), setattr(status, "text", "saved scene.png"))

vv.run()