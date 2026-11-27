"""VektaView feature tour: every object, widget, coordinate system and behaviour in one window.

Use the "scene" dropdown (top of the panel) to switch between four scenes:

  Projectile  Axes, FunctionGraph, Dot, Vector, Arc, Rectangle, Label, Box, references,
              Trace (smooth and sampled every 0.5 s), on_change (with debounce), every_frame,
              restart, Playback
  Shapes      Circle, Ellipse, Rectangle, Polygon, Line, Arrow, Vector, Arc, Text, Label, Box,
              z-order, opacity, draggable, Trace of a dragged dot, on_click / on_hover / on_drag,
              .set, .move_to, .position, .remove (with its error), to_left / to_top
  Axes        log scale, aspect="equal", ParametricFunction, plot markers, legend corners,
              NumberPlane, to_window / to_data, Axes.on_click, a window-size aware 2x2 layout
  Widgets     Slider, Dropdown, Checkbox, Input (str / float / int), Readout, Button,
              on_change variants (plain, debounce, on_release)

Playback's restart button (and any change of the physics sliders) clears every Trace.

The control panel is made of Section cards (`with vv.Section(...):` blocks). When the cards do not fit the window
height, scroll the panel with the mouse wheel. Change THEME to "light" to try the light theme.
"""
import numpy as np
import vektaview as vv

# ================================================================== window
window = vv.Window(title="VektaView feature tour")

# ================================================================== panel widgets: one Section card per block
with vv.Section("Scene", color="#8b5cf6", icon="play"):
    scene = vv.Dropdown("scene", ["Projectile", "Shapes", "Axes", "Widgets"], value="Projectile")
    vv.Playback()                                     # play / pause / step / restart

with vv.Section("Physics", color="#14b8a6", icon="sliders"):
    v0 = vv.Slider("v0 [m/s]", 10, 40, value=20, step=1)
    angle = vv.Slider("angle [deg]", 5, 85, value=45, step=5)
    planet = vv.Dropdown("planet", {"Earth": 9.81, "Mars": 3.71, "Jupiter": 24.79}, value="Earth")
    show_vectors = vv.Checkbox("show vectors", value=True)

with vv.Section("Inputs", color="#f97316", icon="gear"):
    name_in = vv.Input("name", "VektaView", type=str)
    mass_in = vv.Input("mass [kg]", 2.5, type=float)
    count_in = vv.Input("count", 3, type=int)

with vv.Section("Output", color="#3b82f6", icon="file"):
    status = vv.Readout("status", "ready")
    save_btn = vv.Button("Save PNG")                  # callbacks are attached below, once the functions exist
    remove_btn = vv.Button("Try removing A")

save_btn.on_click = lambda: (vv.save_image("tour.png"), setattr(status, "text", "saved tour.png"))

groups = {"Projectile": [], "Shapes": [], "Axes": [], "Widgets": []}
vector_objects = []


def add(group, *objects):
    groups[group].extend(objects)
    return objects[0] if len(objects) == 1 else objects


# ================================================================== scene 1: projectile
state = {"R": 40.0, "T": 2.9, "vx": 14.1, "vy": 14.1, "g": 9.81, "recomputes": 0}

ax_p = add("Projectile", vv.Axes(
    x_range=[0, 50, 10], y_range=[0, 12, 2], title="Projectile (no air drag)",
    x_label="x", x_unit="m", y_label="y", y_unit="m", grid=True, legend="upper right",
).to_left(60).to_bottom(60))


def trajectory_y(x):
    th = np.deg2rad(angle.value)
    return x * np.tan(th) - planet.value * x**2 / (2 * v0.value**2 * np.cos(th) ** 2)


path = add("Projectile", ax_p.graph(
    vv.FunctionGraph(trajectory_y), range=lambda: [0, state["R"]],
    color="gray", thickness=1, depends_on=[v0, angle, planet], label="analytic path", id="path"))
zone = add("Projectile", vv.Rectangle(
    (40, 0), width=36, height=12, color="green", thickness=2, corner_radius=4, id="zone").to_axes(ax_p))
launch_arc = add("Projectile", vv.Arc(
    (0, 0), radius=40, start_angle=0, end_angle=45, color="yellow", thickness=1.5, degrees=True).to_axes(ax_p))
ball = add("Projectile", vv.Dot((0, 0), radius=6, fill="orange", z=1).to_axes(ax_p))

# Traces follow the ball in the ball's coordinate system (the axes), so they are clipped to the plot.
trail = add("Projectile", vv.Trace(ball, color="orange", thickness=4, id="trail"))                   # smooth, drawn wide
steps = add("Projectile", vv.Trace(ball, color="lime", thickness=1.5, delay=0.5, head=True, id="steps"))  # a vertex every 0.5 s, drawn thin on top

velocity = vv.Vector(ball, magnitude=1, angle=0, color="lime", thickness=2, z=1).to_axes(ax_p)
vx_vec = vv.Vector(ball, magnitude=1, angle=0, color="deepskyblue", thickness=1.5, z=1).to_axes(ax_p)
vy_vec = vv.Vector(ball, magnitude=1, angle=0, color="crimson", thickness=1.5, z=1).to_axes(ax_p)
add("Projectile", velocity, vx_vec, vy_vec)
vector_objects += [velocity, vx_vec, vy_vec]
speed_label = add("Projectile", vv.Label("", at=ball, offset=(18, 16)))
clock_text = vv.Text("", id="clock_text")
clock_box = add("Projectile", vv.Box(clock_text, color="gray", padding=8).to_left(72).to_top(65))   # inside the plot, top-left


def nice_step(value):
    value = max(value, 1e-9)
    mag = 10 ** np.floor(np.log10(value))
    return next(m * mag for m in (1, 2, 5, 10) if m * mag >= value)


def recompute():
    """Physics for the current sliders; runs at start and (debounced) on every change."""
    g, th = planet.value, np.deg2rad(angle.value)
    vx, vy = v0.value * np.cos(th), v0.value * np.sin(th)
    T = 2 * vy / g
    state.update(R=vx * T, T=T, vx=vx, vy=vy, g=g, recomputes=state["recomputes"] + 1)
    xs, ys = nice_step(state["R"] * 1.15 / 6), nice_step(vy**2 / (2 * g) * 1.3 / 5)
    ax_p.set(x_range=[0, np.ceil(state["R"] * 1.15 / xs) * xs, xs],
             y_range=[0, np.ceil(vy**2 / (2 * g) * 1.3 / ys) * ys, ys])
    launch_arc.set(end_angle=angle.value)
    window.get("zone").set(center=(state["R"], 0))
    status.text = f"R = {state['R']:.1f} m, T = {T:.2f} s"
    vv.restart()                                   # clock back to 0, no start delay; this also clears the Traces


@vv.every_frame(fps=60)
def animate(time):
    t = min(time, state["T"])
    vx, vy = state["vx"], state["vy"] - state["g"] * t
    ball.move_to((state["vx"] * t, state["vy"] * t - 0.5 * state["g"] * t**2))
    scale = 0.5
    velocity.set(magnitude=max(scale * np.hypot(vx, vy), 1e-6), angle=np.arctan2(vy, vx))
    vx_vec.set(magnitude=max(scale * abs(vx), 1e-6), angle=0 if vx >= 0 else np.pi)
    vy_vec.set(magnitude=max(scale * abs(vy), 1e-6), angle=np.pi / 2 if vy >= 0 else -np.pi / 2)
    speed_label.set(text=f"{np.hypot(vx, vy):.1f} m/s")
    clock_text.set(text=f"t = {t:5.2f} s   points: smooth {len(trail.points)}, 0.5 s {len(steps.points)}")


# ================================================================== scene 2: shapes
add("Shapes", vv.Text("Shapes (drag A anywhere, B only along x; click or hover the dots)", position=(-120, 0),
                      size=16).to_top(50))
add("Shapes",
    vv.Circle((-380, 220), radius=45, fill="#224466", color="deepskyblue", thickness=3),
    vv.Ellipse((-250, 220), width=110, height=60, color="orange", thickness=2),
    vv.Rectangle((-110, 220), width=110, height=60, fill="purple", thickness=2, corner_radius=14),
    vv.Polygon([(10, 190), (80, 190), (45, 255)], fill="teal", thickness=2),
    vv.Polygon([(130, 190), (165, 255), (200, 190), (235, 255)], color="gold", thickness=2, closed=False),
    vv.Line((-430, 110), (-280, 110), color="gray", thickness=2, dashed=True),
    vv.Arrow((-250, 110), (-110, 140), color="lime", thickness=2),
    vv.Vector((-60, 110), magnitude=110, angle=30, degrees=True, color="orange", thickness=2),
    vv.Arc((150, 125), radius=40, start_angle=0, end_angle=270, color="cyan", thickness=3, degrees=True),
    vv.Text("Text", position=(230, 125), size=18),
    vv.Label("Label", at=(230, 125), offset=(0, -22), color="gray"),
    vv.Box(vv.Text("Box"), color="gold", thickness=2, padding=10).to_left(30))

# z-order and opacity: red is created first but z=3 puts it on top; green z=2; blue is created last at z=0
add("Shapes",
    vv.Rectangle((-380, 10), 90, 90, fill="red", opacity=0.85, z=3),
    vv.Rectangle((-340, -20), 90, 90, fill="green", opacity=0.6, z=2),
    vv.Rectangle((-300, -50), 90, 90, fill="blue", opacity=0.6))
add("Shapes", vv.Text("z = 3, 2, 0   opacity 0.85 / 0.6 / 0.6", position=(-340, -130), size=12, color="gray"))

dot_a = vv.Dot((-150, -10), radius=8, fill="orange", draggable=True, id="A", z=1)
dot_b = vv.Dot((0, -110), radius=8, fill="lime", draggable="x", id="B", z=1)
link = vv.Arrow(dot_a, dot_b, thickness=1.5)          # live references to both dots
follower = vv.Circle(dot_a, radius=16, thickness=1, z=-1)   # ring that follows A (z=-1: below A)
label_a = vv.Label("A", at=dot_a, offset=(0, -20))
label_b = vv.Label("B", at=dot_b, offset=(0, -20))
# Drag A: the smooth trace follows every mouse move. Drag B: the polygon keeps one vertex per 0.25 s of clock time.
trace_a = vv.Trace(dot_a, color="orange", thickness=1.5, id="trace_a")
trace_b = vv.Trace(dot_b, color="lime", thickness=1.5, delay=0.25, head=True, id="trace_b")
info = vv.Text("", position=(-100, -200), size=14)
add("Shapes", dot_a, dot_b, link, follower, label_a, label_b, trace_a, trace_b, info)
clicks = {"n": 0}


def describe():
    ax_, ay_ = dot_a.position
    bx_, by_ = dot_b.position
    info.set(text=f"A = ({ax_:.0f}, {ay_:.0f})   B = ({bx_:.0f}, {by_:.0f})   clicks on A: {clicks['n']}   "
                  f"trace points: {len(trace_a.points)} / {len(trace_b.points)}")


dot_a.on_hover(lambda inside: dot_a.set(radius=11 if inside else 8))
dot_b.on_hover(lambda inside: dot_b.set(radius=11 if inside else 8))
dot_a.on_drag(describe)
dot_b.on_drag(describe)


@dot_a.on_click
def clicked_a():
    clicks["n"] += 1
    dot_a.set(fill="gold" if clicks["n"] % 2 else "orange")
    describe()


def try_remove():
    try:
        dot_a.remove()                              # linked to by an Arrow, a ring and a Trace: must fail
        status.text = "removed A"
    except vv.Error as error:
        status.text = "Error: " + str(error).split(": ", 1)[1][:48]


remove_btn.on_click = try_remove

# ================================================================== scene 3: axes variants
ax_log = add("Axes", vv.Axes(
    x_range=[0, 4, 1], y_range=[0, 8, 2], x_scale="log", title="log x, plot markers",
    x_label="n", y_label="2 log10 n", grid=True, legend="lower right"))
ns_ = np.logspace(0, 4, 9)
add("Axes", ax_log.plot(ns_, 2 * np.log10(ns_), marker="dot", thickness=1, color="orange", label="samples"),
    ax_log.graph(vv.FunctionGraph(lambda n: 2 * np.log10(n)), range=[1, 1e4], color="gray", label="2 log10 n"))

ax_eq = add("Axes", vv.Axes(
    x_range=[-1.5, 1.5, 0.5], y_range=[-1.5, 1.5, 0.5], aspect="equal", title='aspect="equal"',
    grid=True, legend="upper left"))
add("Axes",
    ax_eq.graph(vv.ParametricFunction(lambda t: (np.cos(t), np.sin(t))), range=[0, 2 * np.pi],
                color="deepskyblue", thickness=2, label="circle"),
    ax_eq.graph(vv.ParametricFunction(lambda t: (1.2 * np.sin(3 * t), 0.9 * np.sin(2 * t))),
                range=[0, 2 * np.pi], color="orange", thickness=1.5, samples=600, label="lissajous 3:2"))

plane = add("Axes", vv.NumberPlane(
    x_range=[-5, 5, 1], y_range=[-5, 5, 1], aspect="equal", title="NumberPlane: click or drag"))
probe = vv.Dot((2, 3), radius=7, fill="gold", draggable=True, z=1).to_axes(plane)
probe_arrow = vv.Arrow((0, 0), probe, color="gold", thickness=2).to_axes(plane)
probe_label = vv.Label("", at=probe, offset=(0, 20))
probe_trace = vv.Trace(probe, color="cyan", thickness=1.5)             # follows the probe in plane units
add("Axes", probe, probe_arrow, probe_label, probe_trace)


def update_probe():
    x, y = probe.position
    wx, wy = plane.to_window((x, y))               # data units -> window DIP
    bx, by = plane.to_data((wx, wy))               # ... and back
    probe_label.set(text=f"({x:.2f}, {y:.2f})  |  {np.hypot(x, y):.2f}  |  win ({wx:.0f}, {wy:.0f})")
    assert abs(bx - x) < 1e-6 and abs(by - y) < 1e-6


probe.on_drag(update_probe)
plane.on_click(lambda x, y: (probe.move_to((x, y)), update_probe()))      # Axes.on_click gets data units

ax_d = add("Axes", vv.Axes(
    x_range=[0, 10, 2], y_range=[-2, 2, 1], title="scatter, markers and graphs", x_label="x",
    grid=True, legend="lower left", color="silver"))
rng = np.random.default_rng(7)
xs_ = np.linspace(0.3, 9.7, 24)
add("Axes",
    ax_d.plot(xs_, np.sin(xs_) + rng.normal(0, 0.2, xs_.size), marker="square", thickness=0, color="crimson",
              label="scatter (thickness=0)"),
    ax_d.plot(xs_[::3], np.cos(xs_[::3]), marker="cross", thickness=1, color="lime", label="cross + line"),
    ax_d.graph(vv.FunctionGraph(np.sin), thickness=1.5, label="sin x"))


def place_axes():
    """Tile the four scene-3 plots in a 2x2 grid that follows the window size (margins are fixed DIP distances)."""
    W, H = window.width, window.height
    col_w = (W - window.PANEL_W - 60 - 50 - 60) / 2      # margins: left 60, right 50, gutter 60
    row_h = (H - 55 - 60 - 70) / 2                       # margins: top 55, bottom 60, gutter 70 (title + tick labels)
    left1, left2 = 60, 60 + col_w + 60
    top1, top2 = 55, 55 + row_h + 70
    for ax, left, top in ((ax_log, left1, top1), (ax_eq, left2, top1),
                          (plane, left1, top2), (ax_d, left2, top2)):
        ax.to_left(left).to_right(W - left - col_w).to_top(top).to_bottom(H - top - row_h)


place_axes()
_last_size = [(window.width, window.height)]


@vv.every_frame(fps=15)
def keep_layout(time):
    size = (window.width, window.height)
    if size != _last_size[0]:
        _last_size[0] = size
        place_axes()


# ================================================================== scene 4: widgets
add("Widgets", vv.Text("Widgets: use the panel on the right", position=(-120, 0), size=18).to_top(70))
summary = vv.Text("", position=(-120, 60), size=18)
counts = vv.Text("", position=(-120, -40), size=14, color="gray")
hint = vv.Text("Slide v0 fast: plain handlers fire every change, the debounced one 0.4 s after you stop,\n"
               "the on_release one when you let go of the angle slider.", position=(-120, -120), size=13, color="gray")
add("Widgets", summary, counts, hint)
calls = {"plain": 0, "debounced": 0, "release": 0}


def refresh_counts():
    counts.set(text=f"on_change calls   plain: {calls['plain']}   debounced: {calls['debounced']}   "
                    f"on_release: {calls['release']}")


@vv.on_change(v0, angle, planet, debounce=0.05)       # runs once at start, then after every change
def physics_changed():
    calls["plain"] += 1
    recompute()
    refresh_counts()


@vv.on_change(v0, debounce=0.4)
def debounced():
    calls["debounced"] += 1
    refresh_counts()


@vv.on_change(angle, on_release=True)
def released():
    calls["release"] += 1
    refresh_counts()


@vv.on_change(name_in, mass_in, count_in)
def inputs_changed():
    summary.set(text=f"{name_in.value}: {count_in.value} x {mass_in.value:g} kg = {count_in.value * mass_in.value:g} kg")


@vv.on_change(scene, show_vectors)
def visibility():
    for group, objects in groups.items():
        for obj in objects:
            obj.set(visible=(group == scene.key))
    for obj in vector_objects:
        obj.set(visible=scene.key == "Projectile" and show_vectors.value)


vv.run()