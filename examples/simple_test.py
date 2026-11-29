"""VektaView feature lab: a cubic Bezier curve, built live.

The big plot shows the curve B(t) and its de Casteljau construction: interpolate between the four control
points, then between the three results, then between the two results; the last point is on the curve. Two of
the control points wobble, the two ends can be dragged with the mouse. Things to try:

  Bezier            the curve follows its control points live, because the control points are Dots.
  Trace(point=...)  one tangent Vector, two traces: its "origin" draws the curve, its "tip" draws the path
                    of the tangent's end. The traces start over on every loop.
  Axes              axes cross at the origin with arrow tips; a range without a step picks its own ticks.
  Grid(axis=True)   top right: the derivative B'(t), which is itself a quadratic Bezier (the hodograph).
                    Drag it to pan, then click "Recenter".
  Clipping          lines and arrows between dots are cut at the edge of their plot. Raise "control wobble"
                    until a control point leaves the big plot: the control polygon is clipped, not drawn over
                    the window. The speed curve (bottom right) is clipped at its top edge too.
  Window            drag or resize the window while it animates: time stands still and resumes without a jump.
"""
import numpy as np
import vektaview as vv

window = vv.Window(title="Bezier lab", theme="dark", panel="right")

# ================================================================== control panel
with vv.Section("Playback", color="#8b5cf6", icon="play"):
    vv.Playback()

with vv.Section("Curve", color="#14b8a6", icon="sliders"):
    period = vv.Slider("loop time [s]", 2, 12, value=6, step=1)
    wobble = vv.Slider("control wobble", 0, 3, value=1.2, step=0.1)
    show_build = vv.Checkbox("show de Casteljau", value=True)
    show_tangent = vv.Checkbox("show tangent", value=True)

with vv.Section("Output", color="#f97316", icon="file"):
    readout = vv.Readout("curve", "")
    save_btn = vv.Button("Save PNG")

# ================================================================== big plot: the curve and its construction
main = vv.Axes(x_range=[-6, 6], y_range=[-8, 8], aspect="equal", grid=True,
               title="Cubic Bezier: de Casteljau construction", x_label="x", y_label="y")

# the four control points: the ends can be dragged, the inner two wobble
BASE = np.array([(-4.0, -5.0), (-5.0, 4.0), (5.0, 4.0), (4.0, -5.0)])
P = [vv.Dot(tuple(BASE[0]), radius=7, fill="deepskyblue", draggable=True, z=3).to_axes(main),
     vv.Dot(tuple(BASE[1]), radius=6, fill="deepskyblue", z=3).to_axes(main),
     vv.Dot(tuple(BASE[2]), radius=6, fill="deepskyblue", z=3).to_axes(main),
     vv.Dot(tuple(BASE[3]), radius=7, fill="deepskyblue", draggable=True, z=3).to_axes(main)]
Q = [vv.Dot((0, 0), radius=4, fill="orange", z=2).to_axes(main) for _ in range(3)]     # first interpolation level
R = [vv.Dot((0, 0), radius=4, fill="#c084fc", z=2).to_axes(main) for _ in range(2)]    # second level
B = vv.Dot((0, 0), radius=7, fill="lime", z=4).to_axes(main)                           # the point on the curve

hull = [vv.Line(P[i], P[i + 1], color="gray", thickness=1, dashed=True) for i in range(3)]
lerp1 = [vv.Line(Q[i], Q[i + 1], color="orange", thickness=1.5) for i in range(2)]
lerp2 = [vv.Line(R[0], R[1], color="#c084fc", thickness=2)]
curve = vv.Bezier(P, color="cyan", thickness=3).to_axes(main)

# one tangent Vector, followed at two different points
tangent = vv.Vector(B, magnitude=1, angle=0, color="gold", thickness=2.5, z=3).to_axes(main)
drawn_curve = vv.Trace(tangent, point="origin", color="lime", thickness=3)      # where the tangent starts: the curve
tip_path = vv.Trace(tangent, point="tip", color="gold", thickness=1.5)          # where it ends: a longer, wilder path
t_label = vv.Label("t = 0.00", at=B, offset=(16, 16), color="white", size=13)

# ================================================================== top right: the derivative (hodograph)
hodo = vv.Grid(spacing=17, step=10, axis=True, title="Derivative B'(t)")
D = [vv.Dot((0, 0), radius=4, fill="#c084fc").to_axes(hodo) for _ in range(3)]          # 3 (P[i+1] - P[i])
hodo_curve = vv.Bezier(D, color="#c084fc", thickness=2.5).to_axes(hodo)
origin_dot = vv.Dot((0, 0), radius=3, fill="white").to_axes(hodo)
H = vv.Dot((0, 0), radius=6, fill="gold", z=2).to_axes(hodo)
H_arrow = vv.Arrow(origin_dot, H, color="gold", thickness=2)                     # an arrow between two dots: clipped to the grid

# ================================================================== bottom right: speed |B'(t)|
speed_plot = vv.Axes(x_range=[0, 1], y_range=[0, 40], grid=True, title="Speed |B'(t)|", x_label="t")
S = vv.Dot((0, 0), radius=5, fill="cyan", z=2).to_axes(speed_plot)
speed_trace = vv.Trace(S, color="cyan", thickness=2.5)

build_objects = Q + R + hull + lerp1 + lerp2
tangent_objects = [tangent, drawn_curve, tip_path]


def layout():
    """Big plot on the left, two small ones stacked on the right; everything follows the window size."""
    W, H_ = window.width, window.height
    content = W - window.PANEL_W
    left_w = round(content * 0.54)
    main.to_left(26).to_right(W - 26 - left_w)
    half_y = 6.0 * (H_ - 55 - 26) / left_w            # keep aspect="equal" while filling the whole height
    main.set(y_range=[-half_y, half_y])
    col_left = 26 + left_w + 90
    gap = 69                                           # card header + padding between the two small plots
    h = (H_ - 55 - 50 - gap) / 2
    hodo.to_left(col_left).to_right(window.PANEL_W + 26).to_top(55).to_bottom(H_ - 55 - h)
    speed_plot.to_left(col_left).to_right(window.PANEL_W + 26).to_top(55 + h + gap).to_bottom(50)


layout()
last_size = [(window.width, window.height)]
state = {"frac": 0.0}


def lerp(a, b, u):
    return a + (b - a) * u


# ================================================================== animation
@vv.every_frame(fps=60)
def animate(time):
    # 1. the two inner control points wobble around their base positions
    w = wobble.value
    p1 = BASE[1] + w * np.array([1.3 * np.cos(0.9 * time), 0.9 * np.sin(1.3 * time)])
    p2 = BASE[2] + w * np.array([1.3 * np.cos(1.1 * time + 1.0), 0.9 * np.sin(0.7 * time + 2.0)])
    P[1].move_to(tuple(p1))
    P[2].move_to(tuple(p2))
    pts = np.array([P[0].position, P[1].position, P[2].position, P[3].position], float)

    # 2. the loop parameter u in [0, 1); the traces start over when the loop restarts
    u = (time % period.value) / period.value
    if u < state["frac"]:
        for tr in (drawn_curve, tip_path, speed_trace):
            tr.clear()
    state["frac"] = u

    # 3. de Casteljau: three rounds of linear interpolation
    q = lerp(pts[:-1], pts[1:], u)
    r = lerp(q[:-1], q[1:], u)
    b = lerp(r[0], r[1], u)
    for dot, pos in zip(Q, q):
        dot.move_to(tuple(pos))
    for dot, pos in zip(R, r):
        dot.move_to(tuple(pos))
    B.move_to(tuple(b))

    # 4. the tangent is the derivative: 3[(1-u)^2 (P1-P0) + 2(1-u)u (P2-P1) + u^2 (P3-P2)]
    d = 3 * np.diff(pts, axis=0)
    tan = (1 - u) ** 2 * d[0] + 2 * (1 - u) * u * d[1] + u ** 2 * d[2]
    spd = float(np.hypot(*tan))
    tangent.set(magnitude=0.25 * spd, angle=float(np.arctan2(tan[1], tan[0])))

    # 5. the other two plots: the hodograph's control points, the moving derivative and the speed
    for dot, pos in zip(D, d):
        dot.move_to(tuple(pos))
    H.move_to(tuple(tan))
    S.move_to((u, spd))

    t_label.set(text=f"t = {u:.2f}")
    readout.text = f"t = {u:.2f}    |B'| = {spd:.1f}"


@vv.every_frame(fps=15)
def keep_layout(time):
    size = (window.width, window.height)
    if size != last_size[0]:
        last_size[0] = size
        layout()


@vv.on_change(show_build, show_tangent)
def toggle():
    for o in build_objects:
        o.set(visible=show_build.value)
    for o in tangent_objects:
        o.set(visible=show_tangent.value)


save_btn.on_click = lambda: (vv.save_image("bezier_lab.png"), setattr(readout, "text", "saved bezier_lab.png"))

vv.run()