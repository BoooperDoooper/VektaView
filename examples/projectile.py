import numpy as np
from vektaview.app.window import Window
import vektaview as vv

# ---------------------------------------------------------------- initial conditions
v0 = 20.0          # initial speed [m/s]
angle_deg = 45.0   # launch angle [deg]
g = 9.81           # gravity [m/s^2]; no air friction
x0, y0 = 0.0, 0.0  # start position [m]

# ---------------------------------------------------------------- physics
th = np.deg2rad(angle_deg)
vx0, vy0 = v0 * np.cos(th), v0 * np.sin(th)
T = (vy0 + np.sqrt(vy0**2 + 2 * g * y0)) / g           # time of flight
x_max = x0 + vx0 * T
y_max = y0 + vy0**2 / (2 * g)

def position(t):
    return x0 + vx0 * t, y0 + vy0 * t - 0.5 * g * t**2

def velocity_at(t):
    return vx0, vy0 - g * t

# ---------------------------------------------------------------- window and axes
window = vv.Window(
    title="Projectile Motion",
    width=1200,
    height=900,
    theme="dark",
    panel="right",
    show_fps=True,
)
vv.Playback()      # play, pause, step, restart

axes = vv.Axes(
    x_range=[0, np.ceil(x_max / 5) * 5 + 5, 5],
    y_range=[0, np.ceil(y_max / 2) * 2 + 2, 2],
    title="Projectile",
    x_label="x", x_unit="m", y_label="y", y_unit="m",
    grid=True,
).to_left(60).to_bottom(60)

# ---------------------------------------------------------------- objects
axes.graph(
    vv.ParametricFunction(lambda s: position(s)),
    range=[0, T], color="gray", thickness=2,
)

ball = vv.Dot((x0, y0), radius=6, fill="orange", color="orange").to_axes(axes)

speed_scale = 0.3   # vector length in meters per (m/s)
velocity = vv.Vector(
    ball,
    magnitude=speed_scale * v0,
    angle=th,
    color="lime", thickness=2,
).to_axes(axes)

# ---------------------------------------------------------------- animation
@vv.every_frame(fps=144)
def animate(time):
    t = min(time, T)
    ball.move_to(position(t))
    vx, vy = velocity_at(t)
    velocity.set(magnitude=speed_scale * np.hypot(vx, vy), angle=np.arctan2(vy, vx))

vv.run()