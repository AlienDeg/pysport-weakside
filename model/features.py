"""Features of the look value model: the player with the ball (position, motion), his closest teammate, his two
closest defenders, and the clock.

Velocity angles are the (sin, cos) of the angle between a player's velocity and the vector from a target to him
(cos = +1: moving straight away from the target). The carrier's target is the rim; everyone else's is the spot the
carrier will be in one second from now. Coordinates are the attack frame (see data.py).
"""
import numpy as np

from .data import HOOP

HOOP_X = HOOP[0]
_OTHERS = ("closest_of", "closest_def", "closest2_def")
INTERACTION = "ball_carrier_rim_distance_x_shot_clock"
FEATURES = (["shot_clock", "period", "shot_dribbles"]
            + [f"ball_carrier_{v}" for v in ("rim_distance", "sin_angle", "cos_angle", "speed", "accel",
                                             "vel_cos_angle_rim", "vel_sin_angle_rim")]
            + [f"ball_carrier_{o}_{v}" for o in _OTHERS
               for v in ("dist", "cos_angle", "sin_angle", "speed", "accel", "vel_cos_angle_bc", "vel_sin_angle_bc")]
            + [INTERACTION])

# Three-point line as the tracking sees it: shooters stand about a foot inside the painted FIBA line (22.15 ft arc,
# 21.65 ft corners), so radius and corner were fitted to SkillCorner's `three` flag on the shots of these 10 games.
ARC = 21.25
CORNER_Y = 20.2


def is_three(x, y):
    return (np.hypot(x - HOOP_X, y) > ARC) | (np.abs(y) > CORNER_Y)


def _velocity_angle(p_x, p_y, v_x, v_y, t_x, t_y):
    v_x = np.where(np.isnan(v_x) | (v_x == 0), 1e-5, v_x)
    v_y = np.where(np.isnan(v_y) | (v_y == 0), 1e-5, v_y)
    d_x, d_y = p_x - t_x, p_y - t_y
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (v_x * d_x + v_y * d_y) / (np.hypot(v_x, v_y) * np.hypot(d_x, d_y))
    a = np.arccos(np.clip(np.nan_to_num(cos), -1, 1))
    return np.sin(a), np.cos(a)


def _rim_angle(cx, cy, px, py):
    """Signed angle between carrier -> player and carrier -> rim."""
    ux, uy, wx, wy = HOOP_X - cx, -cy, px - cx, py - cy
    return np.arctan2(ux * wy - uy * wx, ux * wx + uy * wy)


def _take(a, idx):
    return np.take_along_axis(a, idx[:, None], 1)[:, 0]


def node_features(C, TM, DF):
    """C: carrier arrays xy (n, 2), v (n, 2), speed (n,), accel (n,). TM, DF: the same for the 4 teammates and the
    5 defenders, with a player axis. Returns a dict of (n,) arrays (everything in FEATURES but the clock)."""
    cx, cy, cvx, cvy = C["xy"][:, 0], C["xy"][:, 1], C["v"][:, 0], C["v"][:, 1]
    f = {"ball_carrier_rim_distance": np.hypot(cx - HOOP_X, cy)}
    theta = np.arctan2(cy, HOOP_X - cx)
    f["ball_carrier_sin_angle"], f["ball_carrier_cos_angle"] = np.sin(theta), np.cos(theta)
    f["ball_carrier_speed"], f["ball_carrier_accel"] = C["speed"], C["accel"]
    s, c = _velocity_angle(cx, cy, cvx, cvy, HOOP_X, 0.0)
    f["ball_carrier_vel_sin_angle_rim"], f["ball_carrier_vel_cos_angle_rim"] = s, c

    tx, ty = cx + cvx, cy + cvy
    d_tm = np.hypot(TM["xy"][..., 0] - cx[:, None], TM["xy"][..., 1] - cy[:, None])
    d_df = np.hypot(DF["xy"][..., 0] - cx[:, None], DF["xy"][..., 1] - cy[:, None])
    order = np.argsort(d_df, 1)
    for name, P, dist, k in (("closest_of", TM, d_tm, np.argmin(d_tm, 1)), ("closest_def", DF, d_df, order[:, 0]),
                             ("closest2_def", DF, d_df, order[:, 1])):
        p = f"ball_carrier_{name}"
        px, py = _take(P["xy"][..., 0], k), _take(P["xy"][..., 1], k)
        phi = _rim_angle(cx, cy, px, py)
        f[f"{p}_dist"], f[f"{p}_cos_angle"], f[f"{p}_sin_angle"] = _take(dist, k), np.cos(phi), np.sin(phi)
        f[f"{p}_speed"], f[f"{p}_accel"] = _take(P["speed"], k), _take(P["accel"], k)
        s, c = _velocity_angle(px, py, _take(P["v"][..., 0], k), _take(P["v"][..., 1], k), tx, ty)
        f[f"{p}_vel_sin_angle_bc"], f[f"{p}_vel_cos_angle_bc"] = s, c
    return f
