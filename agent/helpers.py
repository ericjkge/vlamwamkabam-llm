"""Helpers pre-loaded in the agent's Python sandbox.

World frame, in metres: origin on the table directly below the left arm's base origin; x forward,
y towards the robot's left, z up, so the table surface is z = 0. Both arm bases are assumed to sit
at the same height. Joint angles are LeRobot degrees (0 = middle of the calibrated range), the same
numbers as the joint state; gripper 0 (closed) to 100 (open). Image coordinates are Qwen-style:
(x, y) from 0 to 1000 across the overhead image, whatever its pixel size.
"""

import json
from collections import namedtuple
from pathlib import Path

import numpy as np
from lerobot.model.kinematics import RobotKinematics

ROOT = Path(__file__).resolve().parent.parent
_CAL = json.loads((ROOT / "calib" / "overhead_homography.json").read_text())
_H = np.array(_CAL["H_pixel_to_world"])  # pixels -> left base frame (x, y)
_H_INV = np.linalg.inv(_H)
_IMG_W, _IMG_H = _CAL["image_size"]
_R_RIGHT = np.array(_CAL["right_base_to_world_R"])  # right base -> left base, 2D
_T_RIGHT = np.array(_CAL["right_base_to_world_t"])
_TABLE_Z = float(_CAL["table_z"])  # table height in the base frames

_URDF = str(ROOT / "assets" / "so101" / "so101_new_calib.urdf")
_ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# LeRobot's kinematics model, used for forward kinematics (loading it takes about a second).
_KIN = RobotKinematics(_URDF, "gripper_frame_link", _ARM[:4])
_LO = np.degrees([_KIN.robot.get_joint_limits(j)[0] for j in _ARM])
_HI = np.degrees([_KIN.robot.get_joint_limits(j)[1] for j in _ARM])


def _fk_matrix(deg5):
    """4x4 pose of the gripper tip in the arm's base frame, for 5 joint angles in degrees."""
    _KIN.robot.set_joint("wrist_roll", np.radians(deg5[4]))
    return _KIN.forward_kinematics(np.asarray(deg5[:4], float))

# Set by the sandbox before each script: {"left": [6], "right": [6]} or None. Seeds ik.
_state = None


def _reach():
    """Shoulder-lift joint position and the farthest the tip gets from it (sampled)."""
    rng = np.random.default_rng(0)
    _fk_matrix(np.zeros(5))
    shoulder = _KIN.robot.get_T_world_frame("upper_arm_link")[:3, 3].copy()
    far = max(np.linalg.norm(_fk_matrix(q)[:3, 3] - shoulder)
              for q in rng.uniform(_LO, _HI, size=(2000, 5)))
    return shoulder, far


_SHOULDER, _MAX_REACH = _reach()
_fk_matrix(np.zeros(5))
_PAN_XY = _KIN.robot.get_T_world_frame("shoulder_link")[:2, 3].copy()


Pose = namedtuple("Pose", "x y z pitch roll")
Pose.__doc__ = ("Gripper tip position (m, world frame), pitch (deg below horizontal; 90 = pointing "
                "down) and roll (the wrist_roll joint, deg).")


def _check_arm(arm):
    if arm not in ("left", "right"):
        raise ValueError('arm must be "left" or "right"')


def _to_base(p, arm):
    """World (x, y, z) -> the arm's own base frame."""
    p = np.asarray(p, float)
    xy = p[:2] if arm == "left" else _R_RIGHT.T @ (p[:2] - _T_RIGHT)
    return np.r_[xy, p[2] + _TABLE_Z]


def _to_world(p, arm):
    p = np.asarray(p, float)
    xy = p[:2] if arm == "left" else _R_RIGHT @ p[:2] + _T_RIGHT
    return np.r_[xy, p[2] - _TABLE_Z]


def _tip(deg5):
    T = _fk_matrix(np.asarray(deg5, float))
    return T[:3, 3].copy(), T[:3, 2].copy()  # position, pointing direction


def pixel_to_world(point):
    """Overhead-image point (x, y), each 0-1000, -> table position (x, y) in metres.
    Only valid for points on the table: use the point where an object meets the table."""
    u, v = point[0] / 1000 * _IMG_W, point[1] / 1000 * _IMG_H
    p = _H @ [u, v, 1.0]
    return (round(float(p[0] / p[2]), 4), round(float(p[1] / p[2]), 4))


def world_to_pixel(position):
    """Table position (x, y) in metres -> overhead-image point (x, y), each 0-1000. z is ignored."""
    p = _H_INV @ [position[0], position[1], 1.0]
    return (round(float(p[0] / p[2] / _IMG_W * 1000)), round(float(p[1] / p[2] / _IMG_H * 1000)))


def fk(joints, arm):
    """Gripper tip pose for one arm. Both arguments are required: joints (5 or 6 values in degrees;
    a 6th gripper value is ignored) and arm ("left" or "right")."""
    _check_arm(arm)
    deg = np.asarray(joints, float)[:5]
    pos, z = _tip(deg)
    x, y, zz = _to_world(pos, arm)
    pitch = np.degrees(np.arcsin(np.clip(-z[2], -1, 1)))
    return Pose(round(float(x), 4), round(float(y), 4), round(float(zz), 4), round(float(pitch), 1),
                round(float(deg[4]), 1))


def ik(pose, arm, pitch=None, roll=0.0, seed=None):
    """Joint angles [pan, lift, elbow, wrist_flex, wrist_roll] (deg) that put the gripper tip at a
    position. Required: pose = (x, y, z) metres (world frame; z = height above the table) and
    arm ("left" or "right"). Optional: pitch, roll (the wrist_roll angle, default 0) and seed.
    pitch = degrees below horizontal (90 = straight down); None means as close to straight down
    as reachable. Tries `seed` joints first, else the arm's current joints, then fixed starts.
    Raises ValueError if that is out of reach."""
    _check_arm(arm)
    if len(pose) != 3:
        raise ValueError("pose must be (x, y, z); give pitch and roll as separate arguments")
    target = _to_base(np.asarray(pose, float), arm)
    gap = np.linalg.norm(target - _SHOULDER) - _MAX_REACH
    if gap > 0:
        raise ValueError(f"out of reach for the {arm} arm (closest {gap * 100:.1f} cm away)")
    if seed is None and _state is not None:
        seed = _state[arm]
    # Positive pan turns the arm towards -y; aim from the pan joint's axis.
    pan = -np.arctan2(target[1] - _PAN_XY[1], target[0] - _PAN_XY[0])
    seeds = [np.radians(np.asarray(seed, float)[:4])] if seed is not None else []
    seeds += [np.array([pan, lift, elbow, wrist])
              for lift in (-0.9, -0.2, 0.5, 1.2) for elbow in (-1.2, -0.4, 0.4, 1.2) for wrist in (0.6, 1.4)]
    roll_rad = np.radians(roll)
    def done(q):
        return [round(float(v), 1) for v in np.degrees(np.r_[q, roll_rad])]

    closest = np.inf
    for p in ([pitch] if pitch is not None else range(90, -31, -5)):
        q, pos_err, pitch_err = _solve(target, np.radians(p), roll_rad, seeds)
        closest = min(closest, pos_err)
        if pos_err < 0.001 and pitch_err < 2:
            if pitch is None and p < 90:  # try a little closer to straight down
                q2, e2, pe2 = _solve(target, np.radians(p + 2.5), roll_rad, [q])
                if e2 < 0.001 and pe2 < 2:
                    q = q2
            return done(q)
        seeds = [q] + seeds[1::3]  # warm start the next pitch, plus some fixed starts
    raise ValueError(f"out of reach for the {arm} arm" + ("" if pitch is None else f" at pitch {pitch:g}")
                     + f" (closest {closest * 100:.1f} cm away)")


def _solve(target, pitch, roll, seeds):
    """Damped least squares (Gauss-Newton) on tip position and pitch, over pan, lift, elbow and
    wrist_flex (radians), from each seed in turn. Returns (q, position error m, pitch error deg)."""
    w = np.array([1.0, 1.0, 1.0, 0.02])  # 2 cm of position error weighs as much as 1 rad of pitch
    want = np.r_[target, pitch]
    lo, hi = np.radians(_LO[:4]), np.radians(_HI[:4])

    def f(q4):
        pos, z = _tip(np.degrees(np.r_[q4, roll]))
        return np.r_[pos, np.arcsin(np.clip(-z[2], -1, 1))]

    best = None
    for q in seeds:
        q = np.clip(q, lo, hi)
        for _ in range(60):
            e = (want - f(q)) * w
            if np.linalg.norm(e) < 2e-4:
                break
            J = np.empty((4, 4))
            for j in range(4):  # numerical Jacobian
                d = np.zeros(4)
                d[j] = 1e-5
                J[:, j] = (f(q + d) - f(q - d)) / 2e-5 * w
            step = np.linalg.solve(J.T @ J + 1e-5 * np.eye(4), J.T @ e)
            q_new = np.clip(q + step, lo, hi)
            if np.linalg.norm(q_new - q) < 1e-6:  # stalled, e.g. at a joint limit
                break
            q = q_new
        r = f(q)
        res = (q, np.linalg.norm(want[:3] - r[:3]), abs(np.degrees(want[3] - r[3])))
        if best is None or res[1] + 0.001 * res[2] < best[1] + 0.001 * best[2]:
            best = res
        if res[1] < 0.001 and res[2] < 2:
            break
    return best
