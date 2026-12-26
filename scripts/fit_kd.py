"""Fit K and D per joint so that duty torque ~= clip(K*e, +-STALL) - D*dq, the form used to
estimate motor torque on community data. e = command - reached (rad), sampled at 30 Hz.

Run:  uv run scripts/fit_kd.py logs/contact_XXXX.csv
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CALIB = Path(os.path.expanduser("~/.cache/huggingface/lerobot/calibration/robots/so_follower"))
STALL = 30.0 * 0.0980665
RAD_PER_TICK = 2 * np.pi / 4096
STEP = 2  # 60 Hz log -> 30 Hz


def main(csv):
    df = pd.read_csv(csv)
    dyn = json.loads((ROOT / "calib" / "dynamics.json").read_text())["arms"]
    out = {}
    for side in ("left", "right"):
        cal = json.loads((CALIB / f"bimanual_follower_{side}.json").read_text())
        sign = np.array(dyn[side]["torque_sign"])
        print(f"\n== {side} arm")
        print(f"{'joint':14s} {'K N*m/rad':>10s} {'D':>7s} {'R2':>6s} {'rms N*m':>8s} {'tau rms':>8s} {'saturated':>9s} {'lag':>4s}")
        out[side] = {}
        for j, (name, c) in enumerate(cal.items(), 1):
            pos = df[f"{side}_position_{j}"].to_numpy(float)
            cmd = df[f"{side}_command_{j}"].to_numpy(float)
            if name == "gripper":
                goal = c["range_min"] + cmd / 100 * (c["range_max"] - c["range_min"])
            else:
                goal = (c["range_min"] + c["range_max"]) / 2 + cmd * 4096 / 360
            volt = np.median(df[f"{side}_voltage_{j}"]) / 10
            tau = (STALL * df[f"{side}_load_{j}"].to_numpy(float) / 1000 * volt / 12 * sign[j - 1])[::STEP]
            pos, goal = pos[::STEP], goal[::STEP]
            dq = np.gradient(pos) * RAD_PER_TICK * 30
            held = (np.arange(len(pos)) // 900) % 5 == 4
            best = None
            for lag in (0, 1, 2):  # command from `lag` steps earlier
                e = (np.roll(goal, lag) - pos) * RAD_PER_TICK
                lim = STALL * volt / 12
                sat = np.abs(tau) > 0.97 * lim
                m = ~held & ~sat
                K, D = np.linalg.lstsq(np.c_[e[m], -dq[m]], tau[m], rcond=None)[0]
                pred = np.clip(K * e, -lim, lim) - D * dq
                r = tau[held] - pred[held]
                r2 = 1 - np.sum(r**2) / np.sum((tau[held] - tau[held].mean()) ** 2)
                if best is None or r2 > best[2]:
                    best = (K, D, r2, np.sqrt(np.mean(r**2)), sat.mean(), lag)
            K, D, r2, rms, satf, lag = best
            print(f"{name:14s} {K:10.2f} {D:7.3f} {r2:6.2f} {rms:8.3f} {tau.std():8.3f} {satf:9.3f} {lag:4d}")
            out[side][name] = dict(K=float(K), D=float(D), lag_steps=lag, held_r2=float(r2), held_rms=float(rms))
    (ROOT / "calib" / "kd.json").write_text(json.dumps(dict(source=Path(csv).name, rate_hz=30, arms=out), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
