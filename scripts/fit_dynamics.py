"""Fit arm dynamics (gravity, inertia, friction) per follower arm from a contact-free log.

Model per joint:  tau_motor = Y(q, dq, ddq) @ theta_links + armature*ddq
                              + coulomb*tanh(dq/V0) + viscous*dq + offset
                              + mu*|gravity torque|*tanh(dq/V0)
The last term is load-dependent gear friction: the gears carry part of the load when
lowering and add to it when lifting. It needs the gravity torque, so the fit is repeated a
few times, each time using the gravity from the previous fit.
tau_motor = datasheet stall torque * PWM duty (the servo's `load` reading). The motor's
back-EMF ends up in the viscous term.
Rows where the joint is nearly still are left out of the fit: static friction holds the
arm there, so motor torque does not equal the dynamics.

Run:  uv run scripts/fit_dynamics.py logs/contact_XXXX.csv
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
URDF = ROOT / "assets" / "so101_new_calib.urdf"
STALL = 30.0 * 0.0980665  # N*m at 12 V, 100% duty (datasheet 30 kg*cm)
RAD_PER_TICK = 2 * np.pi / 4096
RATE = 60.0
V0 = 0.05  # rad/s, smoothing of the Coulomb sign
MOVING = 0.15  # rad/s, a joint counts as moving above this
ITERS = 4
BLOCK_S, HOLDOUT_EVERY = 30, 5  # every 5th 30 s block is held out
RIDGE = 1e-6


def load(csv, side):
    df = pd.read_csv(csv)
    col = lambda s: df[[f"{side}_{s}_{i}" for i in range(1, 7)]].to_numpy(float)
    q = (col("position") - 2048) * RAD_PER_TICK
    q = savgol_filter(q, 15, 3, axis=0)
    dq = savgol_filter(q, 15, 3, deriv=1, delta=1 / RATE, axis=0)
    ddq = savgol_filter(q, 15, 3, deriv=2, delta=1 / RATE, axis=0)
    volt = np.median(col("voltage")) / 10
    tau = STALL * col("load") / 1000 * volt / 12.0
    return df.t.to_numpy() - df.t.iloc[0], q, dq, ddq, tau


def features(model, data, q, dq, ddq):
    """Per sample, a (6, P) matrix. P = 10 per link + 5 per joint (the last 6 start at zero)."""
    n, nj = q.shape
    A = np.zeros((n, nj, 10 * nj + 4 * nj + nj))
    for k in range(n):
        A[k, :, : 10 * nj] = pin.computeJointTorqueRegressor(model, data, q[k], dq[k], ddq[k])
    for j in range(nj):
        b = 10 * nj + 4 * j
        A[:, j, b] = ddq[:, j]
        A[:, j, b + 1] = np.tanh(dq[:, j] / V0)
        A[:, j, b + 2] = dq[:, j]
        A[:, j, b + 3] = 1.0
    return A


def main(csv):
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    names = [model.names[i + 1] for i in range(model.nq)]
    out = {}
    for side in ("left", "right"):
        t, q, dq, ddq, tau = load(csv, side)
        # sign check: motor torque should point along velocity on average (friction)
        sign = np.ones(6)
        for j in range(6):
            m = np.abs(dq[:, j]) > MOVING
            if np.mean(tau[m, j] * np.sign(dq[m, j])) < 0:
                sign[j] = -1
        tau = tau * sign
        A = features(model, data, q, dq, ddq)
        moving = np.abs(dq) > MOVING
        held = (t // BLOCK_S).astype(int) % HOLDOUT_EVERY == HOLDOUT_EVERY - 1
        # each joint's rows scaled by its torque spread so small joints count too
        w = 1 / np.maximum(tau.std(0), 1e-3)
        tr = moving & ~held[:, None]
        y = (tau * w)[tr]
        z = np.zeros(6)
        Yg = np.stack([pin.computeJointTorqueRegressor(model, data, qk, z, z).copy() for qk in q])
        for _ in range(ITERS):
            X = (A * w[None, :, None])[tr]
            theta = np.linalg.solve(X.T @ X + RIDGE * np.eye(X.shape[1]) * len(X), X.T @ y)
            grav_fit = Yg @ theta[:60]
            for j in range(6):
                A[:, j, 84 + j] = np.abs(grav_fit[:, j]) * np.tanh(dq[:, j] / V0)
        pred = A @ theta
        ext = tau - pred
        grav_urdf = np.zeros_like(q)
        for k in range(0, len(q), 6):
            grav_urdf[k] = pin.computeGeneralizedGravity(model, data, q[k])
        # inertia check at the mean pose: fitted link inertia vs URDF, and the fitted armature
        qm = q.mean(0)
        M_urdf = np.diag(pin.crba(model, data, qm))
        link_torque = lambda acc: pin.computeJointTorqueRegressor(model, data, qm, z, acc) @ theta[:60]
        M_fit = np.array([(link_torque(np.eye(6)[j]) - link_torque(z))[j] for j in range(6)])
        sub = slice(0, len(q), 6)
        print(f"\n== {side} arm  (torque sign flips: {sign.astype(int).tolist()})")
        print(f"{'joint':14s} {'tau rms':>8s} {'train':>7s} {'held':>7s} {'held R2':>8s} {'still':>7s} "
              f"{'coul':>6s} {'visc':>6s} {'armat':>7s} {'mu':>5s} {'g corr':>7s} {'g fit/urdf':>10s} {'M link':>7s} {'M urdf':>7s}")
        rows = {}
        for j in range(6):
            mt, mh = tr[:, j], moving[:, j] & held
            st = ~moving[:, j] & held
            rms = lambda m: float(np.sqrt(np.mean(ext[m, j] ** 2))) if m.any() else float("nan")
            r2 = 1 - np.sum(ext[mh, j] ** 2) / np.sum((tau[mh, j] - tau[mh, j].mean()) ** 2)
            b = 60 + 4 * j
            gf, gu = grav_fit[sub, j], grav_urdf[sub, j]
            corr = np.corrcoef(gf, gu)[0, 1] if gu.std() > 1e-4 else float("nan")
            slope = float(gf @ gu / (gu @ gu)) if gu.std() > 1e-4 else float("nan")
            print(f"{names[j]:14s} {tau[moving[:, j], j].std():8.3f} {rms(mt):7.3f} {rms(mh):7.3f} {r2:8.2f} "
                  f"{rms(st):7.3f} {theta[b+1]:6.3f} {theta[b+2]:6.3f} {theta[b]:7.4f} {theta[84+j]:5.2f} {corr:7.2f} {slope:10.2f} {M_fit[j]:7.4f} {M_urdf[j]:7.4f}")
            rows[names[j]] = dict(held_rms=rms(mh), held_r2=float(r2), still_rms=rms(st))
        out[side] = dict(theta=theta.tolist(), torque_sign=sign.tolist(), joints=rows)
    dst = ROOT / "calib" / "dynamics.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(dict(source=Path(csv).name, stall_torque=STALL, v0=V0, urdf=URDF.name, arms=out), indent=1))
    print(f"\nsaved {dst}  (torques in N*m)")


if __name__ == "__main__":
    main(sys.argv[1])
