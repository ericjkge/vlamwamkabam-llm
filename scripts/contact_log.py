"""Bimanual teleop that also logs follower servo sensors to CSV. Stop with Ctrl+C.

Per follower servo: position, speed, load, voltage, temperature, current, plus the command
sent that step. A failed read is retried, then logged as empty cells with the error text, so
a dropout cannot hide what came before it. A servo's status byte, when nonzero, goes in the
`status` column as `id:0xNN`.

`--passive` only reads the followers: no teleop, no configuration write, no torque change.

Raw units (STS3215): position ticks (0-4095), speed ticks/s (signed), load 0.1% of max
torque (signed), voltage 0.1 V, temperature degC, current ~6.5 mA/tick (signed).
Command columns are in LeRobot's normalized units, as sent to `send_action`.
"""

import argparse
import csv
import time
from pathlib import Path

from lerobot.robots.bi_so_follower import BiSOFollower, BiSOFollowerConfig
from lerobot.robots.so_follower import SOFollowerConfig
from lerobot.teleoperators.bi_so_leader import BiSOLeader, BiSOLeaderConfig
from lerobot.teleoperators.so_leader import SOLeaderConfig

ROOT = Path(__file__).resolve().parent.parent
IDS = list(range(1, 7))
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SENSORS = ["position", "speed", "load", "voltage", "temperature", "current"]

# One raw sync read covers addr 56..70: position(56,2) speed(58,2) load(60,2) voltage(62,1)
# temperature(63,1) ... current(69,2). Little-endian, sign-magnitude where noted.
BLOCK_ADDR, BLOCK_LEN = 56, 15
READ_RETRIES = 2


def load_ports(path=ROOT / "ports.env"):
    """ports.env lines like LEFT_LEADER=/dev/tty... -> {"left_leader": "/dev/tty..."}."""
    ports = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            ports[key.strip().lower()] = value.strip()
    return ports


def _sm(lo, hi, sign_bit):
    v = lo | (hi << 8)
    mag = v & ((1 << sign_bit) - 1)
    return -mag if v & (1 << sign_bit) else mag


def read_sensors(arm):
    """One sync read of the sensor block for one follower arm.

    Returns ({sensor: [6 values]}, status) where status lists servos with a nonzero status byte.
    """
    rows = arm.bus._connected_bus.sync_read_raw_with_error(IDS, BLOCK_ADDR, BLOCK_LEN, retries=READ_RETRIES)
    out = {s: [] for s in SENSORS}
    flagged = []
    for motor_id, (data, err) in zip(IDS, rows, strict=True):
        o = lambda addr: data[addr - BLOCK_ADDR]  # noqa: E731
        out["position"].append(_sm(o(56), o(57), 15))
        out["speed"].append(_sm(o(58), o(59), 15))
        out["load"].append(_sm(o(60), o(61), 10))
        out["voltage"].append(o(62))
        out["temperature"].append(o(63))
        out["current"].append(_sm(o(69), o(70), 15))
        if err:
            flagged.append(f"{motor_id}:0x{err:02x}")
    return out, " ".join(flagged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--out", default=f"logs/contact_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    ap.add_argument("--passive", action="store_true", help="read followers only; no teleop, no torque change")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this long (default: until Ctrl+C)")
    args = ap.parse_args()

    ports = load_ports()
    robot = BiSOFollower(BiSOFollowerConfig(
        id="bimanual_follower",
        left_arm_config=SOFollowerConfig(port=ports["left_follower"]),
        right_arm_config=SOFollowerConfig(port=ports["right_follower"]),
    ))
    teleop = None
    if args.passive:
        robot.left_arm.bus.connect()
        robot.right_arm.bus.connect()
    else:
        teleop = BiSOLeader(BiSOLeaderConfig(
            id="bimanual_leader",
            left_arm_config=SOLeaderConfig(port=ports["left_leader"]),
            right_arm_config=SOLeaderConfig(port=ports["right_leader"]),
        ))
        robot.connect()
        teleop.connect()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ["t", "step_ms"]
    for side in ("left", "right"):
        header += [f"{side}_{s}_{m}" for s in SENSORS for m in IDS]
        header += [f"{side}_command_{m}" for m in IDS]
        header += [f"{side}_status", f"{side}_error"]
    f = open(out, "w", newline="")
    w = csv.writer(f)
    w.writerow(header)

    period = 1.0 / args.fps
    t0 = time.perf_counter()
    deadline = t0
    n = errs = late = 0
    print(f"Logging to {out}. Ctrl+C to stop.")
    try:
        while args.seconds is None or time.perf_counter() - t0 < args.seconds:
            tick = time.perf_counter()
            action = {}
            if teleop is not None:
                # Leader -> follower. Positions come from the sensor read, so no observation read.
                try:
                    action = teleop.get_action()
                    robot.send_action(action)
                except Exception as e:  # keep going so we capture the dropout
                    print(f"[{tick - t0:7.2f}s] send failed: {e}")

            row = [f"{tick - t0:.4f}", ""]
            for side, arm in (("left", robot.left_arm), ("right", robot.right_arm)):
                command = [action.get(f"{side}_{j}.pos", "") for j in JOINTS]
                try:
                    vals, status = read_sensors(arm)
                    for s in SENSORS:
                        row += vals[s]
                    row += command + [status, ""]
                except Exception as e:
                    errs += 1
                    row += [""] * (len(SENSORS) * len(IDS)) + command
                    row += ["", str(e).replace("\n", " ")[:120]]
            row[1] = f"{(time.perf_counter() - tick) * 1000:.2f}"
            w.writerow(row)
            n += 1
            if n % args.fps == 0:
                f.flush()

            # Fixed deadlines, so sleep overshoot does not accumulate into a lower rate.
            deadline += period
            remaining = deadline - time.perf_counter()
            if remaining < 0:
                late += 1
                deadline = time.perf_counter()
            else:
                if remaining > 0.002:
                    time.sleep(remaining - 0.002)
                while time.perf_counter() < deadline:
                    pass
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        elapsed = time.perf_counter() - t0
        rate = n / elapsed if elapsed > 0 else 0.0
        print(f"\nWrote {n} rows to {out}: {rate:.1f} Hz, {errs} failed arm reads, {late} late steps")
        if teleop is not None:
            devices = (teleop, robot)
        else:
            devices = (robot.left_arm.bus, robot.right_arm.bus)
        for dev in devices:
            try:
                # In passive mode torque was never touched, so leave it as it is.
                dev.disconnect(False) if args.passive else dev.disconnect()
            except Exception as e:
                print(f"disconnect error (expected after a dropout): {e}")


if __name__ == "__main__":
    main()
