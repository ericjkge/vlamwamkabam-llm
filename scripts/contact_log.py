"""Bimanual teleop that also logs follower servo sensors (voltage, current, load, temp) to CSV.

Keeps running through bus dropouts: a failed read is logged as empty cells plus an error
column, so a crash can't hide the moments right before it. Stop with Ctrl+C.

Raw units (STS3215): voltage 0.1 V, current ~6.5 mA/tick, load 0.1% of max torque (signed),
temperature degC, position ticks (0-4095).
"""

import argparse
import csv
import time
from pathlib import Path

from lerobot.robots.bi_so_follower import BiSOFollower, BiSOFollowerConfig
from lerobot.robots.so_follower import SOFollowerConfig
from lerobot.teleoperators.bi_so_leader import BiSOLeader, BiSOLeaderConfig
from lerobot.teleoperators.so_leader import SOLeaderConfig

PORTS = {
    "left_leader": "/dev/tty.usbmodem5CE70037381",
    "right_leader": "/dev/tty.usbmodem5CBD0110351",
    "left_follower": "/dev/tty.usbmodem5CE70005371",
    "right_follower": "/dev/tty.usbmodem5CE70035571",
}
IDS = list(range(1, 7))
SENSORS = ["present_position", "present_load", "present_voltage", "present_temperature", "present_current"]

# One raw sync read covers addr 56..70: position(56,2) speed(58,2) load(60,2) voltage(62,1)
# temperature(63,1) ... current(69,2). Little-endian, sign-magnitude where noted.
BLOCK_ADDR, BLOCK_LEN = 56, 15


def _sm(lo, hi, sign_bit):
    v = lo | (hi << 8)
    mag = v & ((1 << sign_bit) - 1)
    return -mag if v & (1 << sign_bit) else mag


def read_sensors(arm):
    """One sync read of all sensor registers for one follower arm -> {sensor: [6 values]}."""
    rows = arm.bus._connected_bus.sync_read_raw_with_error(IDS, BLOCK_ADDR, BLOCK_LEN, retries=0)
    out = {s: [] for s in SENSORS}
    for data, _err in rows:
        o = lambda addr: data[addr - BLOCK_ADDR]
        out["present_position"].append(_sm(o(56), o(57), 15))
        out["present_load"].append(_sm(o(60), o(61), 10))
        out["present_voltage"].append(o(62))
        out["present_temperature"].append(o(63))
        out["present_current"].append(_sm(o(69), o(70), 15))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--out", default=f"logs/contact_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    args = ap.parse_args()

    robot = BiSOFollower(BiSOFollowerConfig(
        id="bimanual_follower",
        left_arm_config=SOFollowerConfig(port=PORTS["left_follower"]),
        right_arm_config=SOFollowerConfig(port=PORTS["right_follower"]),
    ))
    teleop = BiSOLeader(BiSOLeaderConfig(
        id="bimanual_leader",
        left_arm_config=SOLeaderConfig(port=PORTS["left_leader"]),
        right_arm_config=SOLeaderConfig(port=PORTS["right_leader"]),
    ))
    robot.connect()
    teleop.connect()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ["t", "step_ms"]
    for side in ("left", "right"):
        header += [f"{side}_{s}_{m}" for s in SENSORS for m in IDS]
        header += [f"{side}_error"]
    f = open(out, "w", newline="")
    w = csv.writer(f)
    w.writerow(header)

    period = 1.0 / args.fps
    t0 = time.perf_counter()
    n = errs = 0
    print(f"Logging to {out}. Ctrl+C to stop.")
    try:
        while True:
            tick = time.perf_counter()
            # Teleop: leader -> follower. Skip the observation read (positions come from the sensor read).
            try:
                robot.send_action(teleop.get_action())
            except Exception as e:  # keep going so we capture the dropout
                print(f"[{tick - t0:7.2f}s] send failed: {e}")

            row = [f"{tick - t0:.4f}", ""]
            for side, arm in (("left", robot.left_arm), ("right", robot.right_arm)):
                try:
                    vals = read_sensors(arm)
                    for s in SENSORS:
                        row += vals[s]
                    row.append("")
                except Exception as e:
                    errs += 1
                    row += [""] * (len(SENSORS) * len(IDS))
                    row.append(str(e).replace("\n", " ")[:120])
            row[1] = f"{(time.perf_counter() - tick) * 1000:.2f}"
            w.writerow(row)
            n += 1
            if n % args.fps == 0:
                f.flush()
            time.sleep(max(0.0, period - (time.perf_counter() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        print(f"\nWrote {n} rows ({errs} failed arm reads) to {out}")
        for dev in (teleop, robot):
            try:
                dev.disconnect()
            except Exception as e:
                print(f"disconnect error (expected after a dropout): {e}")


if __name__ == "__main__":
    main()
