"""Run the agent pipeline on the real rig with a stock VLM on OpenRouter, up to the motion text. The robot does not move.

Captures three frames per camera 1 s apart, reads the joint state with torque left as it is, builds the
prompt, generates, runs tool calls (python sandbox, plan/memory edits) and stops at <motion> or after
--max-calls tool calls. Prints everything and saves the transcript, frames and last prompt to
logs/try_agent/<time>/.

    uv run python scripts/try_agent.py "touch the middle of the table with the right gripper"
"""

import argparse
import builtins
import base64
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.prompt import build_messages, inference_metadata  # noqa: E402
from agent.sandbox import Sandbox  # noqa: E402
from agent.tools import TOOLS, run_edit  # noqa: E402

CAMERAS = {"overhead": 0, "left_wrist": 2, "right_wrist": 1}  # OpenCV indices, checked 2027-01-01; can change on replug
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def capture(size=(640, 360)):
    caps = {name: cv2.VideoCapture(i) for name, i in CAMERAS.items()}
    frames = {name: [] for name in caps}
    for k in range(3):
        if k:
            time.sleep(1.0)
        for name, cap in caps.items():
            for _ in range(3):  # drop buffered frames
                cap.grab()
            ok, img = cap.read()
            if not ok:
                raise RuntimeError(f"camera {name} gave no frame")
            frames[name].append(Image.fromarray(cv2.cvtColor(cv2.resize(img, size), cv2.COLOR_BGR2RGB)))
    for cap in caps.values():
        cap.release()
    return frames


def read_state():
    from lerobot.robots.bi_so_follower import BiSOFollower, BiSOFollowerConfig
    from lerobot.robots.so_follower import SOFollowerConfig
    sys.path.insert(0, str(ROOT / "scripts"))
    from contact_log import load_ports

    ports = load_ports()
    robot = BiSOFollower(BiSOFollowerConfig(
        id="bimanual_follower",
        left_arm_config=SOFollowerConfig(port=ports["left_follower"]),
        right_arm_config=SOFollowerConfig(port=ports["right_follower"]),
    ))
    state = {}
    for side, arm in (("left", robot.left_arm), ("right", robot.right_arm)):
        arm.bus.connect()  # no torque change
        pos = arm.bus.sync_read("Present_Position")
        state[side] = [float(pos[j]) for j in JOINTS]
        arm.bus.disconnect(disable_torque=False)
    return state


def to_openai(messages):
    """Prompt-builder messages -> OpenAI chat format (images as JPEG data URLs, tool call ids)."""
    out, n = [], 0
    for m in messages:
        m = dict(m)
        if isinstance(m["content"], list):
            parts = []
            for item in m["content"]:
                if item["type"] == "image":
                    buf = io.BytesIO()
                    item["image"].save(buf, format="JPEG", quality=85)
                    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    parts.append(item)
            m["content"] = parts
        m.pop("reasoning_content", None)
        if "tool_calls" in m:
            n += 1
            m["tool_calls"] = [{"id": f"call_{n}", "type": "function",
                                "function": {"name": c["function"]["name"],
                                             "arguments": json.dumps(c["function"]["arguments"])}}
                               for c in m["tool_calls"]]
        if m["role"] == "tool":
            m["tool_call_id"] = f"call_{n}"
        out.append(m)
    return out


def api_key():
    if "OPENROUTER_API_KEY" in os.environ:
        return os.environ["OPENROUTER_API_KEY"]
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    sys.exit("Set OPENROUTER_API_KEY in the environment or in .env")


def chat(model, messages, think):
    # Qwen's recommended sampling; greedy decoding makes its thinking loop.
    sampling = ({"temperature": 0.6, "top_p": 0.95, "top_k": 20} if think
                else {"temperature": 0.7, "top_p": 0.8, "top_k": 20})
    body = {"model": model, "messages": to_openai(messages), "tools": TOOLS, **sampling,
            "max_tokens": 4000 if think else 1000, "reasoning": {"enabled": think}}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {api_key()}",
                                  "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.load(r)
    return data["choices"][0]["message"], data.get("usage", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--model", default="qwen/qwen3.5-9b")
    ap.add_argument("--no-think", dest="think", action="store_false", help="turn off reasoning before each reply")
    ap.add_argument("--max-calls", type=int, default=5)
    ap.add_argument("--speed", type=float, default=30.0)
    args = ap.parse_args()

    out = ROOT / "logs" / "try_agent" / time.strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    log_file = open(out / "transcript.txt", "w")

    def print(*a):  # noqa: A001  terminal and transcript
        builtins.print(*a)
        builtins.print(*a, file=log_file, flush=True)

    print(f"task: {args.task}\nmodel: {args.model}, thinking {'on' if args.think else 'off'}")
    frames = capture()
    for cam, imgs in frames.items():
        for when, img in zip(("2s", "1s", "now"), imgs):
            img.save(out / f"{cam}_{when}.jpg")
    state = read_state()
    print("state:", {k: [round(v) for v in q] for k, q in state.items()})

    sandbox = Sandbox()
    plan, memory, history = "", "", []
    try:
        for _ in range(args.max_calls + 1):
            messages = build_messages(args.task, frames, state, plan, memory, history,
                                      metadata=inference_metadata(args.speed))
            t = time.time()
            msg, usage = chat(args.model, messages, args.think)
            print(f"\n--- reply ({usage.get('prompt_tokens')} prompt tokens, {time.time() - t:.0f} s) ---")
            thinking = msg.get("reasoning")
            if thinking:
                print(f"[thinking] {thinking}")
            if msg.get("content"):
                print(msg["content"])
            calls = msg.get("tool_calls") or []
            if not calls:
                print("\n=== motion ===" if "<motion>" in (msg.get("content") or "") else "\n=== stopped: no tool call or motion ===")
                break
            call = calls[0]["function"]  # one call per turn, as in training
            name, cargs = call["name"], json.loads(call["arguments"] or "{}")
            print(f"[{name}] {json.dumps(cargs)}")
            if name == "python":
                result = sandbox.run(cargs.get("code", ""), state)
            elif name == "plan_diff":
                plan, result = run_edit(plan, cargs, "plan")
            elif name == "memory_diff":
                memory, result = run_edit(memory, cargs, "memory")
            else:
                result = f"Error: no tool named {name}"
            print(f"--- result ---\n{result}")
            history.append((name, cargs, result, thinking))
        else:
            print("\n=== stopped: too many tool calls ===")
        print(f"\nplan:\n{plan or '(empty)'}\nmemory:\n{memory or '(empty)'}")
        prompt = [{**m, "content": [i if i["type"] == "text" else {"type": "image"} for i in m["content"]]}
                  if isinstance(m["content"], list) else m for m in messages]
        (out / "last_prompt.json").write_text(json.dumps(prompt, indent=1))
        builtins.print(f"log: {out}")
    finally:
        sandbox.close()


if __name__ == "__main__":
    main()
