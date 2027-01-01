"""Prompt builder: one motion step as a Qwen3.5 chat, for training and inference.

build_messages returns OpenAI-style messages; render them with the Qwen3.5 processor:
    processor.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=...)    # demo
    processor.apply_chat_template(messages, add_generation_prompt=...)                 # community
The template puts TOOLS at the top of the system turn. Images stay as {"type": "image", "image": ...}
items, in the order they appear.

Layout: system prompt | user turn: task, metadata, frames, joint state, plan, memory (demo only) |
then this step's agent history (assistant tool calls and their results) | the motion (training target).
"""

import random

from agent.tools import DEMO_SYSTEM

TIMES = ("2 s ago", "1 s ago", "now")


def build_messages(task, frames, state, plan="", memory="", history=(), metadata=None,
                   motion=None, thinking=None, system=DEMO_SYSTEM):
    """One motion step.

    frames: {camera: [frame 2 s ago, 1 s ago, now]}; any image object the processor takes.
    state: {"left": 6 numbers or None, "right": ...}; None for an arm the dataset lacks.
    plan, memory: text; None leaves the section out (community data).
    system: DEMO_SYSTEM, or tools.community_system(...) for community data.
    history: this step's tool calls, as (tool name, arguments dict, result text[, thinking]).
    metadata: {"speed": seconds, "quality": 1-5, "mistake": bool}; missing keys are left out.
    motion: the <motion> text, added as the final assistant turn (training only).
    thinking: optional reasoning before the motion. Thinking goes in the turn's <think> block;
    None leaves it empty.
    """
    user = [{"type": "text", "text": f"Task: {task}\n"}]
    meta = format_metadata(metadata or {})
    if meta:
        user.append({"type": "text", "text": meta + "\n"})
    for camera, imgs in frames.items():
        for when, img in zip(TIMES[-len(imgs):], imgs):
            user += [{"type": "text", "text": f"\n{camera}, {when}: "}, {"type": "image", "image": img}]
    parts = ["Joint state:\n" + format_state(state)]
    if plan is not None:
        parts.append("Plan:\n" + (plan.strip() or "(empty)"))
    if memory is not None:
        parts.append("Memory:\n" + (memory.strip() or "(empty)"))
    user.append({"type": "text", "text": "\n\n" + "\n\n".join(parts)})

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for name, args, result, *think in history:
        messages.append(_assistant("", think[0] if think else None,
                                   tool_calls=[{"type": "function", "function": {"name": name, "arguments": args}}]))
        messages.append({"role": "tool", "content": result})
    if motion is not None:
        messages.append(_assistant(f"<motion>{motion}</motion>", thinking))
    return messages


def _assistant(content, thinking, **extra):
    msg = {"role": "assistant", "content": content, **extra}
    if thinking:
        msg["reasoning_content"] = thinking
    return msg


def format_metadata(meta):
    parts = []
    if "speed" in meta:
        parts.append(f"Episode length: {max(5, 5 * round(meta['speed'] / 5))} s.")
    if "quality" in meta:
        parts.append(f"Quality: {meta['quality']}/5.")
    if "mistake" in meta:
        parts.append(f"Mistake this step: {str(bool(meta['mistake'])).lower()}.")
    return " ".join(parts)


def format_state(state):
    def arm(q):
        return "missing" if q is None else ", ".join(f"{v:.0f}" for v in q)
    return f"left: {arm(state.get('left'))}\nright: {arm(state.get('right'))}"


def drop_metadata(meta, rng=random):
    """Training dropout: all metadata 15% of the time, each field another 5%."""
    if rng.random() < 0.15:
        return {}
    return {k: v for k, v in meta.items() if rng.random() >= 0.05}


def inference_metadata(speed):
    """What the robot is asked for at test time; speed is the task's 15th-percentile length."""
    return {"speed": speed, "quality": 5, "mistake": False}
