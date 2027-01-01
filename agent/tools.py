"""System prompts, tool definitions and the plan/memory edit logic.

Demo data and inference use DEMO_SYSTEM with TOOLS; community data uses community_system() with
no tools (it has no plan, memory or tool calls). TOOLS is in the OpenAI function format that Qwen's chat template takes (`tools=`); the template
renders it as text at the top of the system turn. Motion is not a tool: the model writes
<motion>...</motion> as text, which triggers the action expert.
"""

from pathlib import Path

_PROMPTS = Path(__file__).with_name("prompts")
DEMO_SYSTEM = (_PROMPTS / "system_demo.md").read_text().strip()
_COMMUNITY_SYSTEM = (_PROMPTS / "system_community.md").read_text().strip()


def community_system(arms, cameras):
    """System prompt for a community dataset. arms: "left", "right" (a single arm placed in that
    slot) or "both"; cameras: the dataset's camera names. Community samples get no tools."""
    if arms == "both":
        desc = "Two SO-100/SO-101 arms. Left and right are the robot's own sides."
    else:
        desc = f"One SO-100/SO-101 arm, in the {arms} slot. The other slot's joint numbers are missing."
    return _COMMUNITY_SYSTEM.replace("{arms}", desc).replace("{cameras}", ", ".join(cameras))


def _edit_tool(name, description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "old": {"type": "string", "description": "Text to replace, copied exactly from the current text shown to you; it must appear exactly once. One whole line is usually enough. Leave empty to add lines at the end."},
                    "new": {"type": "string", "description": "The text to put in its place. Leave empty to delete the old text."},
                },
                "required": ["old", "new"],
            },
        },
    }


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Run a Python script and return what it prints. Use it to compute positions, distances, shapes, counts or game moves. It cannot move the robot. Print only what you need, briefly.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "The script."}},
                "required": ["code"],
            },
        },
    },
    _edit_tool("plan_diff", "Edit your plan, a checklist with one subtask per line, like \"- [ ] put a red block in the blue box\"; "
               "tick one by changing \"- [ ]\" to \"- [x]\". To write a new plan, put all its lines in one call. "
               "The result shows the updated plan."),
    _edit_tool("memory_diff", "Edit your memory, one short fact per line, like \"blue box: 1 red block\". "
               "The result shows the updated memory."),
]


def run_edit(text, args, what):
    """Run a plan_diff / memory_diff call. Returns (new text, tool result); on failure the text is
    unchanged and the result says why and shows the current text, so the model can retry."""
    try:
        text = apply_edit(text, args.get("old", ""), args.get("new", ""))
        return text, f"Done. Your {what} is now:\n{text or '(empty)'}"
    except ValueError as e:
        return text, f"Error: {e}. Your {what} is unchanged:\n{text or '(empty)'}"


def apply_edit(text, old, new):
    """Apply one plan_diff / memory_diff call to `text`. Raises ValueError if it does not apply."""
    old, new = old.strip("\n"), new.strip("\n")  # models often add stray newlines at the ends
    if old == "":
        return f"{text.rstrip()}\n{new}".strip("\n") if new else text
    n = text.count(old)
    if n != 1:
        raise ValueError(f"old text found {n} times; it must appear exactly once")
    text = text.replace(old, new)
    if new == "":  # tidy the empty line a deletion leaves
        text = "\n".join(ln for ln in text.splitlines() if ln.strip())
    return text
