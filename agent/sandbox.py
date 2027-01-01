"""Python sandbox for the agent: runs a script and returns what it prints.

A warm worker process runs each script in fresh globals with numpy and the helpers pre-loaded.
The value of a final bare expression is printed, as in a notebook.
A script that runs past the timeout is killed and the worker restarted.

This is isolation from crashes and hangs, not a security boundary: scripts can still import
modules, read files and use the network.
"""

import ast
import contextlib
import io
import multiprocessing as mp
import time
import traceback

MAX_OUTPUT = 2000  # characters returned to the agent
STARTUP_TIMEOUT = 60  # seconds for the worker to load the helpers


def _worker(conn):
    import numpy as np

    from agent import helpers

    names = ["pixel_to_world", "world_to_pixel", "fk", "ik"]
    conn.send(("ready", ""))
    while True:
        msg = conn.recv()
        if msg is None:
            return
        code, state = msg
        helpers._state = state  # ik starts from the current joints
        g = {"__name__": "__main__", "np": np, "state": state}
        g.update({n: getattr(helpers, n) for n in names})
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                _run(code, g)
            except BaseException as e:  # noqa: BLE001 - report everything, including SystemExit
                # Show only the script's own lines and the error, not the sandbox or helper internals.
                frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == "<script>"]
                where = f"line {frames[-1].lineno}: " if frames else ""
                print(f"{where}{type(e).__name__}: {e}")
        conn.send(("done", out.getvalue() or "(no output; print what you need)"))


def _run(code, g):
    """Run a script; like a notebook, print the value of a final bare expression."""
    tree = ast.parse(code, "<script>")
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, "<script>", "exec"), g)
    if last is not None:
        value = eval(compile(ast.Expression(last.value), "<script>", "eval"), g)
        if value is not None:
            print(repr(value))


class Sandbox:
    def __init__(self, timeout=10.0):
        self.timeout = timeout
        self._ctx = mp.get_context("spawn")
        self._start()

    def _start(self):
        self._conn, child = self._ctx.Pipe()
        self._proc = self._ctx.Process(target=_worker, args=(child,), daemon=True)
        self._proc.start()
        # Loading the helpers takes a few seconds; don't count it against a script's time.
        if not self._conn.poll(STARTUP_TIMEOUT) or self._conn.recv()[0] != "ready":
            self._proc.kill()
            raise RuntimeError("sandbox worker failed to start")

    def run(self, code, state=None):
        """Run `code`; `state` is exposed to it as the variable `state`. Returns printed output."""
        self._conn.send((code, state))
        deadline = time.monotonic() + self.timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not self._conn.poll(left):
                self._proc.kill()
                self._proc.join()
                self._start()
                return f"Error: script ran longer than {self.timeout:g} s and was stopped."
            try:
                msg = self._conn.recv()
            except EOFError:  # the worker died, e.g. the script called os._exit
                self._proc.join()
                self._start()
                return "Error: the script crashed the Python process."
            text = msg[1]
            if len(text) > MAX_OUTPUT:
                text = text[:MAX_OUTPUT] + f"\n[output cut at {MAX_OUTPUT} characters]"
            return text

    def close(self):
        with contextlib.suppress(Exception):
            self._conn.send(None)
        self._proc.join(timeout=2)
        if self._proc.is_alive():
            self._proc.kill()
