"""Pause, resume and stop for a bot run from the control panel (panel/server.py).

The panel writes one command per line to the bot's stdin: `pause`, `resume` or `stop`. The bot
calls `checkpoint()` between actions, so a pause takes effect once the current action is done.
State changes are printed as `@@ <state>` lines, which the panel picks out of the bot's output.

Run from a terminal (no TRIUMPH_PANEL=1 in the environment), the checkpoint does nothing.
"""
import os
import sys
import threading


class Control:
    def __init__(self, enabled=None):
        if enabled is None:
            enabled = os.environ.get("TRIUMPH_PANEL") == "1"
        self._go = threading.Event()
        self._go.set()
        self._stop = False
        if enabled:
            threading.Thread(target=self._read, daemon=True).start()
            report("running")

    def _read(self):
        for line in sys.stdin:
            cmd = line.strip()
            if cmd == "pause" and self._go.is_set():
                self._go.clear()
                report("pausing")
            elif cmd == "resume":
                self._go.set()
            elif cmd == "stop":
                self._stop = True
                self._go.set()
        self._stop = True               # stdin closed: the panel has gone away
        self._go.set()

    def checkpoint(self):
        """Call between actions. Blocks while paused; exits if told to stop.

        Returns True if the bot was paused: the player may have changed the game in the
        meantime, so everything the bot remembers about it must be read again."""
        if self._stop:
            self._exit()
        if self._go.is_set():
            return False
        report("paused")
        self._go.wait()
        if self._stop:
            self._exit()
        report("running")
        return True

    @staticmethod
    def _exit():
        print("stopped from the control panel", flush=True)
        sys.exit(0)


def report(state):
    print(f"@@ {state}", flush=True)
