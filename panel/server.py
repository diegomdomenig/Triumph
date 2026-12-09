"""Control panel for the phone bots: pick a game, start the bot, take over and hand back.

    python3 panel/server.py          # opens http://localhost:8765 in the browser

Standard library only. The bots run as separate processes (`<game>/tools/play.py`) with
TRIUMPH_PANEL=1; the panel sends them `pause` / `resume` / `stop` on stdin and reads their
output (see phone/control.py). WebDriverAgent is started with phone/start.sh.
"""
import argparse
import collections
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "panel", "index.html")
WDA = "http://localhost:8100"

GAMES = {
    "brickbreaker": dict(name="BrickBreaker", dir="BrickBreaker", binary="target/release/brick",
                         start="Start on the aim screen, before the first shot.",
                         handback="The bot waits for the aim screen and shoots from there."),
    "blockblast": dict(name="Block Blast", dir="BlockBlast", binary="target/release/bbot",
                       start="Start once the first tray is showing.",
                       handback="The bot reads the board and tray again. Its streak count starts from 0."),
    "solitaire": dict(name="Solitaire", dir="Solitaire", binary="target/release/solitaire",
                      start="Start on a freshly dealt game.",
                      handback="The bot relearns the stock by going round it once (a recycle), "
                               "and probes face-down cards again."),
}


def bot_python(game_dir):
    """A Python with OpenCV and numpy: the shared .venv, else the game's own."""
    for d in (ROOT, os.path.join(ROOT, game_dir)):
        py = os.path.join(d, ".venv", "bin", "python")
        if os.path.exists(py):
            return py
    return sys.executable


class Panel:
    def __init__(self):
        self.lock = threading.Lock()
        self.log = collections.deque(maxlen=3000)      # (id, source, text)
        self.next_id = 0
        self.wda = "unknown"                            # up / down / starting
        self.wda_proc = None
        self.game = None
        self.bot = None                                 # subprocess
        self.state = "idle"     # idle / starting / running / pausing / paused / stopping / finished
        self.exit_code = None
        threading.Thread(target=self._watch_wda, daemon=True).start()

    # ---- log ---------------------------------------------------------------------------------

    def add(self, source, text):
        with self.lock:
            self.log.append((self.next_id, source, text))
            self.next_id += 1

    def snapshot(self, since):
        with self.lock:
            lines = [dict(id=i, src=s, text=t) for i, s, t in self.log if i >= since]
            return dict(wda=self.wda, game=self.game, state=self.state, exit_code=self.exit_code,
                        games={k: dict(name=g["name"], start=g["start"], handback=g["handback"],
                                       built=os.path.exists(os.path.join(ROOT, g["dir"], g["binary"])))
                               for k, g in GAMES.items()},
                        log=lines)

    # ---- WebDriverAgent ----------------------------------------------------------------------

    @staticmethod
    def wda_ok():
        """WDA answers /status even when it is half dead (after the phone was unplugged), so also
        ask for the screen size, which needs a working XCTest connection."""
        try:
            for path in ("/status", "/wda/screen"):
                with urllib.request.urlopen(WDA + path, timeout=2) as r:
                    if r.status != 200:
                        return False
            return True
        except Exception:
            return False

    def _watch_wda(self):
        while True:
            ok = self.wda_ok()
            with self.lock:
                starting = self.wda_proc is not None and self.wda_proc.poll() is None and not ok
                new = "up" if ok else "starting" if starting else "down"
                changed, self.wda = new != self.wda, new
            if changed:
                self.add("panel", f"WebDriverAgent is {new}")
            time.sleep(2)

    def start_wda(self):
        # Stop anything left over (a half-dead WDA keeps answering /status), then start fresh.
        subprocess.run(["pkill", "-f", "iproxy 8100:8100"], capture_output=True)
        subprocess.run(["pkill", "-f", "xcodebuild.*WebDriverAgent"], capture_output=True)
        time.sleep(1)
        self.add("panel", "starting WebDriverAgent (about 20 s; first build takes longer)")
        p = subprocess.Popen(["sh", os.path.join(ROOT, "phone", "start.sh")], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             start_new_session=True)
        with self.lock:
            self.wda_proc, self.wda = p, "starting"
        threading.Thread(target=self._pipe, args=(p, "wda"), daemon=True).start()

    # ---- bot ---------------------------------------------------------------------------------

    def start_bot(self, game):
        if game not in GAMES:
            raise ValueError("unknown game")
        with self.lock:
            if self.bot and self.bot.poll() is None:
                raise ValueError("a bot is already running")
        g = GAMES[game]
        cwd = os.path.join(ROOT, g["dir"])
        if not os.path.exists(os.path.join(cwd, g["binary"])):
            raise ValueError(f"{g['name']} is not built: run `cargo build --release` in {g['dir']}")
        env = dict(os.environ, TRIUMPH_PANEL="1", PYTHONUNBUFFERED="1")
        p = subprocess.Popen([bot_python(g["dir"]), "-u", "tools/play.py"], cwd=cwd, env=env,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, start_new_session=True)
        with self.lock:
            self.bot, self.game, self.state, self.exit_code = p, game, "starting", None
        self.add("panel", f"started the {g['name']} bot")
        threading.Thread(target=self._pipe, args=(p, "bot"), daemon=True).start()

    def send(self, cmd):
        with self.lock:
            p = self.bot
            if not p or p.poll() is not None:
                raise ValueError("no bot is running")
            if cmd == "pause" and self.state == "running":
                self.state = "pausing"
            elif cmd == "stop":
                self.state = "stopping"
        try:
            p.stdin.write(cmd + "\n")
            p.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        if cmd == "stop":
            threading.Thread(target=self._kill_later, args=(p,), daemon=True).start()

    @staticmethod
    def _kill_later(p, grace=3.0):
        """A bot only sees `stop` at its next checkpoint; if it is busy waiting, end it."""
        try:
            p.wait(grace)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)

    def _pipe(self, p, source):
        for line in p.stdout:
            line = line.rstrip("\n")
            if source == "bot" and line.startswith("@@ "):
                with self.lock:
                    if self.bot is p:
                        self.state = line[3:].strip()
                continue
            self.add(source, line)
        code = p.wait()
        if source == "bot":
            with self.lock:
                if self.bot is p:
                    self.state, self.exit_code = "finished", code
            self.add("panel", f"the bot stopped (exit code {code})")
        else:
            self.add("panel", f"phone/start.sh exited (code {code})")

    def shutdown(self):
        with self.lock:
            p = self.bot
        if p and p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)


def handler(panel):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif self.path.startswith("/api/state"):
                since = int(self.path.partition("since=")[2] or 0)
                self._send(200, json.dumps(panel.snapshot(since)))
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            try:
                if self.path == "/api/wda/start":
                    panel.start_wda()
                elif self.path == "/api/start":
                    panel.start_bot(body.get("game"))
                elif self.path == "/api/takeover":
                    panel.send("pause")
                elif self.path == "/api/handback":
                    panel.send("resume")
                elif self.path == "/api/stop":
                    panel.send("stop")
                else:
                    return self._send(404, json.dumps({"error": "not found"}))
                self._send(200, json.dumps({"ok": True}))
            except ValueError as e:
                self._send(400, json.dumps({"error": str(e)}))
    return H


def main():
    ap = argparse.ArgumentParser(description="Control panel for the phone bots")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    panel = Panel()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(panel))
    url = f"http://localhost:{args.port}"
    print(f"control panel at {url}  (Ctrl-C to quit; WebDriverAgent keeps running)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        panel.shutdown()


if __name__ == "__main__":
    main()
