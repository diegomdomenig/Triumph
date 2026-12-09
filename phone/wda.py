"""Drive an iPhone through WebDriverAgent: live frames from the MJPEG stream, touches via W3C actions.

Expects WDA running on the phone with ports 8100 (HTTP) and 9100 (MJPEG) forwarded to localhost
(see phone/start.sh). Coordinates passed to tap/drag are screen pixels, the same space as the
frames; they are converted to points (pixels / scale) before being sent.
"""
import http.client
import json
import socket
import threading
import time
import urllib.request

import cv2
import numpy as np


class Phone:
    def __init__(self, host="localhost", port=8100, mjpeg_port=9100, fps=60, quality=80):
        self.base = f"http://{host}:{port}"
        self.host, self.mjpeg_port = host, mjpeg_port
        status = self._req("GET", "/status")
        self.sid = status.get("sessionId") or self._req("POST", "/session", {"capabilities": {}})["sessionId"]
        self.settings(waitForIdleTimeout=0, animationCoolOffTimeout=0,
                      mjpegServerFramerate=fps, mjpegServerScreenshotQuality=quality, mjpegScalingFactor=100)
        self.scale = self._req("GET", "/wda/screen")["scale"]
        self._jpeg, self._seq, self._t = None, 0, 0.0
        self._cv = threading.Condition()
        threading.Thread(target=self._stream, daemon=True).start()

    def _req(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(self.base + path, data=data, method=method,
                                   headers={"Content-Type": "application/json"})
        for attempt in range(3):         # WDA occasionally drops a connection without answering
            try:
                with urllib.request.urlopen(r, timeout=30) as f:
                    return json.load(f)["value"]
            except (ConnectionError, http.client.RemoteDisconnected):
                if attempt == 2:
                    raise
                time.sleep(0.3)

    def settings(self, **kw):
        return self._req("POST", f"/session/{self.sid}/appium/settings", {"settings": kw})

    # ---- frames

    def _stream(self):
        while True:
            try:
                s = socket.create_connection((self.host, self.mjpeg_port))
                s.sendall(b"GET / HTTP/1.0\r\n\r\n")
                buf = b""
                while True:
                    chunk = s.recv(1 << 17)
                    if not chunk:
                        break
                    buf += chunk
                    end = -1
                    # keep only the newest complete JPEG in the buffer
                    while True:
                        a = buf.find(b"\xff\xd8", end + 1)
                        b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                        if b < 0:
                            break
                        jpeg, end = buf[a:b + 2], b + 1
                    if end >= 0:
                        buf = buf[end + 1:]
                        with self._cv:
                            self._jpeg, self._seq, self._t = jpeg, self._seq + 1, time.time()
                            self._cv.notify_all()
            except OSError:
                time.sleep(0.5)

    def frame(self, newer_than=None, timeout=5.0):
        """Latest frame as a BGR array plus its sequence number.

        With `newer_than`, waits for a frame captured after that sequence number."""
        with self._cv:
            ok = self._cv.wait_for(lambda: self._jpeg is not None and (newer_than is None or self._seq > newer_than),
                                   timeout)
            if not ok:
                raise TimeoutError("no frame from the MJPEG stream (is iproxy forwarding 9100?)")
            jpeg, seq = self._jpeg, self._seq
        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), seq

    def wait_still(self, still_s=0.4, timeout=20.0, thr=2.0, region=None):
        """Wait until the screen (or `region` = (x0, y0, x1, y1) in pixels) stops changing."""
        t_end = time.time() + timeout
        img, seq = self.frame()
        prev, since = self._small(img, region), time.time()
        while time.time() < t_end:
            img, seq = self.frame(newer_than=seq)
            cur = self._small(img, region)
            if np.abs(cur - prev).mean() > thr:
                since = time.time()
            prev = cur
            if time.time() - since >= still_s:
                return img
        raise TimeoutError("screen kept changing")

    @staticmethod
    def _small(img, region):
        if region:
            x0, y0, x1, y1 = region
            img = img[y0:y1, x0:x1]
        return cv2.resize(img, (img.shape[1] // 8, img.shape[0] // 8), interpolation=cv2.INTER_AREA).astype(np.float32)

    # ---- touches (pixel coordinates)

    def _pt(self, x, y):
        return round(x / self.scale, 2), round(y / self.scale, 2)

    def gesture(self, steps):
        """Run one touch: steps = [(x, y, ms_to_get_there), ...]; down at the first, up after the last."""
        x, y = self._pt(*steps[0][:2])
        acts = [{"type": "pointerMove", "duration": 0, "x": x, "y": y}, {"type": "pointerDown"}]
        for sx, sy, ms in steps[1:]:
            x, y = self._pt(sx, sy)
            acts.append({"type": "pointerMove", "duration": int(ms), "x": x, "y": y})
        acts.append({"type": "pointerUp"})
        self._req("POST", f"/session/{self.sid}/actions", {"actions": [
            {"type": "pointer", "id": "finger1", "parameters": {"pointerType": "touch"}, "actions": acts}]})

    def tap(self, x, y, hold_ms=50):
        self.gesture([(x, y, 0), (x, y, hold_ms)])

    def drag(self, x0, y0, x1, y1, ms=300, hold_ms=100):
        """Press at (x0, y0), move to (x1, y1) over `ms`, hold `hold_ms` there, release."""
        self.gesture([(x0, y0, 0), (x1, y1, ms), (x1, y1, hold_ms)])
