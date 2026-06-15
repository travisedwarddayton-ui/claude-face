"""The wizard's eyes. The Insta360 is dedicated to the avatar: we hold it open
with a background reader so each turn gets an instant, fresh frame (no ffmpeg
spawn, no contention — OBS owns the Cam Link separately).

Camera kinds:
  - "v4l2": a dedicated device we hold open via OpenCV (e.g. the Insta360)
  - "obs" : screenshot an OBS source over websocket (for a camera OBS owns)
"""
from __future__ import annotations

import base64
import threading
import time

import cv2

from .config import VisionCfg


class Vision:
    def __init__(self, cfg: VisionCfg):
        self.cfg = cfg
        self._stop = threading.Event()
        self.caps: dict[str, cv2.VideoCapture] = {}
        self.latest: dict[str, "any"] = {}
        for label, kind, target in cfg.cameras:
            if kind == "v4l2":
                cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if cap.isOpened():
                    self.caps[target] = cap
                    threading.Thread(target=self._reader, args=(target, cap),
                                     daemon=True).start()

    def _reader(self, target: str, cap: cv2.VideoCapture):
        while not self._stop.is_set():
            ok, frame = cap.read()
            if ok:
                self.latest[target] = frame
            else:
                time.sleep(0.05)

    @staticmethod
    def _encode(frame) -> str | None:
        h, w = frame.shape[:2]
        if w > 1024:
            frame = cv2.resize(frame, (1024, int(h * 1024 / w)))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return base64.b64encode(buf).decode() if ok else None

    def _grab_obs(self, source: str) -> str | None:
        try:
            import obsws_python as obs
            cl = obs.ReqClient(host="localhost", port=4455, password=self.cfg.pw, timeout=5)
            r = cl.get_source_screenshot(source, "jpg", 1024, 576, 75)
            data = r.image_data.split(",", 1)[1]
            return data if len(data) > 2000 else None
        except Exception:
            return None

    def capture(self) -> list[dict]:
        if not self.cfg.enabled:
            return []
        out = []
        for label, kind, target in self.cfg.cameras:
            b64 = None
            if kind == "v4l2":
                frame = self.latest.get(target)
                if frame is not None:
                    b64 = self._encode(frame)
            elif kind == "obs":
                b64 = self._grab_obs(target)
            if b64:
                out.append({"label": label, "b64": b64})
        return out

    def stop(self):
        self._stop.set()
        for c in self.caps.values():
            c.release()
