"""Client side of the talking-head wizard. The heavy rendering lives in the
separate Ditto service (own venv, owns the vcam). Here we just synthesize speech
with Kokoro and POST the wav; barge-in hits /interrupt.

Kept a microservice split on purpose: Ditto needs torch-cu121/mediapipe/numpy-2
which would clash with the orchestrator's env.
"""
from __future__ import annotations

import io
import threading
import time
import urllib.request

import soundfile as sf

from .voice import Voice


class TalkingHeadSpeaker:
    def __init__(self, voice: Voice, url: str = "http://127.0.0.1:8400"):
        self.voice = voice
        self.url = url

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.read().strip() == b"ok"
        except Exception:
            return False

    def _post(self, path: str, data: bytes | None = None):
        req = urllib.request.Request(self.url + path, data=data, method="POST")
        if data is not None:
            req.add_header("Content-Type", "application/octet-stream")
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.read()

    def speak(self, text: str, should_stop=lambda: False) -> bool:
        """Synth -> POST /speak (blocks in the service until spoken). Returns
        False if interrupted via barge-in."""
        audio, sr = self.voice.synth(text)
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV")
        data = buf.getvalue()

        done = threading.Event()
        ok = {"v": True}

        def post():
            try:
                self._post("/speak", data)
            except Exception:
                ok["v"] = False
            finally:
                done.set()

        threading.Thread(target=post, daemon=True).start()
        while not done.is_set():
            if should_stop():
                try:
                    self._post("/interrupt")
                except Exception:
                    pass
                ok["v"] = False
                done.wait(2)
                break
            time.sleep(0.03)
        return ok["v"]


class NoOpFace:
    """Stand-in face for the wizard scene — the Ditto service owns the vcam, so
    the orchestrator's face calls become no-ops."""
    def __init__(self, *a, **k):
        self._stop = threading.Event()

    def set_emotion(self, *a, **k): pass
    def set_logical_state(self, *a, **k): pass
    def set_mouth(self, *a, **k): pass
    def run(self): self._stop.wait()
    def stop(self): self._stop.set()
