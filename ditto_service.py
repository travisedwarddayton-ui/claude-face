"""Persistent Ditto talking-head service (runs in the ditto venv).

Loads the model + wizard portrait ONCE, owns the virtual camera and audio
playback. Streams a gentle idle loop to the vcam; on /speak it generates
lip-synced frames from the posted wav and plays them (frames+audio) in sync,
streaming frames as they're produced so latency stays low. /interrupt cuts it
off (barge-in). The wizard portrait already contains the chamber, so each frame
is wizard+background — no extra compositing.

  POST /speak      body = wav bytes  -> blocks until spoken (or interrupted)
  POST /interrupt                    -> stop current speech now
  GET  /health                       -> "ok" once warm
"""
import os, sys, io, math, time, threading, queue
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
ROOT = "/mnt/projects/dev/ditto-talkinghead"
sys.path.insert(0, ROOT)

import numpy as np
import librosa
import cv2
import soundfile as sf
import sounddevice as sd
import pyvirtualcam
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from stream_pipeline_offline import StreamSDK

DATA_ROOT = f"{ROOT}/checkpoints/ditto_pytorch"
CFG = f"{ROOT}/checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"
PORTRAIT = os.environ.get("WIZARD", "/mnt/projects/dev/claude-face/claude_face/assets/wizard_trim_3.png")
VCAM = os.environ.get("VCAM", "/dev/video10")
OW, OH, FPS = 1280, 960, 25
PORT = int(os.environ.get("DITTO_PORT", "8400"))
PREBUFFER = 10            # frames to buffer before starting playback (~0.4s)


def log(m): print(m, flush=True)


class FrameSDK(StreamSDK):
    """Capture rendered frames into a live list instead of writing mp4."""
    def _writer_worker(self):
        while not self.stop_event.is_set():
            try:
                item = self.writer_queue.get(timeout=1)
            except queue.Empty:
                continue
            if item is None:
                break
            self.frames.append(item)          # HxWx3 RGB
            self.writer_pbar.update()


class WizardService:
    def __init__(self):
        log("[ditto] loading model…")
        self.sdk = FrameSDK(CFG, DATA_ROOT)
        self.sdk.frames = []
        self._lock = threading.Lock()

        # playback state shared with the vcam thread
        self.cur_frames: list = []
        self.speak_idx = 0
        self.speaking = False
        self.gen_done = True
        self.interrupt = False
        self.last_frame = None
        self.speak_done = threading.Event()
        self.idle_idx = 0

        log("[ditto] generating idle loop…")
        self.idle_frames = self._fit_all(self._generate(np.zeros((int(2.6 * 16000),), np.float32)))
        # ping-pong so the loop doesn't jump
        self.idle_frames = self.idle_frames + self.idle_frames[::-1]
        self.last_frame = self.idle_frames[0]
        log(f"[ditto] idle loop: {len(self.idle_frames)} frames")

        threading.Thread(target=self._vcam_loop, daemon=True).start()

    # ---- frame generation (blocks; appends to sdk.frames live) ----
    def _generate(self, audio16: np.ndarray) -> list:
        self.sdk.frames = []
        self.sdk.setup(PORTRAIT, "/tmp/_ditto_dummy.mp4")
        num_f = math.ceil(len(audio16) / 16000 * FPS)
        self.sdk.setup_Nd(N_d=num_f, fade_in=-1, fade_out=-1)
        aud_feat = self.sdk.wav2feat.wav2feat(audio16)
        self.sdk.audio2motion_queue.put(aud_feat)
        self.sdk.close()
        return list(self.sdk.frames)

    def _fit(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        s = min(OW / w, OH / h)
        nw, nh = int(w * s), int(h * s)
        r = cv2.resize(rgb, (nw, nh))
        canvas = np.zeros((OH, OW, 3), np.uint8)
        x, y = (OW - nw) // 2, (OH - nh) // 2
        canvas[y:y + nh, x:x + nw] = r
        return canvas[:, :, ::-1].copy()        # RGB -> BGR for the vcam/OBS

    def _fit_all(self, frames): return [self._fit(f) for f in frames]

    # ---- the vcam writer: idle, or the speaking sequence (streamed) ----
    def _vcam_loop(self):
        with pyvirtualcam.Camera(OW, OH, FPS, device=VCAM,
                                 fmt=pyvirtualcam.PixelFormat.BGR) as cam:
            log(f"[ditto] vcam live on {VCAM}")
            while True:
                if self.interrupt:
                    self.speaking = False
                    sd.stop()
                    self.interrupt = False
                    self.speak_done.set()
                if self.speaking:
                    if self.speak_idx < len(self.cur_frames):
                        self.last_frame = self._fit(self.cur_frames[self.speak_idx])
                        self.speak_idx += 1
                    elif self.gen_done:
                        self.speaking = False
                        self.speak_done.set()
                frame = self.last_frame
                if not self.speaking:
                    frame = self.idle_frames[self.idle_idx % len(self.idle_frames)]
                    self.idle_idx += 1
                cam.send(np.ascontiguousarray(frame))
                cam.sleep_until_next_frame()

    # ---- speak: generate (background) + play synced, block till done ----
    def speak(self, wav_bytes: bytes):
        with self._lock:
            audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio16 = librosa.resample(audio, orig_sr=sr, target_sr=16000) if sr != 16000 else audio

            self.cur_frames = []
            self.speak_idx = 0
            self.gen_done = False
            self.interrupt = False
            self.speak_done.clear()

            def gen():
                try:
                    self.sdk.frames = self.cur_frames     # writer appends here live
                    self.sdk.setup(PORTRAIT, "/tmp/_ditto_dummy.mp4")
                    num_f = math.ceil(len(audio16) / 16000 * FPS)
                    self.sdk.setup_Nd(N_d=num_f, fade_in=-1, fade_out=-1)
                    self.sdk.audio2motion_queue.put(self.sdk.wav2feat.wav2feat(audio16))
                    self.sdk.close()
                finally:
                    self.gen_done = True

            t = threading.Thread(target=gen, daemon=True)
            t.start()

            # prebuffer a few frames, then start audio + frame playback together
            while len(self.cur_frames) < PREBUFFER and not self.gen_done:
                time.sleep(0.01)
            sd.play(audio, sr)
            self.speaking = True
            self.speak_done.wait()                # vcam loop signals completion
            sd.stop()
            t.join(timeout=2)

    def stop_speaking(self):
        self.interrupt = True


SVC: WizardService | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _ok(self, body=b"ok"):
        self.send_response(200); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._ok(b"ok")
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n) if n else b""
        if self.path == "/speak":
            SVC.speak(body); self._ok()
        elif self.path == "/interrupt":
            SVC.stop_speaking(); self._ok()
        else:
            self.send_response(404); self.end_headers()


if __name__ == "__main__":
    SVC = WizardService()
    log(f"[ditto] ready on :{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
