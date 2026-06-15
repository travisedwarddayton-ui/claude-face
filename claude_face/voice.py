"""Voice: warm local TTS (Kokoro) + chunked playback that emits an amplitude
envelope for lip-sync. Playback is abortable mid-sentence for barge-in.
"""
from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np

from .config import VoiceCfg

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
ONNX = os.path.join(MODELS_DIR, "kokoro-v1.0.onnx")
VOICES = os.path.join(MODELS_DIR, "voices-v1.0.bin")


class Voice:
    def __init__(self, cfg: VoiceCfg):
        self.cfg = cfg
        from kokoro_onnx import Kokoro
        self.kokoro = Kokoro(ONNX, VOICES)
        self._mouth_smooth = 0.0

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        audio, sr = self.kokoro.create(
            text, voice=self.cfg.voice, speed=self.cfg.speed, lang="en-us")
        return np.asarray(audio, dtype=np.float32), sr

    def speak(self, text: str,
              on_amplitude: Callable[[float], None],
              should_stop: Callable[[], bool] = lambda: False) -> bool:
        """Synthesize + play `text`. Returns False if interrupted (barge-in)."""
        import sounddevice as sd
        audio, sr = self.synth(text)
        hop = int(sr * 0.03)                      # 30ms frames ~ render rate
        idx = 0
        with sd.OutputStream(samplerate=sr, channels=1, dtype="float32") as out:
            while idx < len(audio):
                if should_stop():
                    on_amplitude(0.0)
                    return False
                frame = audio[idx:idx + hop]
                idx += hop
                # amplitude envelope -> mouth openness
                rms = float(np.sqrt(np.mean(frame ** 2)) + 1e-9)
                level = min(1.0, rms * 11.0)
                self._mouth_smooth += (level - self._mouth_smooth) * 0.5
                on_amplitude(self._mouth_smooth)
                out.write(frame.reshape(-1, 1))
        on_amplitude(0.0)
        return True
