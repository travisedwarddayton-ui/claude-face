"""Ears: mic -> Silero VAD endpointing -> faster-whisper transcription.

Emits two events the orchestrator cares about:
  on_speech_start()      -> user began talking (drives barge-in + 'listening')
  on_final(text: str)    -> a complete utterance was transcribed
"""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable

import numpy as np

from .config import EarsCfg


class Ears:
    def __init__(self, cfg: EarsCfg,
                 on_final: Callable[[str], None],
                 on_speech_start: Callable[[], None] | None = None):
        self.cfg = cfg
        self.on_final = on_final
        self.on_speech_start = on_speech_start or (lambda: None)
        self._stop = threading.Event()
        self._audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self._enabled = threading.Event()
        self._enabled.set()

    # mute while the avatar is speaking (unless we want barge-in on its own audio)
    def set_enabled(self, on: bool):
        (self._enabled.set if on else self._enabled.clear)()

    def stop(self):
        self._stop.set()

    def _load(self):
        import torch
        from silero_vad import load_silero_vad
        from faster_whisper import WhisperModel
        self._torch = torch
        self.vad = load_silero_vad()
        self.whisper = WhisperModel(
            self.cfg.whisper_model, device="cuda", compute_type=self.cfg.whisper_compute)

    def _vad_prob(self, chunk: np.ndarray) -> float:
        t = self._torch.from_numpy(chunk)
        with self._torch.no_grad():
            return float(self.vad(t, self.cfg.sample_rate).item())

    def _transcribe(self, audio: np.ndarray) -> str:
        segs, _ = self.whisper.transcribe(audio, language="en", beam_size=1,
                                          vad_filter=False)
        return " ".join(s.text for s in segs).strip()

    def _capture_thread(self):
        import sounddevice as sd
        sr = self.cfg.sample_rate
        block = int(sr * self.cfg.block_ms / 1000)        # 512 @ 32ms/16k

        def cb(indata, frames, time_info, status):
            if self._enabled.is_set():
                self._audio_q.put(indata[:, 0].copy())

        with sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                            blocksize=block, device=self.cfg.device_index,
                            callback=cb):
            self._stop.wait()

    def _process_thread(self):
        sr = self.cfg.sample_rate
        speaking = False
        started = False                          # on_speech_start fired this utterance?
        speech: list[np.ndarray] = []
        silence_ms = 0.0
        speech_ms = 0.0
        while not self._stop.is_set():
            try:
                chunk = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue
            dur_ms = len(chunk) / sr * 1000.0
            prob = self._vad_prob(chunk)
            voiced = prob >= self.cfg.vad_threshold

            if voiced:
                if not speaking:
                    speaking = True
                    speech_ms = 0.0
                    started = False
                speech.append(chunk)
                speech_ms += dur_ms
                silence_ms = 0.0
                # fire only after sustained speech -> robust barge-in, no blips
                if not started and speech_ms >= self.cfg.barge_in_debounce_ms:
                    started = True
                    self.on_speech_start()
            elif speaking:
                speech.append(chunk)            # keep trailing silence for context
                silence_ms += dur_ms
                if silence_ms >= self.cfg.silence_ms:
                    speaking = False
                    started = False
                    if speech_ms >= self.cfg.min_speech_ms:
                        audio = np.concatenate(speech)
                        text = self._transcribe(audio)
                        if text:
                            self.on_final(text)
                    speech = []

    def run(self):
        """Blocking. Loads models then spins capture + processing threads."""
        self._load()
        cap = threading.Thread(target=self._capture_thread, daemon=True)
        proc = threading.Thread(target=self._process_thread, daemon=True)
        cap.start(); proc.start()
        self._stop.wait()
