"""TTS -> STT round trip: prove voice synthesizes and ears transcribe."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import resample_poly

from claude_face.config import Config
from claude_face.voice import Voice
from claude_face.ears import Ears

cfg = Config()
sentence = "The glowing orb can hear you and speak back in real time."

print("synthesizing...")
v = Voice(cfg.voice)
audio, sr = v.synth(sentence)
print(f"  got {len(audio)/sr:.2f}s @ {sr}Hz, peak={np.abs(audio).max():.3f}")

# resample 24k -> 16k for whisper
audio16 = resample_poly(audio, 16000, sr).astype(np.float32)

print("transcribing...")
ears = Ears(cfg.ears, on_final=lambda t: None)
ears._load()
text = ears._transcribe(audio16)
print(f"  said : {sentence!r}")
print(f"  heard: {text!r}")

# crude word-overlap score
a = set(sentence.lower().strip(".").split())
b = set(text.lower().strip(".").split())
overlap = len(a & b) / max(1, len(a))
print(f"  word overlap: {overlap:.0%}")
assert overlap >= 0.7, "round trip failed"
print("ROUND TRIP OK")
