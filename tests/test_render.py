"""Render expression frames to PNG to visually inspect the orb (no vcam)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from PIL import Image
from claude_face.config import Config
from claude_face.face import OrbFace

cfg = Config()
orb = OrbFace(cfg)
orb._init_gl()
print("GL context OK:", orb._ctx.info["GL_RENDERER"])

cases = [
    ("neutral", 1.0, 0.0),
    ("joy", 1.0, 0.4),       # smiling, mouth slightly open
    ("surprise", 1.0, 0.7),  # wide eyes, mouth open
    ("thinking", 1.0, 0.0),
    ("sadness", 1.0, 0.0),
]
for name, inten, mouth in cases:
    orb.set_emotion(name, inten)
    orb.set_mouth(mouth)
    # converge smoothing
    for _ in range(120):
        orb._update(1/60, 1.0)
    frame = orb._draw(1.0)
    Image.fromarray(frame).save(f"/tmp/orb_{name}.png")
    print(f"saved /tmp/orb_{name}.png  params={orb.p}")
print("done")
