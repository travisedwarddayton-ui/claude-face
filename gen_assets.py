"""Generate the LotR scene: a hooded wizard in a misty chamber, one image per
emotion (same seed -> same composition, only his expression/pose changes), with
a clear dark foreground where the crystal ball gets composited live.

Reuses the broll-poc FLUX.1-dev nf4 recipe. Run with that project's venv.
"""
import os, pathlib
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

MODEL = "/mnt/projects/dev/broll-poc/models/FLUX.1-dev"
OUT = pathlib.Path("/mnt/projects/dev/claude-face/claude_face/assets")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 70707
W, H = 1024, 768
STEPS = int(os.getenv("STEPS", "28"))

BASE = ("Cinematic Lord of the Rings style concept art, an ancient dark stone "
        "wizard's chamber filled with drifting mist and floating embers, dramatic "
        "volumetric god-rays, deep shadows. A hooded grey-bearded old wizard in "
        "tattered robes stands in the background on the LEFT side, {expr}, holding "
        "a tall wooden staff. The RIGHT foreground is empty dark stone with mist, "
        "leaving clear space. Moody, highly detailed, painterly, fantasy.")

EXPR = {
    "neutral":  "gazing calmly and watchfully",
    "joy":      "smiling warmly with kind crinkled eyes",
    "surprise": "eyes wide with astonishment, eyebrows raised high, mouth open",
    "anger":    "face stern and furious, scowling, staff raised",
    "sadness":  "looking sorrowful and weary, head bowed slightly",
    "fear":     "looking alarmed and fearful, recoiling",
    "thinking": "stroking his long beard thoughtfully, brow furrowed",
}

print("loading FLUX.1-dev (nf4)…", flush=True)
from diffusers import FluxPipeline, FluxTransformer2DModel, BitsAndBytesConfig as DiffBnb
from transformers import T5EncoderModel, BitsAndBytesConfig as TfBnb

dq = DiffBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
transformer = FluxTransformer2DModel.from_pretrained(MODEL, subfolder="transformer",
                                                     quantization_config=dq, torch_dtype=torch.bfloat16)
tq = TfBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
te2 = T5EncoderModel.from_pretrained(MODEL, subfolder="text_encoder_2",
                                     quantization_config=tq, torch_dtype=torch.bfloat16)
pipe = FluxPipeline.from_pretrained(MODEL, transformer=transformer, text_encoder_2=te2,
                                    torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
print("loaded.", flush=True)

import sys
only = sys.argv[1:] or list(EXPR)
for name in only:
    expr = EXPR[name]
    gen = torch.Generator("cpu").manual_seed(SEED)
    img = pipe(BASE.format(expr=expr), width=W, height=H, num_inference_steps=STEPS,
               guidance_scale=3.5, generator=gen).images[0]
    p = OUT / f"scene_{name}.png"
    img.save(p)
    print(f"saved {p}", flush=True)
print("done", flush=True)
