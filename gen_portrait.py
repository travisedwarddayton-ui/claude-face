"""Front-facing wizard portrait for the talking-head model. Mouth MUST be clearly
visible (trimmed beard/moustache off the lips) or lip-sync breaks. A few seeds."""
import os, pathlib
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

MODEL = "/mnt/projects/dev/broll-poc/models/FLUX.1-dev"
OUT = pathlib.Path("/mnt/projects/dev/claude-face/claude_face/assets")
OUT.mkdir(parents=True, exist_ok=True)
W, H = 768, 1024
STEPS = int(os.getenv("STEPS", "30"))

PROMPT = (
    "Cinematic head-and-shoulders portrait of a wise elderly wizard looking "
    "directly at the camera, perfectly front-facing, symmetrical, kind intelligent "
    "eyes, a neatly groomed short grey beard and moustache that do NOT cover his "
    "mouth, lips and mouth clearly visible, calm closed-mouth neutral expression, "
    "weathered detailed skin, hood pulled back off the face, soft dramatic lighting, "
    "dark misty ancient stone chamber behind him, Lord of the Rings style, "
    "photorealistic, highly detailed, sharp focus on the face."
)

from diffusers import FluxPipeline, FluxTransformer2DModel, BitsAndBytesConfig as DiffBnb
from transformers import T5EncoderModel, BitsAndBytesConfig as TfBnb
print("loading FLUX…", flush=True)
dq = DiffBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
tr = FluxTransformer2DModel.from_pretrained(MODEL, subfolder="transformer",
                                            quantization_config=dq, torch_dtype=torch.bfloat16)
tq = TfBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
te2 = T5EncoderModel.from_pretrained(MODEL, subfolder="text_encoder_2",
                                     quantization_config=tq, torch_dtype=torch.bfloat16)
pipe = FluxPipeline.from_pretrained(MODEL, transformer=tr, text_encoder_2=te2,
                                    torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
print("loaded.", flush=True)

for seed in (11, 23, 42):
    g = torch.Generator("cpu").manual_seed(seed)
    img = pipe(PROMPT, width=W, height=H, num_inference_steps=STEPS,
               guidance_scale=3.5, generator=g).images[0]
    p = OUT / f"wizard_portrait_{seed}.png"
    img.save(p)
    print(f"saved {p}", flush=True)
print("done", flush=True)
