import os, pathlib
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
import torch
MODEL="/mnt/projects/dev/broll-poc/models/FLUX.1-dev"
OUT=pathlib.Path("/mnt/projects/dev/claude-face/claude_face/assets"); OUT.mkdir(parents=True,exist_ok=True)
P=("Cinematic front-facing head and shoulders portrait of a wise elderly wizard looking "
   "directly into the camera, his MOUTH AND LIPS CLEARLY VISIBLE AND UNOBSCURED, clean-shaven "
   "upper lip, a short neatly trimmed white beard kept low on the chin well below the mouth, "
   "no hair over the lips, calm gentle closed-mouth expression, kind eyes, weathered detailed "
   "skin, hood pulled back off the face, soft light, misty ancient stone chamber behind, "
   "Lord of the Rings style, photorealistic, ultra detailed, sharp focus on the face and mouth.")
from diffusers import FluxPipeline, FluxTransformer2DModel, BitsAndBytesConfig as DB
from transformers import T5EncoderModel, BitsAndBytesConfig as TB
dq=DB(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16)
tr=FluxTransformer2DModel.from_pretrained(MODEL,subfolder="transformer",quantization_config=dq,torch_dtype=torch.bfloat16)
tq=TB(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16)
te=T5EncoderModel.from_pretrained(MODEL,subfolder="text_encoder_2",quantization_config=tq,torch_dtype=torch.bfloat16)
pipe=FluxPipeline.from_pretrained(MODEL,transformer=tr,text_encoder_2=te,torch_dtype=torch.bfloat16); pipe.enable_model_cpu_offload()
for s in (7,88):
    g=torch.Generator("cpu").manual_seed(s)
    pipe(P,width=768,height=1024,num_inference_steps=30,guidance_scale=3.5,generator=g).images[0].save(OUT/f"wizard_clear_{s}.png")
    print("saved",s,flush=True)
print("done",flush=True)
