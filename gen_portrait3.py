import os, pathlib
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
import torch
MODEL="/mnt/projects/dev/broll-poc/models/FLUX.1-dev"
OUT=pathlib.Path("/mnt/projects/dev/claude-face/claude_face/assets"); OUT.mkdir(parents=True,exist_ok=True)
P=("Cinematic front-facing head-and-shoulders portrait of a wise wizard around sixty years old, "
   "looking directly into the camera, perfectly symmetrical frontal view. He has a SHORT closely-"
   "cropped salt-and-pepper beard and a neat moustache trimmed WELL CLEAR of his lips, so his "
   "mouth and lips are FULLY VISIBLE and completely unobscured by hair. Calm gentle expression with "
   "lips gently together, kind intelligent eyes, weathered detailed skin. A hood rests back off his "
   "face. Soft cinematic lighting, misty ancient stone chamber behind him. Lord of the Rings style, "
   "photorealistic, ultra detailed, crisp sharp focus on the eyes and the mouth.")
from diffusers import FluxPipeline, FluxTransformer2DModel, BitsAndBytesConfig as DB
from transformers import T5EncoderModel, BitsAndBytesConfig as TB
dq=DB(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16)
tr=FluxTransformer2DModel.from_pretrained(MODEL,subfolder="transformer",quantization_config=dq,torch_dtype=torch.bfloat16)
tq=TB(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16)
te=T5EncoderModel.from_pretrained(MODEL,subfolder="text_encoder_2",quantization_config=tq,torch_dtype=torch.bfloat16)
pipe=FluxPipeline.from_pretrained(MODEL,transformer=tr,text_encoder_2=te,torch_dtype=torch.bfloat16); pipe.enable_model_cpu_offload()
for s in (3,19,55,101):
    g=torch.Generator("cpu").manual_seed(s)
    pipe(P,width=768,height=1024,num_inference_steps=30,guidance_scale=4.0,generator=g).images[0].save(OUT/f"wizard_trim_{s}.png")
    print("saved",s,flush=True)
print("done",flush=True)
