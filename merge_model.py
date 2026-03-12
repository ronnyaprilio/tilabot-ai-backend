import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from dotenv import load_dotenv

load_dotenv()

BASE_MODEL = os.getenv("BASE_MODEL")
LORA_ADAPTER = os.getenv("LORA_ADAPTER")
OUTPUT_MODEL = os.getenv("OUTPUT_MODEL")

print("[1/3] Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16
)

print("[2/3] Applying and merging LoRA adapter...")
model = PeftModel.from_pretrained(base_model, LORA_ADAPTER)
model = model.merge_and_unload()

print("[3/3] Saving merged model...")
model.save_pretrained(OUTPUT_MODEL)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.save_pretrained(OUTPUT_MODEL)

print(f"[✓] Merged model saved to {OUTPUT_MODEL}")