import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dotenv import load_dotenv

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH")
PROMPT = os.getenv("PROMPT")
DEVICE = os.getenv("DEVICE", "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.float32
).to(DEVICE)


inputs = tokenizer(PROMPT, return_tensors="pt").to(DEVICE)

outputs = model.generate(
    **inputs,
    max_new_tokens=40
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))