import re
import json
import os
from dotenv import load_dotenv
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
import torch

load_dotenv()

txt_file = os.getenv("TXT_FILE")
MODEL_PATH = os.getenv("MODEL_PATH")
OUTPUT_DIR = os.getenv("OUTPUT_DIR")
MAX_LEN = int(os.getenv("MAX_LENGTH", 128))
GRAD_ACC = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", 8))

print("[1/5] Converting TXT to JSON...")
with open(txt_file, "r", encoding="utf-8") as f:
    text = f.read()

pattern = r"<s>\[INST\] (.*?) \[/INST\] (.*?) </s>"
pairs = re.findall(pattern, text, re.DOTALL)

records = [{"instruction": q.strip(), "output": a.strip()} for q, a in pairs]

json_file = "tilabot_train.json"
with open(json_file, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

print(f"[✓] Converted {len(records)} pairs → {json_file}")

print("[2/5] Loading dataset...")
dataset = load_dataset("json", data_files=json_file)

print("[3/5] Loading OpenHermes model + LoRA...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map={"": 0},
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)

print("[4/5] Tokenizing dataset...")

def preprocess(example):
    prompt = f"<s>[INST] {example['instruction']} [/INST] {example['output']} </s>"
    tokenized = tokenizer(prompt, truncation=True, max_length=MAX_LEN)
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_dataset = dataset["train"].map(preprocess)

print("[5/5] Training model...")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=GRAD_ACC,
    learning_rate=3e-4,
    fp16=True,
    num_train_epochs=3,
    logging_steps=10,
    save_steps=100,
    save_total_limit=2
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

trainer.train()

print("[✓] Training finished, saving model...")

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"[✓] Fine-tuned model saved to {OUTPUT_DIR}")