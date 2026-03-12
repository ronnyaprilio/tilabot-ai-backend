# Tilabot LoRA Fine-tuning (8GB VRAM Friendly)

![Python](https://img.shields.io/badge/python-3.11-blue)
![GPU](https://img.shields.io/badge/GPU-8GB%20VRAM-green)
![LoRA](https://img.shields.io/badge/PEFT-LoRA-orange)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Tilabot is a lightweight Indonesian chatbot fine-tuned to answer questions related to **fish sales (ikan nila)** using **LoRA fine-tuning** on top of an instruction-tuned **Mistral-based model**.

This project demonstrates a **memory-efficient fine-tuning pipeline** designed to run on **consumer GPUs (8GB VRAM)** such as **RTX 3060 Ti**.

---

# Features

* LoRA fine-tuning using PEFT
* Designed for **8GB VRAM GPUs**
* Environment-based configuration via `.env`
* Automatic dataset conversion from TXT → JSON
* Gradient accumulation for low-memory training
* Safe tokenization and training pipeline

---

# Base Model

This project fine-tunes a **Mistral-based instruction model**.

Example base model:

OpenHermes (Mistral architecture)

The base model should be placed in:

```
model/openhermes/files
```

This repository **does not include the base model** due to size and licensing constraints.

---

# Tech Stack

* Python
* PyTorch
* Transformers
* PEFT (LoRA)
* Datasets
* python-dotenv

---

# Project Structure

```
rag-ai/
│
├── train.py                # main fine-tuning script
├── merge_model.py          # merge LoRA adapter with base model
├── inference.py            # run inference locally
│
├── dataset/
│   └── tilabot_dataset_fix.txt
│
├── model/
│   └── openhermes/
│       └── files/
│
├── tilabot-lora-finetuned/ # output LoRA adapter
├── tilabot-merged/         # merged full model
│
├── .env.example
├── requirements.txt
└── README.md
```

---

# Dataset Format

Dataset must follow the **Mistral / OpenHermes instruction format**:

```
<s>[INST] Question here [/INST] Answer here </s>
```

Example:

```
<s>[INST] Berapa harga ikan nila hari ini? [/INST] 
Harga ikan nila hari ini sekitar Rp30.000 per kilogram. 
</s>
```

During training, the script automatically converts the dataset:

```
TXT → JSON → Tokenized Dataset
```

---

# Environment Configuration

Create a `.env` file based on `.env.example`.

Example:

```
TXT_FILE=dataset/tilabot_dataset_fix.txt
MODEL_PATH=model/openhermes/files
OUTPUT_DIR=tilabot-lora-finetuned

MAX_LENGTH=128
GRADIENT_ACCUMULATION_STEPS=8
```

---

# Installation

Install dependencies:

```
pip install -r requirements.txt
```

---

# Quick Start

1️⃣ Install dependencies

```
pip install -r requirements.txt
```

2️⃣ Configure environment

```
cp .env.example .env
```

3️⃣ Run fine-tuning

```
python tilabot_finetune.py
```

4️⃣ Merge LoRA adapter

```
python merge_model.py
```

5️⃣ Run Test Chat

```
python run_tilabot_test_chat.py
```

---

# Fine-tuning Pipeline

Training workflow:

```
TXT dataset
↓
Convert to JSON
↓
Tokenization
↓
LoRA fine-tuning
↓
Save adapter
```

Training is optimized for **8GB VRAM GPUs** using:

* LoRA
* fp16 training
* gradient accumulation
* gradient checkpointing

---

# Merge LoRA with Base Model

After training, merge the LoRA adapter:

```
python merge_model.py
```

Output directory:

```
tilabot-merged/
```

This produces a **standalone model ready for inference**.

---

# Output Artifacts

After training and merging:

```
tilabot-lora-finetuned/
    LoRA adapter weights

tilabot-merged/
    Full merged model
```

---

# Inference Example

Run:

```
python inference.py
```

Example prompt:

```
Berapa harga ikan nila hari ini?
```

Example output:

```
Harga ikan nila saat ini sekitar Rp30.000 per kilogram.
```

---

# Hardware Requirements

Minimum recommended:

| Component | Requirement                   |
| --------- | ----------------------------- |
| GPU       | 8GB VRAM (RTX 3060 Ti tested) |
| RAM       | 32GB+ recommended             |
| Storage   | ~20GB                         |

Memory optimizations used:

* LoRA
* fp16 training
* gradient accumulation
* gradient checkpointing

---

# Use Cases

Tilabot is designed for lightweight AI assistants such as:

* Fish market chatbot
* Agricultural product assistant
* Local commerce support bot
* FAQ automation

---

# Future Improvements

Planned upgrades:

* RAG integration (vector search)
* FAISS vector database
* API deployment
* Ollama integration
* Web chat interface

---

# License

MIT License

---

*"Think differently. Build reliably."*
