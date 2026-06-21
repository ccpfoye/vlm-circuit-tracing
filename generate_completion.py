"""
Generate and log model completions for circuit tracing experiments.
Outputs a JSON log of the generation call and result for reproducibility.
"""

import json
import sys
import datetime
import torch
from pathlib import Path
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_NAME = "google/gemma-3-4b-it"
IMAGE_PATH = Path(__file__).parent / "atomic_trace.png"
BASE_PROMPT = "<start_of_image> Q: What is in this image? Answer in one word. A:"
MAX_NEW_TOKENS = 8
OUTPUT_LOG = Path(__file__).parent / "completions.jsonl"

# ── Generation ────────────────────────────────────────────────────────────────
proc = AutoProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_NAME, dtype=torch.bfloat16, device_map="auto"
)
img = Image.open(IMAGE_PATH)

batch = proc(text=BASE_PROMPT, images=img, return_tensors="pt").to(model.device)

with torch.no_grad():
    out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

generated_ids = out[0][batch["input_ids"].shape[1]:]
generated_tokens = [proc.tokenizer.decode([t]) for t in generated_ids]
generated_text = proc.tokenizer.decode(generated_ids, skip_special_tokens=False)

# ── Log ───────────────────────────────────────────────────────────────────────
record = {
    "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
    "model": MODEL_NAME,
    "image": str(IMAGE_PATH),
    "prompt": BASE_PROMPT,
    "generation_kwargs": {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
    },
    "generated_tokens": generated_tokens,
    "generated_text": generated_text,
    "attribution_prompts": [
        BASE_PROMPT + "".join(generated_tokens[:i])
        for i in range(len(generated_tokens))
    ],
}

with open(OUTPUT_LOG, "a") as f:
    f.write(json.dumps(record) + "\n")

print(json.dumps(record, indent=2))
