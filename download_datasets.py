"""
Download small subsets of datasets into data/ as jsonl.
Run: python download_datasets.py
"""
import json
import os
from datasets import load_dataset

os.makedirs("data", exist_ok=True)


def save_jsonl(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"  saved {len(rows)} rows → {path}")


# --- SFT: instruction following (messages format) ---
print("Downloading smoltalk (SFT, messages)...")
ds = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train", streaming=True)
rows = [r for _, r in zip(range(500), ds)]
save_jsonl(rows, "data/smoltalk/train.jsonl")

# --- SFT: prompt/completion format ---
print("Downloading alpaca (SFT, prompt/completion)...")
ds = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
rows = [r for _, r in zip(range(500), ds)]
save_jsonl(rows, "data/alpaca/train.jsonl")

# --- DPO: preference pairs ---
print("Downloading ultrafeedback (DPO, prompt/chosen/rejected)...")
ds = load_dataset("trl-lib/ultrafeedback_binarized", split="train", streaming=True)
rows = [r for _, r in zip(range(300), ds)]
save_jsonl(rows, "data/ultrafeedback/train.jsonl")

# --- Classification: sentiment ---
print("Downloading financial phrasebank (sentiment classification)...")
ds = load_dataset("takala/financial_phrasebank", "sentences_allagree", split="train", streaming=True)
rows = [r for _, r in zip(range(500), ds)]
save_jsonl(rows, "data/financial_phrasebank/train.jsonl")

print("\nDone. Folders in data/:")
for name in os.listdir("data"):
    print(f"  data/{name}/")