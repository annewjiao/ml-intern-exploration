#!/usr/bin/env python3
import logging
import os
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    model_name = "distilbert-base-uncased"
    dataset_dir = "data/imdb"
    max_length = 64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load dataset
    logger.info("Loading local imdb dataset (Arrow IPC path)")
    arrow_path = os.path.join(dataset_dir, "train", "data-00000-of-00001.arrow")
    if not os.path.exists(arrow_path):
        raise SystemExit(f"Arrow IPC not found: {arrow_path}")
    # Read with pyarrow directly
    import pyarrow as pa
    import pyarrow.ipc as ipc
    with open(arrow_path, 'rb') as f:
        reader = ipc.RecordBatchFileReader(pa.BufferReader(f.read()))
        batches = [reader.get_batch(i) for i in range(reader.num_record_batches)]
    table = pa.Table.from_batches(batches)
    import pandas as pd
    df = table.to_pandas()
    if 'sentence' in df.columns and 'text' not in df.columns:
        df = df.rename(columns={'sentence':'text'})
    if 'label' in df.columns:
        df['labels'] = df['label'].astype(int)
    else:
        raise SystemExit("No 'label' column found in local data sample")
    if 'text' not in df.columns:
        raise SystemExit("No 'text' column found in local data sample")
    df = df[['text', 'labels']].head(256)
    ds = Dataset.from_pandas(df)

    # Tokenize a few
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    enc = tokenizer(list(ds['text']), padding='max_length', truncation=True, max_length=max_length, return_tensors='pt')
    input_ids = enc['input_ids']
    attention_mask = enc['attention_mask']
    labels = torch.tensor(list(ds['labels']), dtype=torch.long)

    # Build a tiny batch and forward
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    with torch.no_grad():
        outputs = model(input_ids[:4].to(device), attention_mask=attention_mask[:4].to(device))
    logger.info(f"Forward pass shapes: input_ids {input_ids[:4].shape}, logits {outputs.logits.shape}")

if __name__ == '__main__':
    main()
