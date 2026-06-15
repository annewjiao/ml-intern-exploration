import os
import math
import json
import torch
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer,
                          DataCollatorForLanguageModeling)

# Optional: LoRA PEFT (memory-friendly fine-tuning)
PEFT_AVAILABLE = False
try:
    from peft import LoraConfig, get_peft_model
    PEFT_AVAILABLE = True
except Exception:
    PEFT_AVAILABLE = False

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET_ID = "NickyNicky/Finance_sentiment_and_topic_classification_En"
SPLIT = "train"
OUTPUT_DIR = "./qwen2_5b_finance_local"
BATCH_SIZE = 2
EVAL_BATCH = 2
LR = 2e-4
EPOCHS = 3
MAX_LEN = 512
GRAD_ACC = 8


def main():
    print("Loading dataset... (train split)")
    ds = load_dataset(DATASET_ID, split=SPLIT)
    # Build chat-style text for LM training
    def to_text(ex):
        sys_p = ex.get('system_prompt','')
        user_p = ex.get('user_prompt','')
        label = ex.get('answer','neutral')
        return {
            'text': f"System: {sys_p}\nUser: {user_p}\nAssistant: {label}"
        }
    ds_text = ds.map(to_text, batched=False)

    ds_text = ds_text.shuffle(seed=42)

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True)

    if PEFT_AVAILABLE:
        lora = LoraConfig(r=32, lora_alpha=16, lora_dropout=0.05,
                          target_modules=["q_proj","k_proj","v_proj","o_proj"])
        model = get_peft_model(model, lora)
        print("Applied LoRA: r=32, alpha=16")

    def tokenize(ex):
        return tokenizer(ex["text"], truncation=True, max_length=MAX_LEN)

    ds_text_tokenized = ds_text.map(tokenize, batched=True, remove_columns=ds_text.column_names)

    split = ds_text_tokenized.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    val_dataset = split["test"]

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH,
        gradient_accumulation_steps=GRAD_ACC,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        fp16=True,
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=200,
        save_steps=200,
        disable_tqdm=True,
        load_best_model_at_end=True,
        report_to=None,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    print("Starting local fine-tuning... this may take a while on a GPU.")
    trainer.train()
    trainer.save_model(OUTPUT_DIR + "/final")

    # Quick sanity eval: generate on 5 samples and print predictions
    model.eval()
    hits = 0
    total = 0
    def simple_predict(system_prompt, user_prompt):
        prompt = f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"
        enc = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=6, do_sample=False)
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        if "positive" in text:
            return 'positive'
        if "neutral" in text:
            return 'neutral'
        if "negative" in text:
            return 'negative'
        return 'neutral'

    for i in range(100):
        row = ds_text[i]
        pred = simple_predict(row['system_prompt'], row['user_prompt'])
        if pred == (row['answer'] or 'neutral'):
            hits += 1
        total += 1
    acc = hits/total if total>0 else 0.0
    print("Local quick accuracy (5 samples):", acc)

if __name__ == "__main__":
    main()
