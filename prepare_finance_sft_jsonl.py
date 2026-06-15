import json
from datasets import load_dataset


def main():
    ds = load_dataset("NickyNicky/Finance_sentiment_and_topic_classification_En", split="train")
    def to_text(ex):
        sys_prompt = ex.get('system_prompt','')
        user_prompt = ex.get('user_prompt','')
        answer = ex.get('answer','')
        text = f"System: {sys_prompt}\\nUser: {user_prompt}\\nAssistant: {answer}"
        return {"text": text}
    ds_text = ds.map(to_text, batched=False)
    import os
    os.makedirs('/tmp', exist_ok=True)
    out_path = '/tmp/finance_sft_train_text.jsonl'
    with open(out_path, 'w', encoding='utf-8') as f:
        for i in range(len(ds_text)):
            f.write(json.dumps({"text": ds_text[i]['text']} ) + "\n")
    print(f"Wrote {len(ds_text)} lines to {out_path}")

if __name__ == '__main__':
    main()
