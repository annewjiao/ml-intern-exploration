from datasets import load_dataset, Dataset

def main():
    ds = load_dataset("NickyNicky/Finance_sentiment_and_topic_classification_En", split="train")
    def to_text(ex):
        sys_prompt = ex.get('system_prompt','')
        user_prompt = ex.get('user_prompt','')
        answer = ex.get('answer','')
        text = f"System: {sys_prompt}\nUser: {user_prompt}\nAssistant: {answer}"
        return {"text": text}
    ds_text = ds.map(to_text, batched=False)
    ds_text.save_to_disk('/tmp/finance_sft_train_text')
    print("Saved formatted train to /tmp/finance_sft_train_text with", len(ds_text), "examples")

if __name__ == "__main__":
    main()
