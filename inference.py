import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "./qwen2_5b_finance_local/final"

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def predict(text):
    prompt = f"System: Classify the sentiment of the following financial text.\nUser: {text}\nAssistant:"
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=6, do_sample=False)
    result = tokenizer.decode(out[0], skip_special_tokens=True).lower()
    if "positive" in result:
        return "positive"
    if "negative" in result:
        return "negative"
    return "neutral"

examples = [
    "Stock prices fell sharply today after the Fed raised rates.",
    "Company reports record profits and raises dividend.",
    "Markets remained flat with no major movement.",
]

for text in examples:
    print(f"Text: {text}")
    print(f"Sentiment: {predict(text)}\n")
