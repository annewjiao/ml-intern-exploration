import json

src = '/tmp/finance_sft_train_text.jsonl'
out = '/tmp/finance_sft_train_text_1k.jsonl'
N = 1000
with open(src,'r',encoding='utf-8') as f_in, open(out,'w',encoding='utf-8') as f_out:
    for i,line in enumerate(f_in):
        if i>=N:
            break
        obj = json.loads(line)
        f_out.write(json.dumps({'text': obj['text']} ) + '\n')
print('WROTE', N, 'LINES to', out)
