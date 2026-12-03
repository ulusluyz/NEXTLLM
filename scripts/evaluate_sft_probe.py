"""Greedy QA evaluation. Reference answers are scored only, never placed in prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import string
import sys
import unicodedata
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import os
os.chdir(Path(__file__).resolve().parents[1])
import torch
from torch.utils.data import DataLoader
from checkpoint import read_checkpoint
from config import ModelConfig
from model import NEXTModel
from tokenizer import Tokenizer
from inference import generate_tokens
from sft_probe import read_rows,prompt_text,AssistantDataset,collate,measure

p=argparse.ArgumentParser()
p.add_argument('--checkpoint',required=True)
p.add_argument('--output',required=True)
a=p.parse_args()
torch.set_num_threads(2)
c=read_checkpoint(a.checkpoint)
tok=Tokenizer.from_dict(c['tokenizer'])
model=NEXTModel(ModelConfig(**c['config'])).eval()
model.load_state_dict(c['model_state_dict'],strict=True)
def normalize(s):return unicodedata.normalize('NFC',s).strip().strip(string.punctuation).casefold()
r={'checkpoint':a.checkpoint,'checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),'step':c['step'],'decoding':'greedy, maximum 48 new tokens, stop on EOS','scoring':'Full generated answer vs reference; only surrounding whitespace, ASCII punctuation and case normalized. This small handcrafted test is not a general benchmark.','splits':{}}
for split in ['train','val']:
    rows=read_rows(f'data/sft-probe/{split}.jsonl')
    ds=AssistantDataset(rows,tok,model.config.max_seq_len)
    loader=DataLoader(ds,batch_size=4,collate_fn=lambda b:collate(b,tok.pad_id),generator=torch.Generator().manual_seed(42))
    answer_loss=measure(model,loader)
    results=[]
    for row in rows:
        prompt=prompt_text(row['user'])
        ids=[tok.bos_id]+tok.encode(prompt)
        assert len(ids)+48<=model.config.max_seq_len
        out=generate_tokens(model,ids,max_new_tokens=48,temperature=0,eos_id=tok.eos_id)
        continuation=out[len(ids):]
        ended=bool(continuation and continuation[-1]==tok.eos_id)
        text=tok.decode(continuation[:-1] if ended else continuation)
        results.append({'question':row['user'],'reference':row['assistant'],'generated_answer':text,
                        'raw_text':tok.decode(continuation),'ended_with_eos':ended,
                        'exact_normalized':normalize(text)==normalize(row['assistant'])})
    r['splits'][split]={'questions':len(results),'correct':sum(x['exact_normalized'] for x in results),
                       'assistant_only_teacher_forced_loss':answer_loss,'results':results}
Path(a.output).write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'checkpoint':a.checkpoint,'scores':{k:{q:v[q] for q in ['questions','correct','assistant_only_teacher_forced_loss']} for k,v in r['splits'].items()}},ensure_ascii=False,indent=2))
