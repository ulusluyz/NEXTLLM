"""Evaluate source-context QA on grouped validation/test splits, without training."""
import argparse,json,hashlib,re,unicodedata
from collections import Counter
from pathlib import Path
import sys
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
from sft_probe import prompt_text,read_rows,AssistantDataset,collate,measure
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);a=p.parse_args()
torch.set_num_threads(2)
c=read_checkpoint(a.checkpoint);tok=Tokenizer.from_dict(c['tokenizer'])
model=NEXTModel(ModelConfig(**c['config'])).eval();model.load_state_dict(c['model_state_dict'],strict=True)
def normalize(s):
 s=unicodedata.normalize('NFC',s).replace('İ','i').replace('I','ı').casefold()
 return ' '.join(''.join(' ' if unicodedata.category(x).startswith('P') else x for x in s).split())
def f1(pred,ref):
 x=normalize(pred).split();y=normalize(ref).split()
 same=sum((Counter(x)&Counter(y)).values())
 if not x or not y:return float(x==y)
 return 2*same/(len(x)+len(y))
r={'checkpoint':a.checkpoint,'checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),'step':c['step'],'scoring':'Custom Turkish lowercasing, Unicode punctuation/whitespace normalization; EM and word overlap F1. Not an official benchmark score.','inference':'Source paragraph and question only; no separate target answer field passed. Greedy, max 48 new tokens, EOS stop.','splits':{}}
for split in ['val','test']:
 rows=read_rows(f'data/hf-native/{split}.jsonl')
 ds=AssistantDataset(rows,tok,model.config.max_seq_len)
 loader=DataLoader(ds,batch_size=4,collate_fn=lambda b:collate(b,tok.pad_id),generator=torch.Generator().manual_seed(42))
 loss=measure(model,loader);results=[]
 for row in rows:
  ids=[tok.bos_id]+tok.encode(prompt_text(row['user']))
  continuation=generate_tokens(model,ids,max_new_tokens=48,temperature=0,eos_id=tok.eos_id)[len(ids):]
  ended=bool(continuation and continuation[-1]==tok.eos_id)
  output=tok.decode(continuation[:-1] if ended else continuation)
  results.append({'source':row['source'],'source_id':row['source_id'],'group':row['group'],'question':row['question'],'context':row['context'],'reference':row['assistant'],'generated':output,'raw_text':tok.decode(continuation),'exact':normalize(output)==normalize(row['assistant']),'word_f1':f1(output,row['assistant']),'eos':ended})
 r['splits'][split]={'records':len(rows),'exact_matches':sum(x['exact'] for x in results),'mean_word_f1':sum(x['word_f1'] for x in results)/len(results),'assistant_only_teacher_forced_loss':loss,'results':results}
Path(a.output).write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'checkpoint':a.checkpoint,'scores':{k:{q:v[q] for q in ['records','exact_matches','mean_word_f1','assistant_only_teacher_forced_loss']} for k,v in r['splits'].items()}},ensure_ascii=False,indent=2))
