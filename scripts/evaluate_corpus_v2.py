"""Evaluate a specified checkpoint without changing it."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from checkpoint import read_checkpoint
from config import ModelConfig
from dataset import TextDataset
from inference import generate_tokens
from model import NEXTModel
from tokenizer import Tokenizer
from train import evaluate

parser=argparse.ArgumentParser()
parser.add_argument('--checkpoint',required=True)
parser.add_argument('--output',required=True)
args=parser.parse_args()
os.chdir(Path(__file__).resolve().parents[1])
torch.set_num_threads(2)
checkpoint=read_checkpoint(args.checkpoint)
config=ModelConfig(**checkpoint['config'])
tok=Tokenizer.from_dict(checkpoint['tokenizer'])
model=NEXTModel(config)
model.load_state_dict(checkpoint['model_state_dict'])
report={'checkpoint':args.checkpoint,'step':checkpoint['step'],'epoch':checkpoint['epoch'],
        'parameter_count':sum(p.numel() for p in model.parameters()),'loss':{}}
for name,path in [('corpus_train','data/corpus-v2/train.txt'),('corpus_val','data/corpus-v2/val.txt'),('identity_val','data/identity/val.txt')]:
    tokens=[]
    for doc in Path(path).read_text(encoding='utf-8').splitlines():
        if doc.strip(): tokens.extend([tok.bos_id]+tok.encode(doc)+[tok.eos_id])
    loader=DataLoader(TextDataset(tokens,config.max_seq_len,tok.pad_id),batch_size=4)
    report['loss'][name]={'tokens':len(tokens),'loss':evaluate(model,loader,torch.device('cpu'))}
model.eval()
report['greedy_probes']=[]
for prompt in ['Yapay zekâ etiği', 'Öğrenme güçlüğü olan öğrenciler', 'Kullanıcı: Adın ne? Asistan:', 'Kullanıcı: Yapay zekâ etiği nedir? Asistan:']:
    ids=[tok.bos_id]+tok.encode(prompt)
    output=generate_tokens(model,ids,max_new_tokens=50,temperature=0,eos_id=tok.eos_id,device=torch.device('cpu'))
    report['greedy_probes'].append({'prompt':prompt,'continuation':tok.decode(output[len(ids):])})
Path(args.output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
