"""Record full held-out loss and raw completions; never claim fluency from loss."""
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
c=read_checkpoint(args.checkpoint)
config=ModelConfig(**c['config'])
tok=Tokenizer.from_dict(c['tokenizer'])
model=NEXTModel(config)
model.load_state_dict(c['model_state_dict'])
report={'checkpoint':args.checkpoint,'step':c['step'],'epoch':c['epoch'],
        'parameter_count':sum(p.numel() for p in model.parameters()),'loss':{}}
for name,path in [('drive_val','data/drive-v3/val.txt'),('previous_corpus_val','data/corpus-v2/val.txt'),('identity_val','data/identity/val.txt')]:
    tokens=[]
    for doc in Path(path).read_text(encoding='utf-8').splitlines():
        if doc.strip(): tokens.extend([tok.bos_id]+tok.encode(doc)+[tok.eos_id])
    loader=DataLoader(TextDataset(tokens,config.max_seq_len,tok.pad_id),batch_size=4)
    report['loss'][name]={'tokens':len(tokens),'loss':evaluate(model,loader,torch.device('cpu'))}
model.eval()
report['greedy_probes']=[]
for prompt in ['Bilimsel araştırmalarda', 'Türk dili ve edebiyatı', 'Kullanıcı: Bir yapay zekâ sistemi kararlarını açıklayamıyorsa etik açıdan hangi sorun ortaya çıkar? Asistan:', 'Kullanıcı: Adın ne? Asistan:']:
    ids=[tok.bos_id]+tok.encode(prompt)
    result=generate_tokens(model,ids,max_new_tokens=80,temperature=0,eos_id=tok.eos_id,device=torch.device('cpu'))
    report['greedy_probes'].append({'prompt':prompt,'raw_continuation':tok.decode(result[len(ids):])})
Path(args.output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
