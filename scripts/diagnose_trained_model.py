"""Investigate the actual trained checkpoint; never train or mutate its weights."""
import array
import hashlib
import json
import math
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import os
os.chdir(Path(__file__).resolve().parents[1])
import torch
import torch.nn.functional as F
from checkpoint import find_latest_checkpoint,read_checkpoint
from config import ModelConfig
from model import NEXTModel
from tokenizer import Tokenizer
from inference import generate_tokens
from dataset import TextDataset
from torch.utils.data import DataLoader

torch.set_num_threads(2);torch.manual_seed(42)
p=Path(find_latest_checkpoint('checkpoints/drive-v3'))
original_hash=hashlib.sha256(p.read_bytes()).hexdigest()
c=read_checkpoint(p)
model=NEXTModel(ModelConfig(**c['config'])).eval()
loaded=model.load_state_dict(c['model_state_dict'],strict=True)
tok=Tokenizer.from_dict(c['tokenizer'])
report={'checkpoint':str(p),'checkpoint_sha256':original_hash,'step':c['step'],
 'strict_load_missing_keys':list(loaded.missing_keys),'strict_load_unexpected_keys':list(loaded.unexpected_keys),
 'config':c['config'],'parameter_count':sum(t.numel() for t in model.parameters()),
 'all_weights_finite':all(bool(torch.isfinite(t).all()) for t in model.parameters()),'layers':[]}
parent=read_checkpoint(find_latest_checkpoint('checkpoints/corpus-v2'))
report['parameters_changed_since_parent']=sum(not torch.equal(t,parent['model_state_dict'][name]) for name,t in model.state_dict().items())
for index,layer in enumerate(model.layers):
    x=torch.randn(1,17,model.config.hidden_size)
    a=layer.attention
    q=a.rope(a.q_proj(x).view(1,17,a.num_heads,a.head_dim)).transpose(1,2)
    k=a.rope(a.k_proj(x).view(1,17,a.num_kv_heads,a.head_dim)).transpose(1,2)
    v=a.v_proj(x).view(1,17,a.num_kv_heads,a.head_dim).transpose(1,2)
    if a.num_kv_groups>1:
        k=k.repeat_interleave(a.num_kv_groups,dim=1);v=v.repeat_interleave(a.num_kv_groups,dim=1)
    with torch.no_grad():
        scores=(q@k.transpose(-1,-2))/math.sqrt(a.head_dim)
        scores=scores.masked_fill(torch.ones(17,17,dtype=torch.bool).triu(1),float('-inf'))
        manual=a.o_proj((scores.softmax(-1)@v).transpose(1,2).reshape(1,17,-1))
        actual=a(x)
    error=float((manual-actual).abs().max())
    assert torch.allclose(manual,actual,atol=3e-5,rtol=3e-5)
    report['layers'].append({'index':index,'attention_reference_max_error':error,
      'parameter_count':sum(t.numel() for t in layer.parameters()),
      'all_weights_finite':all(bool(torch.isfinite(t).all()) for t in layer.parameters())})

with torch.no_grad():
    ids=torch.randint(0,tok.vocab_size,(1,32));changed=ids.clone();changed[:,16:]=torch.randint(0,tok.vocab_size,(1,16))
    report['causal_prefix_max_error']=float((model(ids)[:,:16]-model(changed)[:,:16]).abs().max())
assert report['causal_prefix_max_error']<1e-6
prompt=[tok.bos_id]+tok.encode('Kullanıcı: Yapay zekâ etiği nedir? Asistan:')
report['cache_checks']=[]
for name,ids,limit in [('question',prompt,80),('window_rollover',[tok.bos_id]+[42]*260,16)]:
    with torch.no_grad():
        cached=generate_tokens(model,ids,max_new_tokens=limit,temperature=0,eos_id=tok.eos_id,use_cache=True)
        plain=generate_tokens(model,ids,max_new_tokens=limit,temperature=0,eos_id=tok.eos_id,use_cache=False)
    assert cached==plain
    report['cache_checks'].append({'case':name,'identical_token_ids':True})
report['tokenizer_roundtrips']=[]
for s in ['Merhaba, dünya! Çığ, ışık, öğüt, şüphe.', 'Kullanıcı: Adın ne? Asistan: MELA.', 'MELA / NEXT LLM', '2 + 3 = 5', 'Français: été. Ελληνικά.']:
    ok=tok.decode(tok.encode(s))==s
    assert ok
    report['tokenizer_roundtrips'].append({'text':s,'exact':ok})

# A deterministic held-out sample, token-level accuracy under teacher forcing.
docs=Path('data/drive-v3/val.txt').read_text().splitlines()
selected=random.Random(42).sample(docs,64)
tokens=[]
for doc in selected:tokens.extend([tok.bos_id]+tok.encode(doc)+[tok.eos_id])
loader=DataLoader(TextDataset(tokens,model.config.max_seq_len,tok.pad_id),batch_size=4)
loss=0.;correct=0;count=0
with torch.no_grad():
    for x,y in loader:
        logits=model(x);mask=y!=-100
        loss+=float(F.cross_entropy(logits.reshape(-1,tok.vocab_size),y.reshape(-1),ignore_index=-100,reduction='sum'))
        correct+=int(((logits.argmax(-1)==y)&mask).sum());count+=int(mask.sum())
report['teacher_forced_validation_sample']={'documents':64,'target_tokens':count,'loss':loss/count,'perplexity':math.exp(loss/count),'next_token_accuracy':correct/count,'note':'True preceding tokens are supplied. This is not free-generation or QA accuracy.'}
report['corpus_formats']={}
for name in ['identity','corpus-v2','drive-v3']:
    text=Path(f'data/{name}/train.txt').read_text()
    report['corpus_formats'][name]={'characters':len(text),'user_labels':text.count('Kullanıcı:'),'assistant_labels':text.count('Asistan:')}
print('Forward, attention, causality, cache, tokenizer and validation sample checks passed.',flush=True)

# Recreate the exact token stream digests to rule out training on the demo corpus.
report['data_hash_checks']={}
for split in ['train','val']:
    digest=hashlib.sha256();count=0
    path=Path(f'data/drive-v3/{split}.txt')
    for line in path.open(encoding='utf-8'):
        if not line.strip():continue
        ids=[tok.bos_id]+tok.encode(line.rstrip('\r\n'))+[tok.eos_id]
        digest.update(array.array('q',ids).tobytes());count+=len(ids)
    expected=c['extra_info']['training_settings'][split+'_hash']
    assert digest.hexdigest()==expected
    report['data_hash_checks'][split]={'token_count':count,'matches_checkpoint':True,'sha256':digest.hexdigest()}
    print(split,'token stream matches saved training checkpoint.',flush=True)
assert hashlib.sha256(p.read_bytes()).hexdigest()==original_hash
report['original_checkpoint_unchanged']=True
Path('diagnostics/netron/runtime-checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
