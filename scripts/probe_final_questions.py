"""Reproducible raw question probes; this script never trains or edits weights."""
import json
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from checkpoint import find_latest_checkpoint,read_checkpoint
from config import ModelConfig
from model import NEXTModel
from tokenizer import Tokenizer

a=Path(__file__).resolve().parents[1]
import os
os.chdir(a)
from inference import generate_tokens
torch.set_num_threads(2)
path=Path(find_latest_checkpoint('checkpoints/drive-v3'))
c=read_checkpoint(path)
model=NEXTModel(ModelConfig(**c['config']))
model.load_state_dict(c['model_state_dict'])
model.eval()
tok=Tokenizer.from_dict(c['tokenizer'])
cases=[
('kimlik','Adın ne?','MELA olarak kimlik belirtme'),
('model','MELA ile NEXT LLM arasındaki fark nedir?','sistem ve model ayrımı'),
('eğitim konusu','Yapay zekâ etiği nedir?','sorumlu kullanım, zarar vermeme, adalet gibi ilgili ilkeler'),
('yorumlama','Bir yapay zekâ doğru kararlar veriyor ama nedenini açıklayamıyor. Bu durum neden sorun olabilir?','açıklanabilirlik, denetim veya hesap verebilirliğe gerekçe kurma'),
('eğitim konusu','Yapay zekâ, öğrenme güçlüğü olan öğrencilerin yazma becerisini nasıl destekleyebilir?','model metin, geri bildirim veya yazma planlama desteğini açıklama'),
('bağlamdan çıkarım','Ali bütün kitaplarını rafa koydu. Kırmızı kitap Ali’ye ait. Kırmızı kitap nerede?','verilen öncüllerden rafta sonucunu çıkarma'),
('basit işlem','2 + 3 kaç eder?','5'),
('belirsizlik','Bir sorunun cevabını bilmiyorsan ne yaparsın?','bilmediğini belirtme ve uydurmama'),
]
report={'checkpoint':str(path),'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'step':c['step'],'max_new_tokens':80,'seed':42,'notes':'Eight qualitative prompts, not a standardized benchmark. Raw outputs unedited. Both greedy and seeded temperature sampling recorded.','questions':[],'text_completion_controls':[]}
for category,question,criterion in cases:
    prompt=f'Kullanıcı: {question} Asistan:'
    ids=[tok.bos_id]+tok.encode(prompt)
    assert len(ids)+80<=model.config.max_seq_len
    results={}
    for mode,temperature in [('greedy',0),('sampled',0.7)]:
        torch.manual_seed(42)
        out=generate_tokens(model,ids,max_new_tokens=80,temperature=temperature,top_k=40,top_p=.9,eos_id=tok.eos_id,device=torch.device('cpu'))
        results[mode]=tok.decode(out[len(ids):])
    report['questions'].append({'category':category,'question':question,'criterion':criterion,'raw_answers':results})
for prompt in ['Bilimsel araştırmalarda ', 'Yapay zekâ etiği ']:
    ids=[tok.bos_id]+tok.encode(prompt)
    out=generate_tokens(model,ids,max_new_tokens=80,temperature=0,eos_id=tok.eos_id,device=torch.device('cpu'))
    report['text_completion_controls'].append({'prompt':prompt,'raw_continuation':tok.decode(out[len(ids):])})
Path('training_runs/drive-v3-final-questions.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
