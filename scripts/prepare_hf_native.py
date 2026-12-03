"""Select verifiable native Turkish records; no generated Q/A or answer-centered crop."""
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib,html,json,re,unicodedata
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import os
os.chdir(Path(__file__).resolve().parents[1])
from checkpoint import find_latest_checkpoint,read_checkpoint
from tokenizer import Tokenizer
from sft_probe import AssistantDataset
root=Path('data/hf-native');raw=root/'raw'
index=json.loads((raw/'native-origin-index.json').read_text())
def clean(s):
 s=html.unescape(unicodedata.normalize('NFC',s)).replace('\u00ad','')
 s=''.join(c for c in s if not unicodedata.category(c).startswith('C') or c.isspace())
 return ' '.join(s.split())
def canonical(s):return re.sub(r'\W+',' ',clean(s).replace('İ','i').replace('I','ı').casefold()).strip()
def h(s):return hashlib.sha256(s.encode()).hexdigest()
origins=defaultdict(list)
for item in index:
 j=json.loads(Path(item['file']).read_text(encoding='utf-8'))
 for doc in j.get('data',[]):
  for para in doc.get('paragraphs',[]):
   for qa in para.get('qas',[]):
    origins[(clean(para['context']),clean(qa['question']))].append({'source':item['source'],'title':clean(doc.get('title','')),'answers':[clean(a['text']) for a in qa.get('answers',[]) if a.get('text')],'source_file':item['file']})
c=read_checkpoint(find_latest_checkpoint('checkpoints/drive-v3'))
tok=Tokenizer.from_dict(c['tokenizer'])
@lru_cache(maxsize=None)
def prefix_tokens(ctx):return len(tok.encode('Kullanıcı: Metin: '+ctx+'\nSoru: '))
counts=Counter();excluded=[];candidates=[];seen={};conflicts=set()
for filename in ['hf-thquad-train.json','hf-thquad-test.json']:
 for row in json.loads((raw/filename).read_text(encoding='utf-8')):
  counts['raw_records']+=1
  ctx=clean(row.get('context',''));q=clean(row.get('question',''))
  ref=origins.get((ctx,q),[])
  a=row.get('answers',{}).get('text','');a=a[0] if isinstance(a,list) and a else a
  a=clean(a) if isinstance(a,str) else ''
  reason=None
  if not ref:reason='unverified_native_origin'
  elif not a or not any(a in x['answers'] for x in ref):reason='answer_differs_from_native_source'
  elif len(q)<6 or not ctx:reason='empty_or_malformed'
  elif any('\ufffd' in s for s in [ctx,q,a]):reason='replacement_character'
  elif a not in ctx:reason='answer_not_literal_span_after_normalization'
  elif re.search(r'\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b|(?:\+90\s*)?05\d[\d\s-]{8,}',ctx+' '+q+' '+a):reason='possible_contact_information'
  elif re.search(r'(\b\w+\b)(?:\s+\1){5,}',ctx,re.I):reason='pathological_repetition'
  elif len(tok.encode(' '+a))+1>48:reason='answer_exceeds_generation_budget'
  if reason is None and prefix_tokens(ctx)+len(tok.encode(q))+len(tok.encode(' Asistan: '+a))+1>c['config']['max_seq_len']:
   reason='full_context_exceeds_256_tokens'
  if reason:
   counts[reason]+=1;excluded.append({'source_file':filename,'id':str(row.get('id')),'reason':reason});continue
  user='Metin: '+ctx+'\nSoru: '+q
  key=h(canonical(ctx)+'\n'+canonical(q))
  if key in seen:
   if canonical(seen[key]['assistant'])!=canonical(a):conflicts.add(key);counts['conflicting_answer_records']+=1
   else:counts['duplicate_records']+=1
   continue
  source=sorted(ref,key=lambda r:r['source'])[0]
  record={'user':user,'assistant':a,'context':ctx,'question':q,'source':source['source'],'title':source['title'],'source_id':str(row.get('id')),'hf_file':filename,'key':key}
  # Enforce exact tokenizer boundary and full-context fit; no truncation.
  AssistantDataset([record],tok,c['config']['max_seq_len'])
  seen[key]=record;candidates.append(record)
candidates=[r for r in candidates if r['key'] not in conflicts]
counts['conflicting_prompts_removed']=len(conflicts)
# Merge identical paragraphs under differing titles before split assignment.
parent={}
def find(x):
 parent.setdefault(x,x)
 if parent[x]!=x:parent[x]=find(parent[x])
 return parent[x]
def union(a,b):
 a,b=find(a),find(b)
 if a!=b:parent[max(a,b)]=min(a,b)
contexts={}
for r in candidates:
 title=canonical(r['title']) or h(canonical(r['context']))
 r['group']=title;find(title)
 ctx=h(canonical(r['context']))
 if ctx in contexts:union(title,contexts[ctx])
 else:contexts[ctx]=title
for r in candidates:r['group']=find(r['group'])
groups=sorted({r['group'] for r in candidates},key=lambda x:h('42:'+x))
assert len(groups)>=10
val_count=max(1,round(len(groups)*.1));test_count=max(1,round(len(groups)*.1))
val=set(groups[:val_count]);test=set(groups[val_count:val_count+test_count])
for r in candidates:r['split']='val' if r['group'] in val else 'test' if r['group'] in test else 'train'
manifest={'hf_source':'https://huggingface.co/datasets/asparius/TurHistQuAD','hf_revision':'2a2b8ddecf1189f530676244d0751e1d0a569e03','verified_native_sources':['TQuAD-2018','THQuAD-2020'],'origin_index':'raw/native-origin-index.json','upstream':'https://github.com/okanvk/Turkish-Reading-Comprehension-Question-Answering-Dataset','upstream_tree_sha':json.loads((raw/'upstream-tree.json').read_text())['sha'],'filter_counts':dict(counts),'tokenizer_fingerprint':tok.fingerprint,'context_limit':256,'split_seed':42,'split_method':'group by normalized article title; identical paragraphs merge title groups; fixed SHA256 ordering, ~80/10/10; test not used for training or validation loss','generation':'No questions or answers generated by Codex; source answer strings retained after whitespace/NFC/HTML normalization. Full source paragraphs retained, no gold-centered crop.','limitations':['Automatic checks cannot guarantee every historical claim or human question is factually correct.','Only records whose full context fits the existing 256-token model are included; many source records are excluded.','This is narrow-domain reading comprehension data, not a general assistant corpus.','Exact/normalized duplicates removed and title/context groups separated; paraphrase or near-duplicate leakage cannot be ruled out completely.']}
for split in ['train','val','test']:
 records=[r for r in candidates if r['split']==split]
 assert records
 p=root/f'{split}.jsonl'
 p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
 manifest[split]={'records':len(records),'groups':len({r['group'] for r in records}),'sources':dict(Counter(r['source'] for r in records)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(root/'exclusions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in excluded),encoding='utf-8')
for x,y in [('train','val'),('train','test'),('val','test')]:
 a=[r for r in candidates if r['split']==x];b=[r for r in candidates if r['split']==y]
 assert not {r['group'] for r in a}&{r['group'] for r in b}
 assert not {h(canonical(r['context'])) for r in a}&{h(canonical(r['context'])) for r in b}
 assert not {r['key'] for r in a}&{r['key'] for r in b}
(root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=False,indent=2))
