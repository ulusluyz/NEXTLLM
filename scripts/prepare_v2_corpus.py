"""Versioned Turkish corpus sample for tokenizer development, not full 20B-token pretraining."""
import hashlib,heapq,json,re,unicodedata
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import os
os.chdir(Path(__file__).resolve().parents[1])
import pyarrow.parquet as pq
from langid.langid import LanguageIdentifier,model
from nextllm_v2.tokenization import SPECIALS
from nextllm_v2.planning import file_sha

root=Path('data/v2');out=root/'corpus';out.mkdir(parents=True,exist_ok=True)
counts=Counter();heap=[];limit=30000
for file in sorted((root/'raw').glob('*.parquet')):
 for batch in pq.ParquetFile(file).iter_batches(batch_size=256):
  for row in batch.to_pylist():
   counts['wikipedia_rows_scanned']+=1
   if not 200<=len(row['text'])<=40000:
    counts['wikipedia_length_rejected_before_sampling']+=1;continue
   score=int(hashlib.sha256(('42:'+row['id']).encode()).hexdigest(),16)
   if len(heap)<limit:heapq.heappush(heap,(-score,row['id'],row))
   elif score < -heap[0][0]:heapq.heapreplace(heap,(-score,row['id'],row))
print('Deterministic Wikipedia sample selected:',len(heap),flush=True)
records=[]
for _,identity,row in sorted(heap,key=lambda x:x[1]):
 records.append({'id':'wiki:'+identity,'group':'wiki:'+identity,'text':row['text'],'source':'Turkish Wikipedia 20231101','title':row['title'],'url':row['url'],'license':'CC-BY-SA-3.0/GFDL'})
indices=[json.loads(line) for line in Path('data/drive-v3/document-index.jsonl').read_text().splitlines()]
for oldsplit in ['train','val']:
 groups=[row['group'] for row in indices if row['split']==oldsplit]
 docs=Path(f'data/drive-v3/{oldsplit}.txt').read_text().splitlines()
 assert len(groups)==len(docs)
 for index,(group,text) in enumerate(zip(groups,docs)):
  records.append({'id':f'academic:{oldsplit}:{index}','group':f'academic:{group}','text':text,'source':'User-provided academic corpus','license':'User-provided; underlying rights not independently audited'})
lid=LanguageIdentifier.from_modelstring(model,norm_probs=True)
kept=[];seen=set()
for index,row in enumerate(records):
 text=unicodedata.normalize('NFC',row['text']).replace('\u00ad','')
 text='\n'.join(' '.join(line.split()) for line in text.splitlines() if line.strip())
 if '\ufffd' in text or '\0' in text:
  counts['corrupt_text_removed']+=1;continue
 if re.search(r'\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b',text):
  counts['possible_email_removed']+=1;continue
 if len(text)<200:
  counts['short_removed']+=1;continue
 language,probability=lid.classify(text[:12000])
 if language!='tr' or probability<.90:
  counts['language_removed']+=1;continue
 # Role delimiters are not natural corpus instructions.
 if any(token in text for token in SPECIALS):
  counts['reserved_delimiter_removed']+=1;continue
 digest=hashlib.sha256(' '.join(text.casefold().split()).encode()).hexdigest()
 if digest in seen:
  counts['exact_duplicate_removed']+=1;continue
 seen.add(digest);row.update(text=text,text_sha256=digest,language_confidence=float(probability));kept.append(row)
 if (index+1)%5000==0:print('Language checked',index+1,'kept',len(kept),flush=True)
# Group documents sharing long verbatim paragraphs/windows before assigning a split.
parent={}
def find(x):
 parent.setdefault(x,x)
 if parent[x]!=x:parent[x]=find(parent[x])
 return parent[x]
def union(a,b):
 a,b=find(a),find(b)
 if a!=b:parent[max(a,b)]=min(a,b)
fingerprints={}
for row in kept:
 group=row['group'];find(group)
 words=row['text'].casefold().split()
 for start in range(0,len(words)-63,32):
  digest=hashlib.blake2b(' '.join(words[start:start+64]).encode(),digest_size=16).digest()
  if digest in fingerprints:union(group,fingerprints[digest])
  else:fingerprints[digest]=group
for row in kept:
 row['group']=find(row['group'])
 bucket=int(hashlib.sha256(('v2:42:'+row['group']).encode()).hexdigest()[:8],16)%1000
 row['split']='train' if bucket<850 else 'val' if bucket<925 else 'test'
manifest={'purpose':'Tokenizer development corpus and pipeline qualification data; NOT the full target pretraining corpus',
 'wikipedia':json.loads((root/'raw/sources.json').read_text()),'seed':42,
 'sampling':'30,000 Wikipedia articles selected by smallest stable ID hash, before language filtering; all eligible existing academic documents considered',
 'cleaning':'NFC, whitespace, soft-hyphen cleanup; reject corruption, email addresses and reserved delimiters; langid tr confidence >=0.90; exact dedup',
 'split':'Group by article/original academic source group; shared 64-word windows at stride 32 merge groups; fixed 85/7.5/7.5 hash split',
 'counts':dict(counts),'limitations':['Language identification is statistical and may reject genuine Turkish.','Window dedup is not a guarantee of absence of all paraphrase or near-duplicate leakage.','User-provided academic material has not been independently rights-audited.','The sampled corpus is much smaller than the 20B-token production plan.']}
for split in ['train','val','test']:
 rows=[r for r in kept if r['split']==split];assert rows
 file=out/f'{split}.jsonl'
 file.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
 manifest[split]={'documents':len(rows),'groups':len({r['group'] for r in rows}),'characters':sum(len(r['text']) for r in rows),'sources':dict(Counter(r['source'] for r in rows)),'sha256':file_sha(file)}
for a,b in [('train','val'),('train','test'),('val','test')]:
 assert not {r['group'] for r in kept if r['split']==a}&{r['group'] for r in kept if r['split']==b}
 assert not {r['text_sha256'] for r in kept if r['split']==a}&{r['text_sha256'] for r in kept if r['split']==b}
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({s:manifest[s] for s in ['train','val','test']},ensure_ascii=False,indent=2))
