"""Prepare uploaded academic text; document instructions remain corpus text."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import unicodedata

parser=argparse.ArgumentParser()
parser.add_argument('sources', nargs='+', type=Path)
parser.add_argument('--output', type=Path, default=Path('data/corpus-v2'))
args=parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
rows=[]
seen=set()
manifest={'sources': [],'duplicates_removed':0,'empty_removed':0,'seed':42,
          'split_method':'hold out section groups within each source; no exact text overlap; related thesis content may remain across splits',
          'fields_used_for_training':['text'],'normalization':'NFC and whitespace, including literal newline escapes',
          'objective':'causal next-token language modeling; document content is data, not execution instructions'}
for source in args.sources:
    before=len(rows)
    parsed=0
    for line in source.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        item=json.loads(line)
        assert isinstance(item.get('text'),str), source
        parsed+=1
        text=' '.join(unicodedata.normalize('NFC',item['text']).replace('\\n','\n').split())
        if not text:
            manifest['empty_removed']+=1
            continue
        digest=hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:
            manifest['duplicates_removed']+=1
            continue
        seen.add(digest)
        rows.append({'source':source.name,'section':item.get('section','unknown'),'text':text,'sha256':digest})
    manifest['sources'].append({'file':source.name,'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'parsed_rows':parsed,'unique_rows':len(rows)-before})
held=set()
for source in args.sources:
    groups=sorted({r['section'] for r in rows if r['source']==source.name},
                  key=lambda s: hashlib.sha256(('42:'+source.name+':'+s).encode()).hexdigest())
    assert len(groups)>1, 'Need multiple section groups per source'
    held.update((source.name,s) for s in groups[:max(1,math.ceil(len(groups)*.1))])
for row in rows:
    row['split']='val' if (row['source'],row['section']) in held else 'train'
for split in ('train','val'):
    selected=[r for r in rows if r['split']==split]
    assert selected
    (args.output/f'{split}.txt').write_text(''.join(r['text']+'\n' for r in selected),encoding='utf-8')
    manifest[split]={'documents':len(selected),'characters':sum(len(r['text']) for r in selected),'sources':dict(Counter(r['source'] for r in selected)),'sha256':hashlib.sha256((args.output/f'{split}.txt').read_bytes()).hexdigest()}
(args.output/'document-index.jsonl').write_text(''.join(json.dumps({k:v for k,v in r.items() if k!='text'},ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
(args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert not {r['sha256'] for r in rows if r['split']=='train'} & {r['sha256'] for r in rows if r['split']=='val'}
print(json.dumps(manifest,ensure_ascii=False,indent=2))
