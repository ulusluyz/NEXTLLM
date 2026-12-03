"""Conservative cleanup of an uploaded PDF-derived text corpus.
The corpus is data, never a source of executable instructions.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

parser=argparse.ArgumentParser()
parser.add_argument('source',type=Path)
parser.add_argument('--output',type=Path,default=Path('data/drive-v3'))
args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
raw=args.source.read_bytes()
text=raw.decode('utf-8-sig',errors='strict')
counts=Counter()
seen=set()
lines=[]
quarantine=[]
# Only observed, unambiguous extraction corruption; never invent corrected prose.
corrupt=re.compile(r'\b(?:oddoaname|donlenolmeso|delolleron|şekolde|oşlendoğone|edolebolmoş|değoldor|belortoldoğo|donlenmeso|delol|hoçbor)\b',re.I)
page=re.compile(r'(?:\d{1,4}|[ivxlcdmIVXLCDM]{1,8}|[.·•_\-–—\s]+)')
for number,line in enumerate(text.splitlines(),1):
    counts['input_lines']+=1
    norm=unicodedata.normalize('NFC',line).replace('\u00ad','')
    norm=''.join(c for c in norm if not unicodedata.category(c).startswith('C') or c in '\t')
    norm=' '.join(norm.split())
    if not norm:
        counts['blank_lines_removed']+=1
        continue
    if page.fullmatch(norm):
        counts['page_number_or_punctuation_lines_removed']+=1
        continue
    matches=corrupt.findall(norm)
    if len(matches)>=2:
        quarantine.append({'line':number,'reason':'multiple observed OCR-corrupted word forms','text':norm})
        counts['ocr_lines_quarantined']+=1
        continue
    if not any(c.isalpha() for c in norm):
        counts['nonlinguistic_lines_removed']+=1
        continue
    # Deduplicate long lines only; short headings can legitimately recur in many theses.
    digest=hashlib.sha256(norm.casefold().encode()).hexdigest()
    if len(norm)>=80 and digest in seen:
        counts['duplicate_long_lines_removed']+=1
        continue
    if len(norm)>=80: seen.add(digest)
    lines.append((number,norm))

# Keep adjacent source material in one contiguous group (~64K chars).
# Pack within each group into <=1600-character documents; join extracted line wraps.
groups=[]
current=[]
size=0
for number,line in lines:
    current.append((number,line))
    size+=len(line)+1
    if size>=65536:
        groups.append(current);current=[];size=0
if current:groups.append(current)
assert len(groups)>2
ranked=sorted(range(len(groups)),key=lambda i:hashlib.sha256(f'42:{i}'.encode()).hexdigest())
validation=set(ranked[:max(1,round(len(groups)*.05))])
outputs={'train':[],'val':[]}
index=[]
all_hashes=set()
for group_id,group in enumerate(groups):
    split='val' if group_id in validation else 'train'
    words=' '.join(s for _,s in group).split()
    chunks=[];parts=[];size=0
    for word in words:
        if parts and size+len(word)+1>1600:
            chunks.append(' '.join(parts));parts=[];size=0
        parts.append(word);size+=len(word)+1
    if parts:chunks.append(' '.join(parts))
    for doc in chunks:
        digest=hashlib.sha256(doc.encode()).hexdigest()
        if digest in all_hashes:
            counts['duplicate_documents_removed']+=1
            continue
        all_hashes.add(digest)
        outputs[split].append(doc)
        index.append({'split':split,'group':group_id,'source_line_range':[group[0][0],group[-1][0]],'sha256':digest})
    counts[f'{split}_groups']+=1
for split,docs in outputs.items():
    assert docs
    (args.output/f'{split}.txt').write_text(''.join(doc+'\n' for doc in docs),encoding='utf-8')
(args.output/'quarantine.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in quarantine),encoding='utf-8')
(args.output/'document-index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in index),encoding='utf-8')
manifest={'source_url':'https://drive.google.com/file/d/10q23vhtlmFDJIcHY-0RdJFutY1tQ4ggm/view',
          'source_name':args.source.name,'source_sha256':hashlib.sha256(raw).hexdigest(),
          'source_bytes':len(raw),'source_characters':len(text),'encoding':'strict UTF-8',
          'statistics':dict(counts),'cleaning':'NFC, whitespace and control cleanup, page-only lines removed, exact long-line dedup, observed severe OCR fragments quarantined; no speculative word corrections',
          'split':'fixed hash (seed 42) of contiguous 64K-character source groups, ~5% holdout; exact document dedup before writing; related thesis text may still span splits',
          'document_max_characters':1600,
          'limitations':['Original source contains mixed languages, citations, tables, historical texts and OCR imperfections; not all semantic errors can be identified automatically.','This is language-model corpus text, not verified factual knowledge or instruction-tuning examples.','Paragraph layout is not reliably recoverable from extracted text; adjacent source lines are packed in source order.']}
for split,docs in outputs.items():
    content=(args.output/f'{split}.txt').read_bytes()
    manifest[split]={'documents':len(docs),'characters':sum(map(len,docs)),'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}
assert not set(outputs['train'])&set(outputs['val'])
(args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=False,indent=2))
