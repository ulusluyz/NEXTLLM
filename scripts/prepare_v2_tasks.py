"""Prepare verified native reading tasks; these alone cannot qualify assistant SFT."""
import hashlib,html,json,re,sys,unicodedata
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nextllm_v2.tokenization import TurkishTokenizer,chat_prefix
from nextllm_v2.planning import file_sha
file_sha=lru_cache(maxsize=None)(file_sha)
ROOT=Path(__file__).resolve().parents[1]
import os
os.chdir(ROOT)
def clean(s):return ' '.join(html.unescape(unicodedata.normalize('NFC',s)).replace('\u00ad','').split())
def canon(s):return re.sub(r'\W+',' ',clean(s).replace('İ','i').replace('I','ı').casefold()).strip()
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def windows(text):
    words=canon(text).split()
    return {sha(' '.join(words[i:i+64])) for i in range(0,len(words)-63,32)}
def rows(path):
    with open(path,encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)
raw=Path('data/hf-native/raw');out=Path('data/v2/tasks');out.mkdir(parents=True,exist_ok=True)
tok=TurkishTokenizer.load('data/v2/tokenizer/tokenizer.json');origins=defaultdict(list)
for item in json.loads((raw/'native-origin-index.json').read_text()):
    for doc in json.loads(Path(item['file']).read_text())['data']:
        for para in doc.get('paragraphs',[]):
            for qa in para.get('qas',[]):
                origins[(clean(para['context']),clean(qa['question']))].append((item,doc,qa))
counts=Counter();seen={};conflicts=set()
for name in ['hf-thquad-train.json','hf-thquad-test.json']:
    for r in json.loads((raw/name).read_text()):
        counts['input_records']+=1
        ctx=clean(r.get('context',''));q=clean(r.get('question',''))
        a=r.get('answers',{}).get('text','');a=a[0] if isinstance(a,list) and a else a
        a=clean(a) if isinstance(a,str) else ''
        refs=origins.get((ctx,q),[])
        refs=[x for x in refs if a in [clean(v['text']) for v in x[2].get('answers',[])]]
        reason=None
        if not refs:reason='unverified_native_origin_or_answer'
        elif not a or a not in ctx or len(q)<6:reason='malformed_or_not_span'
        elif '\ufffd' in ctx+q+a or re.search(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|<\|(?:user|assistant|system|tool)\|>',ctx+q+a):reason='contact_or_reserved_or_encoding'
        messages=[{'role':'user','content':'Metin: '+ctx+'\nSoru: '+q},{'role':'assistant','content':a}]
        if reason is None and len(chat_prefix(tok,messages))-1>4096:reason='full_context_exceeds_4096'
        if reason:counts[reason]+=1;continue
        item,doc,qa=sorted(refs,key=lambda x:x[0]['source'])[0]
        key=sha(canon(ctx)+'\n'+canon(q));group=canon(doc.get('title','')) or sha(canon(ctx))
        record={'key':key,'group':group,'context':ctx,'question':q,'answer':a,'messages':messages,
                'source':item['source'],'source_file':item['file'],'source_file_sha256':file_sha(item['file']),
                'title':clean(doc.get('title','')),'source_id':str(r.get('id'))}
        if key in seen:
            counts['duplicates']+=1
            if canon(seen[key]['answer'])!=canon(a):conflicts.add(key)
        else:seen[key]=record
records=[r for k,r in seen.items() if k not in conflicts]
# Union article titles sharing an exact context before assigning any split.
parent={}
def find(x):
    parent.setdefault(x,x)
    if parent[x]!=x:parent[x]=find(parent[x])
    return parent[x]
def union(a,b):
    a,b=find(a),find(b)
    if a!=b:parent[max(a,b)]=min(a,b)
contexts={}
for r in records:
    group=r['group'];find(group);context=sha(canon(r['context']))
    if context in contexts:union(group,contexts[context])
    contexts[context]=group
for r in records:r['group']=find(r['group'])
groups=sorted({r['group'] for r in records},key=lambda g:sha('v2-42:'+g))
n=max(1,round(len(groups)*.1));val=set(groups[:n]);test=set(groups[n:2*n])
for r in records:r['split']='test' if r['group'] in test else 'val' if r['group'] in val else 'train'
# Remove entire heldout article groups if their passages share 64-word windows
# with pretraining train/val, or with task training; never crop around the answer.
heldout_windows=set().union(*(windows(r['context']) for r in records if r['split']!='train'))
known=set()
for split in ['train','val']:
    for r in rows(f'data/v2/corpus/{split}.jsonl'):known.update(windows(r['text']) & heldout_windows)
for r in records:
    if r['split']=='train':known.update(windows(r['context']) & heldout_windows)
blocked={r['group'] for r in records if r['split']!='train' and windows(r['context']) & known}
records=[r for r in records if r['group'] not in blocked]
counts['heldout_groups_removed_for_64_word_overlap']=len(blocked)
manifest={'runtime':'nextllm-v2','tokenizer_fingerprint':tok.fingerprint,
 'ready_for_general_assistant_sft':False,'scope':'Native Turkish source reading comprehension only; no generated examples.',
 'missing_coverage':['human-authored multi-turn assistant conversations','tool use trajectories','writing and planning tasks','MELA identity data must be mixed deliberately from the separate user-supplied examples'],
 'split_policy':'article/context union groups, seeded SHA order 80/10/10; whole heldout groups removed for 64-word overlap with pretraining train/val and QA train',
 'limitations':['Near-duplicates, shorter spans and paraphrases may remain.','Human factual review and full upstream license review remain required before production use.'],
 'filters':dict(counts),'original_sources_manifest_sha256':file_sha('data/hf-native/source-files.json')}
for split in ['train','val','test']:
    subset=[r for r in records if r['split']==split];p=out/f'{split}.jsonl'
    p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in subset))
    manifest[split]={'file':str(p),'records':len(subset),'groups':len({r['group'] for r in subset}),'sha256':file_sha(p)}
for a,b in [('train','val'),('train','test'),('val','test')]:
    assert not {r['group'] for r in records if r['split']==a}&{r['group'] for r in records if r['split']==b}
identity_path=Path('reports/v2/identity-extraction.json')
if identity_path.exists():
    identity=json.loads(identity_path.read_text());manifest['identity_candidates']={'file':identity['file'],'records':identity['examples'],'sha256':identity['sha256'],'included_in_train':False}
    manifest['missing_coverage'][-1]='Deliberate mixture with the separately extracted user-supplied identity examples'
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(manifest,ensure_ascii=False,indent=2))
