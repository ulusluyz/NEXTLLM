"""Materialize Turkish-first, non-repeated preview mixtures with NEXT token counts."""
import collections,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from nextllm_v2.planning import ROOT,read_json,file_sha
from nextllm_v2.tokenization import TurkishTokenizer
from nextllm_v2.olmo3_data import digest

def read_rows(path):
    with open(path,encoding='utf-8') as stream:return [json.loads(line) for line in stream if line.strip()]
def content(row):
    if 'text' in row:return row['text']
    chat=row.get('messages',row.get('chosen',[]))
    return '\n'.join(m['content'] for m in chat)

def constrained_mix(rows,tokenizer,tr_floor=.8):
    seen=set();tr=[];other=[]
    for row in rows:
        key=digest(json.dumps(row.get('messages',row.get('chosen',row.get('text'))),ensure_ascii=False,sort_keys=True))
        if key in seen:continue
        seen.add(key);n=len(tokenizer.encode(content(row)))
        (tr if row.get('language')=='tr' else other).append((row,n))
    counts=collections.Counter({'tr':sum(n for row,n in tr)})
    selected=[row for row,n in tr]
    # Never manufacture or oversample Turkish data to hide a missing language.
    limit=counts['tr']*(1-tr_floor)/tr_floor
    for row,n in sorted(other,key=lambda pair:digest('42:'+pair[0].get('group',content(pair[0])))):
        if sum(v for k,v in counts.items() if k!='tr')+n<=limit:
            selected.append(row);counts[row.get('language','unknown')]+=n
    return selected,dict(counts)

def main():
    import os;os.chdir(ROOT);tok=TurkishTokenizer.load('data/v2/tokenizer/tokenizer.json');root=Path('data/olmo3/blended')
    summary={}
    for stage in ['pretrain','midtrain','longcontext','sft','dpo','rlvr']:
        directory=root/stage;directory.mkdir(parents=True,exist_ok=True)
        base=read_json(f'data/olmo3/prepared/{stage}/manifest.json');manifest={**base,'mixture_policy':'Turkish content token floor 0.8, other languages at most 0.2; unique records only','audit_only':True}
        for split in ['train','val','test']:
            candidates=read_rows(f'data/olmo3/prepared/{stage}/{split}.jsonl')
            if stage in ['pretrain','longcontext']:
                for row in read_rows(f'data/v2/corpus/{split}.jsonl'):
                    if stage=='longcontext' and len(tok.encode(row['text']))<4096:continue
                    candidates.append({**row,'language':'tr','provenance':{'local_manifest_sha256':file_sha('data/v2/corpus/manifest.json'),'source':'previous verified Turkish corpus'}})
            if stage in ['midtrain','sft']:
                for row in read_rows(f'data/v2/tasks/{split}.jsonl'):
                    row={**row,'language':'tr','provenance':{'local_manifest_sha256':file_sha('data/v2/tasks/manifest.json'),'source':'verified original Turkish reading-comprehension sources'}}
                    if stage=='midtrain':row['text']=row['context']+'\nSoru: '+row['question']+'\nYanıt: '+row['answer']
                    candidates.append(row)
                if stage=='sft' and split=='train':
                    for row in read_rows('data/v2/identity/train.jsonl'):candidates.append({**row,'language':'tr','group':digest(row['messages'][0]['content'])})
            if stage=='rlvr':candidates=[r for r in candidates if r.get('verifier')=='exact_numeric']
            selected,counts=constrained_mix(candidates,tok)
            path=directory/f'{split}.jsonl';path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in selected))
            spec={'file':str(path),'sha256':file_sha(path),'records':len(selected),'language_content_tokens':counts}
            if stage in ['pretrain','midtrain','longcontext']:
                packed=directory/f'{split}.bin';n=0
                with packed.open('wb') as stream:
                    for row in selected:
                        ids=[tok.bos_id]+tok.encode(row['text'])+[tok.eos_id];np.array(ids,dtype='<u4').tofile(stream);n+=len(ids)
                spec.update(file=str(packed),sha256=file_sha(packed),tokens=n,documents_file=str(path),documents_sha256=file_sha(path))
            manifest[split]=spec
        manifest['language_content_tokens']=manifest['train']['language_content_tokens']
        (directory/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        summary[stage]={key:manifest['train'].get(key) for key in ['records','tokens','language_content_tokens']}
        print(stage,json.dumps(summary[stage]),flush=True)
    Path('reports/olmo3/mixtures.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
