"""Audit actual pinned Ai2 shards, preserve lineage and prepare NEXT tokenizer data."""
import argparse,collections,io,itertools,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
import zstandard
from langid.langid import LanguageIdentifier,model
from nextllm_v2.olmo3_data import adapt,digest
from nextllm_v2.tokenization import TurkishTokenizer,chat_prefix
from nextllm_v2.data import ChatDataset
from nextllm_v2.preference import PreferenceDataset
from nextllm_v2.planning import ROOT,read_json,file_sha

def rows(path,limit):
    if str(path).endswith('.parquet'):
        count=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if count>=limit:return
                count+=1;yield row
    else:
        with open(path,'rb') as stream,zstandard.ZstdDecompressor().stream_reader(stream) as decompressed:
            for line in itertools.islice(io.TextIOWrapper(decompressed),limit):yield json.loads(line)

def words(text):return ' '.join(text.casefold().split()).split()
def windows(value):
    w=words(value)
    return {digest(' '.join(w[i:i+64])) for i in range(0,len(w)-63,32)}
def payload(record):
    if 'text' in record:return record['text']
    chat=record.get('messages',record.get('chosen',[]))
    return '\n'.join(m['content'] for m in chat)

def prepare(limit=1000):
    import os;os.chdir(ROOT)
    lock=read_json('configs/olmo3/sources.lock.json');tok=TurkishTokenizer.load('data/v2/tokenizer/tokenizer.json')
    lid=LanguageIdentifier.from_modelstring(model,norm_probs=True);counts=collections.Counter();records=[];seen=set()
    for source in lock['sources']:
        path=Path(source['local_file'])
        if file_sha(path)!=source['sha256']:raise ValueError('Source checksum mismatch')
        for index,row in enumerate(rows(path,limit)):
            stage=source['stage'];counts[stage+':read']+=1
            try:
                record=adapt(row,stage);value=payload(record)
                query=value if stage in ['pretrain','midtrain','longcontext'] else '\n'.join(m['content'] for m in record.get('messages',record.get('chosen',[])) if m['role']=='user')
                language,confidence=lid.classify(query[:4000])
                if language not in ['en','tr'] or confidence<.9:raise ValueError('language_not_confident_tr_or_en')
                record.update(language=language,language_confidence=float(confidence))
                if stage=='sft':ChatDataset([record],tok,4096)
                if stage=='dpo':PreferenceDataset([record],tok,4096)
                if stage=='longcontext' and len(tok.encode(value))<4096:raise ValueError('not_a_long_document')
                key=digest(stage+':'+json.dumps(record,sort_keys=True,ensure_ascii=False))
                if key in seen:raise ValueError('exact_duplicate')
                seen.add(key)
                record.update(stage=stage,key=key,provenance={'repo':source['repo'],'revision':source['revision'],'file':source['path'],
                  'file_sha256':source['sha256'],'row':index,'source_id':str(row.get('id',row.get('prompt_id',''))),
                  'database_license':source['license'],'card_sha256':source['card_sha256']})
                records.append(record)
            except (ValueError,KeyError,TypeError) as error:counts[stage+':rejected:'+str(error)]+=1
        print('Read',stage,path.name,'accepted total',len(records),flush=True)
    # Union groups sharing exact long passages across stages, before splitting.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    owners={}
    for record in records:
        group=record['group'];find(group)
        for window in windows(payload(record)):
            if window in owners:union(group,owners[window])
            else:owners[window]=group
    blocked=set()
    for split in ['val','test']:
        with open(f'data/v2/corpus/{split}.jsonl',encoding='utf-8') as stream:
            for line in stream:
                for w in windows(json.loads(line)['text']):
                    if w in owners:blocked.add(find(owners[w]))
        with open(f'data/v2/tasks/{split}.jsonl',encoding='utf-8') as stream:
            for line in stream:
                for w in windows(json.loads(line)['context']):
                    if w in owners:blocked.add(find(owners[w]))
    records=[r for r in records if find(r['group']) not in blocked]
    for record in records:
        record['group']=find(record['group']);bucket=int(digest('olmo3-42:'+record['group'])[:8],16)%100
        record['split']='test' if bucket<10 else 'val' if bucket<20 else 'train'
    root=Path('data/olmo3/prepared');root.mkdir(parents=True,exist_ok=True)
    report={'sources_lock_sha256':file_sha('configs/olmo3/sources.lock.json'),'tokenizer_fingerprint':tok.fingerprint,
      'scope':'Bounded shard-prefix audit, NOT the full Ai2 data or a production corpus','counts':dict(counts),
      'old_heldout_overlap_groups_removed':len(blocked),'split_policy':'global prompt/exact 64-word-window union across all stages, SHA seed 42 ~80/10/10; exclude overlap with existing val/test',
      'limitations':['Near duplicates, translated equivalents and short shared passages can remain.','Selected shard prefixes are not representative of the complete upstream mixtures.','Database licenses do not independently clear all underlying source rights.']}
    for stage in ['pretrain','midtrain','longcontext','sft','dpo','rlvr']:
        directory=root/stage;directory.mkdir(exist_ok=True)
        manifest={'runtime':'nextllm-v2','stage':stage,'tokenizer_fingerprint':tok.fingerprint,
         'ready_for_general_assistant_sft':False,'ready_for_dpo':False,'ready_for_rlvr':False,
         'audit_only':True,'sources_lock_sha256':report['sources_lock_sha256'],'loss_boundary_policy':'mask_eos_to_bos','token_budget_unit':'input_stream_tokens'}
        for split in ['train','val','test']:
            selected=[r for r in records if r['stage']==stage and r['split']==split]
            path=directory/f'{split}.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
            spec={'file':str(path),'records':len(selected),'groups':len({r['group'] for r in selected}),'sha256':file_sha(path),
                  'languages':dict(collections.Counter(r['language'] for r in selected))}
            if stage in ['pretrain','midtrain','longcontext']:
                packed=directory/f'{split}.bin';tokens=0
                with packed.open('wb') as output:
                    for record in selected:
                        values=[tok.bos_id]+tok.encode(record['text'])+[tok.eos_id]
                        np.array(values,dtype='<u4').tofile(output);tokens+=len(values)
                spec.update(file=str(packed),tokens=tokens,sha256=file_sha(packed),documents_file=str(path),documents_sha256=file_sha(path))
            manifest[split]=spec
        (directory/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        report[stage]={s:manifest[s] for s in ['train','val','test']}
    Path('reports/olmo3/data-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({s:{p:report[s][p]['records'] for p in ['train','val','test']} for s in ['pretrain','midtrain','longcontext','sft','dpo','rlvr']},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rows-per-shard',type=int,default=1000);a=p.parse_args();prepare(a.rows_per_shard)
