"""Fetch bounded, SHA-verified source shards; never download model weights/token IDs."""
import argparse,json,sys,urllib.request,urllib.parse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nextllm_v2.planning import ROOT,read_json,file_sha

def select(info,stage):
    suffix='.parquet' if stage in ['sft','dpo','rlvr'] else '.jsonl.zst'
    files=[f for f in info['siblings'] if f['rfilename'].endswith(suffix) and 32768<=f.get('size',0)<=256*1024**2]
    if stage=='pretrain':
        preferred=[f for f in files if 'education_and_jobs' in f['rfilename']]
    elif stage=='midtrain':
        preferred=[f for f in files if any(x in f['rfilename'] for x in ['finemath','wiki','math']) and 'common_crawl' not in f['rfilename']]
    elif stage=='longcontext':
        preferred=[f for f in files if any(x in f['rfilename'] for x in ['olmocr','arxiv','pdf'])]
    else:preferred=files
    if not preferred:preferred=files
    if not preferred:raise ValueError('No shard fits the explicit 256 MiB download cap')
    return min(preferred,key=lambda f:f['size'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true');args=parser.parse_args()
    import os;os.chdir(ROOT)
    lockpath=Path('configs/olmo3/sources.lock.json')
    mapping={'pretrain':'dolma3_mix-6T','midtrain':'dolma3_dolmino_mix-100B-1025','longcontext':'dolma3_longmino_mix-50B-1025','sft':'Dolci-Instruct-SFT','dpo':'Dolci-Instruct-DPO','rlvr':'Dolci-Instruct-RL'}
    if lockpath.exists():lock=read_json(lockpath)
    else:
        lock={'schema':1,'upstream':'Ai2 Olmo 3 Instruct pathway','selection':'One bounded shard per stage for adapter audit; not a representative corpus or complete training mix','sources':[]}
        for stage,name in mapping.items():
            info=read_json(Path('data/olmo3/raw')/name/'info.json');chosen=select(info,stage)
            lock['sources'].append({'stage':stage,'repo':'allenai/'+name,'revision':info['sha'],
              'path':chosen['rfilename'],'bytes':chosen['size'],'sha256':chosen['lfs']['sha256'],
              'local_file':str(Path('data/olmo3/raw')/name/Path(chosen['rfilename']).name),
              'license':info.get('cardData',{}).get('license'),'card_sha256':file_sha(Path('data/olmo3/raw')/name/'README.md')})
        lockpath.write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n')
    for source in lock['sources']:
        path=Path(source['local_file']);path.parent.mkdir(parents=True,exist_ok=True);print(source['stage'],source['repo'],source['path'],source['bytes'],flush=True)
        if not args.download:continue
        if path.exists() and file_sha(path)==source['sha256']:continue
        temporary=path.with_suffix(path.suffix+'.part');url='https://huggingface.co/datasets/'+source['repo']+'/resolve/'+source['revision']+'/'+urllib.parse.quote(source['path'])
        with urllib.request.urlopen(url,timeout=90) as response,temporary.open('wb') as stream:
            count=0
            while block:=response.read(1024*1024):
                count+=len(block)
                if count>source['bytes']:raise ValueError('Download exceeds pinned size')
                stream.write(block)
        if count!=source['bytes'] or file_sha(temporary)!=source['sha256']:raise ValueError('Pinned shard checksum mismatch')
        temporary.replace(path)
if __name__=='__main__':main()
