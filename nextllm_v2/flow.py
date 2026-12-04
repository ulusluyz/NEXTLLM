"""Inspectable stage-by-stage execution; never bypass production hardware/data gates."""
import argparse,json,os
from pathlib import Path
from .planning import ROOT,read_json,preflight,file_sha

def inspect(flow_path='configs/olmo3/flow.json'):
    flow=read_json(flow_path);rows=[]
    for stage in flow['stages']:
        plan=read_json(stage['plan']);result=preflight(plan)
        result['stage']=stage['id'];result['plan_sha256']=file_sha(stage['plan']);rows.append(result)
    return {'flow':flow['name'],'ready':all(r['ready'] for r in rows),'stages':rows}

def main():
    p=argparse.ArgumentParser();p.add_argument('--flow',default='configs/olmo3/flow.json');p.add_argument('--stage');p.add_argument('--train',action='store_true')
    a=p.parse_args();os.chdir(ROOT)
    if not a.train:print(json.dumps(inspect(a.flow),ensure_ascii=False,indent=2));return
    if not a.stage:p.error('--train requires a named stage; no blind all-stage launch')
    stage=next((s for s in read_json(a.flow)['stages'] if s['id']==a.stage),None)
    if stage is None:p.error('Unknown stage')
    from .trainer import train
    train(read_json(stage['plan']))
if __name__=='__main__':main()
