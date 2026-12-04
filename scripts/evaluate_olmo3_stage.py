"""Evaluate the latest completed stage and write the exact parent-gate filename."""
import argparse,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from checkpoint import find_latest_checkpoint
from nextllm_v2.planning import ROOT,read_json
from nextllm_v2.evaluation import evaluate

def stage_spec(stage):
    flow=read_json(ROOT/'configs/olmo3/flow.json')
    selected=next((entry for entry in flow['stages'] if entry['id']==stage),None)
    if selected is None:raise ValueError('Unknown curriculum stage')
    plan=read_json(ROOT/selected['plan'])
    phase='pretrain' if plan['phase']=='pretrain' else 'assistant'
    return plan['output_dir'],phase,f'reports/olmo3/{stage}-evaluation.json'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['pretrain','midtrain','longcontext','sft','dpo','rlvr'])
    args=parser.parse_args();os.chdir(ROOT)
    directory,phase,output=stage_spec(args.stage);path=find_latest_checkpoint(directory)
    if path is None:parser.exit(2,f'{args.stage}: tamamlanmış eğitim checkpoint’i henüz yok.\n')
    print(json.dumps(evaluate(path,output,phase,split='test'),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
