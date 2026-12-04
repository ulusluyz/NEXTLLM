"""Independent PyTorch CPU profiler corroboration on one frozen full prefix."""
import json
from pathlib import Path
import torch
from torch.profiler import profile,ProfilerActivity
from nextllm_v2.planning import ROOT,read_json,canonical_sha
from .loading import load_frozen_checkpoint
from .mechanism import ThetaConfig,ThetaReprocessor

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    protocol=read_json(ROOT/'reports/theta/preregister.json');task=json.loads((ROOT/'reports/theta/tasks.jsonl').read_text().splitlines()[0])
    model,tok,metadata=load_frozen_checkpoint(ROOT/protocol['primary_checkpoint'])
    x=torch.tensor([[tok.bos_id]+tok.encode(task['prompt'])]);results=[]
    for condition in ['theta_off','theta_on']:
        model.activation_reprocessor=ThetaReprocessor(ThetaConfig(**{**protocol['theta'],'layers':tuple(protocol['theta']['layers'])}),condition).eval()
        with profile(activities=[ProfilerActivity.CPU],record_shapes=True,with_flops=True) as prof:
            model(x,use_cache=False)
        events=prof.key_averages(group_by_input_shape=True)
        ledger=sorted([[e.key,e.input_shapes,e.count,e.flops] for e in events if e.flops],key=lambda x:json.dumps(x))
        results.append({'condition':condition,'reported_flops':sum(e.flops for e in events),
                        'flop_operator_signature_sha256':canonical_sha(ledger),'operators':ledger})
    report={'checkpoint_sha256':metadata['sha256'],'prompt_id':task['id'],'conditions':results,
      'equal_reported_flops':results[0]['reported_flops']==results[1]['reported_flops'],
      'equal_flop_operator_signatures':results[0]['flop_operator_signature_sha256']==results[1]['flop_operator_signature_sha256'],
      'limitations':'PyTorch does not report FLOPs for every fused/scalar operation; whole-study module-shape and associative-operation ledgers provide additional equality checks. Not wall-clock equality.'}
    assert report['equal_reported_flops'] and report['equal_flop_operator_signatures'] and results[0]['reported_flops']>0
    (ROOT/'reports/theta/profiler.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='conditions'})
if __name__=='__main__':run()
