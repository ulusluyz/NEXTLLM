"""Run the frozen protocol on trained checkpoints, save EVERY raw output."""
import argparse,json,time,math
from pathlib import Path
from collections import defaultdict
import torch
from torch.nn import functional as F
from nextllm_v2.planning import ROOT,read_json,file_sha,canonical_sha
from inference import sample_top_k_top_p
from .loading import load_frozen_checkpoint
from .mechanism import ThetaConfig,ThetaReprocessor
from .budget import BudgetMeter
from .verification import verify

@torch.inference_mode()
def generate(model,tokenizer,task,condition,decoding,protocol):
    config=ThetaConfig(**{**protocol['theta'],'layers':tuple(protocol['theta']['layers'])})
    processor=None if condition=='native' else ThetaReprocessor(config,condition).eval()
    model.activation_reprocessor=processor;model.eval()
    prefix=[tokenizer.bos_id]+tokenizer.encode(task['prompt'])
    if len(prefix)+protocol['max_new_tokens']>model.config.max_seq_len:raise ValueError('No silent context truncation')
    values=list(prefix);chosen_logps=[];entropy=[];started=time.perf_counter()
    generator=torch.Generator(device='cpu').manual_seed(decoding['seed'])
    first_logits=None
    with BudgetMeter(model) as meter:
        for step in range(protocol['max_new_tokens']):
            x=torch.tensor([values],dtype=torch.long)
            logits=model(x,use_cache=False)[0,-1].float()
            if not bool(torch.isfinite(logits).all()):raise ValueError('Nonfinite logits')
            if first_logits is None:first_logits=logits.tolist()
            probs=F.softmax(logits,dim=-1)
            entropy.append(float(-(probs*F.log_softmax(logits,dim=-1)).sum()))
            if decoding['temperature']==0:token=int(logits.argmax())
            else:
                filtered=sample_top_k_top_p(logits/decoding['temperature'],top_k=protocol['top_k'],top_p=protocol['top_p'])
                token=int(torch.multinomial(F.softmax(filtered,dim=-1),1,generator=generator))
            chosen_logps.append(float(F.log_softmax(logits,dim=-1)[token]));values.append(token)
    continuation=values[len(prefix):]
    first_eos=continuation.index(tokenizer.eos_id) if tokenizer.eos_id in continuation else None
    answer_ids=continuation if first_eos is None else continuation[:first_eos]
    answer=tokenizer.decode(answer_ids)
    result={'condition':condition,'task_id':task['id'],'kind':task['kind'],'decoding':decoding['id'],'seed':decoding['seed'],
      'prompt_sha256':canonical_sha(prefix),'prompt_tokens':len(prefix),'generated_tokens':len(continuation),'generated_ids':continuation,
      'first_eos_index':first_eos,'scored_answer':answer,'raw_full_continuation':tokenizer.decode(continuation),
      'verification':verify(task,answer),'mean_token_entropy':sum(entropy)/len(entropy),
      'mean_chosen_logprob':sum(chosen_logps)/len(chosen_logps),'elapsed_seconds':time.perf_counter()-started,
      'budget':meter.result(processor),'first_logits':first_logits,
      'activation_trace_last_prefix':processor.last_trace[-len(config.layers):] if processor else []}
    return result

def compare(rows):
    paired=defaultdict(dict)
    for row in rows:paired[(row['checkpoint_sha256'],row['task_id'],row['decoding'])][row['condition']]=row
    output=[]
    for key,modes in paired.items():
        if 'theta_on' not in modes or 'theta_off' not in modes:continue
        on,off=modes['theta_on'],modes['theta_off']
        equal=(on['budget']==off['budget'] and on['prompt_sha256']==off['prompt_sha256'] and on['generated_tokens']==off['generated_tokens'])
        if not equal:raise AssertionError(('Equal compute contract violated',key))
        p,q=torch.tensor(on['first_logits']),torch.tensor(off['first_logits'])
        kl=float((p.softmax(-1)*(p.log_softmax(-1)-q.log_softmax(-1))).sum())
        output.append({'checkpoint_sha256':key[0],'task_id':key[1],'decoding':key[2],'matched_budget':equal,
          'first_logit_mean_abs_change':float((p-q).abs().mean()),'first_logit_kl_on_off':kl,
          'same_complete_output':on['generated_ids']==off['generated_ids'],'off_supported':off['verification']['supported'],
          'on_supported':on['verification']['supported'],'on_budget':on['budget']})
    return output

def run(output_dir,*,limit=None):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    if (output/'outputs.jsonl').exists():raise ValueError('Output exists; refusing to overwrite evidence')
    protocol=read_json(ROOT/'reports/theta/preregister.json');protocol_sha=file_sha(ROOT/'reports/theta/preregister.json')
    taskpath=ROOT/'reports/theta/tasks.jsonl'
    if file_sha(taskpath)!=protocol['task_file_sha256']:raise ValueError('Frozen task set changed')
    tasks=[json.loads(line) for line in taskpath.read_text().splitlines()]
    torch.set_num_threads(1);rows=[];checkpoint_integrity=[]
    modes=protocol['conditions']
    for family,path_key,sha_key in [('primary','primary_checkpoint','primary_sha256'),('secondary','secondary_checkpoint','secondary_sha256')]:
        path=ROOT/protocol[path_key]
        if file_sha(path)!=protocol[sha_key]:raise ValueError('Checkpoint changed before the study')
        model,tokenizer,metadata=load_frozen_checkpoint(path)
        original={name:value.clone() for name,value in model.state_dict().items()}
        eligible=tasks if family=='primary' else [t for t in tasks if t['kind']==protocol['secondary_task_kind']]
        if limit is not None:eligible=eligible[:limit]
        decodings=protocol['decoding'] if family=='primary' else protocol['decoding'][:1]
        for decoding in decodings:
            for task in eligible:
                if not decoding['all_tasks'] and task['kind'] not in protocol['sampling_task_kinds']:continue
                for condition in (modes if family=='primary' else protocol['secondary_conditions']):
                    row=generate(model,tokenizer,task,condition,decoding,protocol)
                    row.update(checkpoint_family=family,checkpoint_sha256=metadata['sha256'],checkpoint_parameters=metadata['parameters'])
                    rows.append(row)
                    with (output/'outputs.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                print(f'{family} {decoding["id"]} {task["id"]}: '+', '.join(r['condition']+'='+r['verification']['status'] for r in rows[-(3 if family=='primary' else 2):]),flush=True)
        model.activation_reprocessor=None
        intact=(all(torch.equal(value,original[name]) for name,value in model.state_dict().items()) and file_sha(path)==metadata['sha256'])
        if not intact:raise AssertionError('Frozen checkpoint or live weight changed')
        checkpoint_integrity.append({**metadata,'weights_and_file_unchanged':intact})
    pairs=compare(rows)
    (output/'pairs.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2)+'\n')
    counts=defaultdict(lambda:{'n':0,'supported':0,'status_counts':defaultdict(int),'seconds':0.})
    for r in rows:
        key='|'.join([r['checkpoint_family'],r['kind'],r['condition'],r['decoding']]);group=counts[key]
        group['n']+=1;group['supported']+=int(r['verification']['supported']);group['status_counts'][r['verification']['status']]+=1;group['seconds']+=r['elapsed_seconds']
    summary={'protocol_sha256':protocol_sha,'task_file_sha256':file_sha(taskpath),'limited_pilot':limit is not None,
      'checkpoints':checkpoint_integrity,'total_generations':len(rows),'matched_compute_pairs':len(pairs),
      'all_main_pairs_matched_compute':all(r['matched_budget'] for r in pairs),'groups':dict(counts),
      'different_output_pairs':sum(not p['same_complete_output'] for p in pairs),
      'mean_first_logit_change':sum(p['first_logit_mean_abs_change'] for p in pairs)/len(pairs),
      'conclusion_policy':'Changes in activations/logits are mechanism evidence only, not learning or hypothesis success. Unverified outputs are never counted as verified discoveries.',
      'outputs_sha256':file_sha(output/'outputs.jsonl'),'pairs_sha256':file_sha(output/'pairs.json')}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'generations':len(rows),'pairs':len(pairs),'matched':summary['all_main_pairs_matched_compute']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='reports/theta/main');p.add_argument('--pilot-limit',type=int);a=p.parse_args();run(a.output,limit=a.pilot_limit)
