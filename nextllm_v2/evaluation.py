"""Heldout checks bound to model, tokenizer, datasets and predeclared gates."""
import argparse,json,math,re
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F
from config import ModelConfig
from model import NEXTModel
from inference import generate_tokens
from . import bundles
from .data import PackedDataset
from .planning import ROOT,read_json,file_sha,canonical_sha
from .tokenization import chat_prefix

def normalize(text):
    return ' '.join(re.sub(r'[^\w\s]',' ',text.replace('İ','i').replace('I','ı').casefold()).split())
def answer_scores(prediction,reference):
    p,r=normalize(prediction),normalize(reference)
    a,b=p.split(),r.split();common=sum((Counter(a)&Counter(b)).values())
    return float(p==r),(2*common/(len(a)+len(b)) if a or b else 1.)
def repetition(text):
    w=normalize(text).split();grams=[tuple(w[i:i+4]) for i in range(len(w)-3)]
    return (len(grams)-len(set(grams)))/len(grams) if grams else 0.

def language_statistics(model,dataset,device,*,max_target_tokens=131072,use_bf16=False):
    """PPL numerator and denominator both exclude ignored document-boundary targets."""
    from contextlib import nullcontext
    if max_target_tokens<=0:raise ValueError('Evaluation budget must be positive')
    loss_sum=0.;targets=0;masked=0
    model.eval()
    with torch.inference_mode():
        for x,y in dataset:
            if targets>=max_target_tokens:break
            x=x[None].to(device);y=y.to(device)
            context=torch.autocast('cuda',dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with context:logits=model(x)
            valid=y!=-100;masked+=int((~valid).sum())
            selected=valid.nonzero(as_tuple=True)[0][:max_target_tokens-targets]
            if not selected.numel():continue
            loss_sum+=float(F.cross_entropy(logits[0,selected].float(),y[selected],reduction='sum'))
            targets+=selected.numel()
    if not targets:raise ValueError('No supervised language targets')
    return {'target_tokens':targets,'masked_boundary_targets':masked,'loss_sum':loss_sum,
            'perplexity':math.exp(min(700,loss_sum/targets)),
            'boundary_policy':'mask_eos_to_bos'}

def evaluate(checkpoint,output,phase,*,split='val',max_language_tokens=131072):
    if phase not in ['pretrain','assistant'] or split not in ['val','test']:raise ValueError('Invalid evaluation phase/split')
    saved,tok=bundles.read(checkpoint)
    plan=saved['extra_info']['model_plan']
    if plan.get('purpose')!='production' or not saved['progress'].get('complete'):raise ValueError('Only completed production weights can be evaluated for activation')
    expected='pretrain' if phase=='pretrain' else 'sft'
    if saved['extra_info']['phase'] not in (['sft','dpo','rlvr'] if phase=='assistant' else [expected]):raise ValueError('Wrong checkpoint phase')
    gates=read_json('configs/v2/gates.json');packed=read_json('data/v2/packed/manifest.json')
    if packed['tokenizer_fingerprint']!=tok.fingerprint:raise ValueError('Language dataset tokenizer mismatch')
    spec=packed[split]
    if file_sha(spec['file'])!=spec['sha256']:raise ValueError('Language data checksum mismatch')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu':raise RuntimeError('Production evaluation requires the prepared GPU runtime; no silent tiny model fallback')
    model=NEXTModel(ModelConfig(**saved['config'])).to(device);model.load_state_dict(saved['model_state_dict']);model.eval()
    dataset=PackedDataset(spec['file'],saved['config']['max_seq_len'],tok.bos_id,tok.eos_id)
    language=language_statistics(model,dataset,device,max_target_tokens=max_language_tokens,use_bf16=True)
    language['passed']=(language['target_tokens']>=gates['language_min_target_tokens']
                        and language['perplexity']<=gates['language_max_perplexity'])
    result={'checkpoint_sha256':file_sha(checkpoint),'tokenizer_fingerprint':tok.fingerprint,
            'gates_sha256':canonical_sha(gates),'language_manifest_sha256':file_sha('data/v2/packed/manifest.json'),
            'phase':phase,'split':split,'language_gate':language,'overall_passed':False}
    if phase=='assistant':
        tasks=read_json('data/v2/tasks/manifest.json');spec=tasks[split]
        if tasks['tokenizer_fingerprint']!=tok.fingerprint or file_sha(spec['file'])!=spec['sha256']:raise ValueError('QA data identity mismatch')
        em=f1=repeat=0.;count=0
        with open(spec['file'],encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line);prompt=chat_prefix(tok,row['messages'][:-1])
                budget=min(128,model.config.max_seq_len-len(prompt))
                if budget<1:raise ValueError('Heldout full context leaves no generation space')
                output_ids=generate_tokens(model,prompt,budget,temperature=0.,eos_id=tok.eos_id,device=device)
                answer=tok.decode(output_ids[len(prompt):],skip_special_tokens=True)
                a,b=answer_scores(answer,row['answer']);em+=a;f1+=b;repeat+=repetition(answer);count+=1
        qa={'examples':count,'exact_match':em/max(1,count),'word_f1':f1/max(1,count),'repeated_fourgram_fraction':repeat/max(1,count)}
        qa['passed']=count>=gates['qa_min_examples'] and qa['exact_match']>=gates['qa_min_exact_match'] and qa['word_f1']>=gates['qa_min_word_f1'] and qa['repeated_fourgram_fraction']<=gates['generation_max_repeated_fourgram_fraction']
        result.update(qa_gate=qa,tasks_manifest_sha256=file_sha('data/v2/tasks/manifest.json'))
        result['overall_passed']=language['passed'] and qa['passed']
    else:result['overall_passed']=language['passed']
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--phase',choices=['pretrain','assistant'],required=True);parser.add_argument('--split',choices=['val','test'],default='val')
    args=parser.parse_args();import os;os.chdir(ROOT)
    print(json.dumps(evaluate(args.checkpoint,args.output,args.phase,split=args.split),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
