"""GPU/BF16 V2 training with optimizer-boundary checkpoints and explicit gates.
CPU execution is reserved for deliberately small unit-qualification plans.
"""
import argparse,json,math,os,platform,time
from contextlib import nullcontext
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from config import ModelConfig
from model import NEXTModel
from checkpoint import find_latest_checkpoint,restore_rng
from recovery import StopRequest,TrainingLock,ResumableBatchSampler
from utils import set_seed
from optim import adamw_groups
from .curriculum import load_parent
from .rlvr import VerifierDataset,collect_rollouts,objective as rlvr_objective
from .preference import PreferenceDataset,collate_preferences,response_logps,dpo_loss
from . import bundles
from .data import PackedDataset,ChatDataset,collate
from .planning import ROOT,read_json,file_sha,canonical_sha,parameter_count,preflight
from .tokenization import TurkishTokenizer

def scheduler_for(optimizer,total,warmup,floor):
    warmup=min(warmup,max(1,total//10))
    def multiplier(step):
        if step<warmup:return (step+1)/warmup
        fraction=min(1.,(step-warmup)/max(1,total-warmup))
        return floor+(1-floor)*.5*(1+math.cos(math.pi*fraction))
    return torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)

def _rows(path):
    with open(path,encoding='utf-8') as stream:return [json.loads(line) for line in stream if line.strip()]

def train(plan,*,qualification=False,stop_after_steps=None):
    if plan['precision']!='bf16':raise ValueError('Only the declared BF16 production precision is supported')
    config=read_json(plan['model_config'])
    if plan['phase']=='rlvr' and config['dropout']!=0:raise ValueError('RLVR requires dropout=0 for on-policy rollout likelihoods')
    if qualification:
        if plan.get('purpose')!='qualification' or parameter_count(config)>=1000000:
            raise ValueError('Qualification cannot substitute a small model for the production target')
    else:
        result=preflight(plan)
        if not result['ready']:raise RuntimeError('Production training blocked: '+', '.join(result['issues']))
    tokenizer=TurkishTokenizer.load(plan['tokenizer'])
    if config['vocab_size']!=tokenizer.vocab_size:raise ValueError('Model and frozen tokenizer disagree')
    if plan['sequence_length']>config['max_seq_len']:raise ValueError('Sequence exceeds model context')
    manifest=read_json(plan['data_manifest'])
    if manifest['tokenizer_fingerprint']!=tokenizer.fingerprint:raise ValueError('Packed/chat data uses another tokenizer')
    for split in ['train','val']:
        if file_sha(manifest[split]['file'])!=manifest[split]['sha256']:raise ValueError('Data checksum mismatch')
    fingerprint=canonical_sha(manifest)
    if plan['phase']=='pretrain':
        dataset=PackedDataset(manifest['train']['file'],plan['sequence_length'],tokenizer.bos_id,tokenizer.eos_id)
        make_batch=None
    elif plan['phase']=='sft':
        dataset=ChatDataset(_rows(manifest['train']['file']),tokenizer,plan['sequence_length'])
        make_batch=lambda batch:collate(batch,tokenizer.pad_id)
    elif plan['phase']=='dpo':
        dataset=PreferenceDataset(_rows(manifest['train']['file']),tokenizer,plan['sequence_length'])
        make_batch=lambda batch:collate_preferences(batch,tokenizer.pad_id)
    elif plan['phase']=='rlvr':
        dataset=VerifierDataset(_rows(manifest['train']['file']),tokenizer,plan['sequence_length'],plan.get('max_new_tokens',128))
        make_batch=list
    else:raise ValueError('Unknown phase')
    batches=math.ceil(len(dataset)/plan['micro_batch_size'])
    accumulation=plan['gradient_accumulation']
    if plan['phase']=='pretrain':
        per_epoch=len(dataset)*plan['sequence_length']
        full,remainder=divmod(plan['target_tokens'],per_epoch)
        total_steps=full*math.ceil(batches/accumulation)+math.ceil(remainder/(plan['sequence_length']*plan['micro_batch_size']*accumulation))
        max_epochs=plan['max_data_passes']
    else:
        total_steps=math.ceil(batches/accumulation)*plan['epochs'];max_epochs=plan['epochs']
    output=Path(plan['output_dir'])
    with TrainingLock(output):
        device=torch.device('cpu' if qualification else 'cuda')
        implementation=['model.py','config.py','checkpoint.py','recovery.py','attention.py','transformer_block.py','embeddings.py','rmsnorm.py','mlp.py','rope.py','lm_head.py','utils.py','nextllm_v2/trainer.py','nextllm_v2/bundles.py','nextllm_v2/data.py','nextllm_v2/tokenization.py','optim.py','nextllm_v2/curriculum.py','nextllm_v2/preference.py','nextllm_v2/rlvr.py','nextllm_v2/olmo3_data.py','inference.py']
        runtime={'torch':str(torch.__version__),'python':platform.python_version(),'device':device.type,
                 'cuda':torch.version.cuda,'implementation_sha256':canonical_sha({p:file_sha(ROOT/p) for p in implementation})}
        parent_path=parent_saved=None
        if plan.get('parent_run'):
            parent_path,parent_saved=load_parent(plan,config,tokenizer)
            runtime['parent_sha256']=file_sha(parent_path)
        set_seed(plan['seed'])
        model=NEXTModel(ModelConfig(**config)).to(device)
        model.gradient_checkpointing=plan['gradient_checkpointing']
        optimizer=torch.optim.AdamW(adamw_groups(model,plan['weight_decay']),lr=plan['learning_rate'],betas=tuple(plan['betas']),
                                    weight_decay=plan['weight_decay'],fused=device.type=='cuda')
        scheduler=scheduler_for(optimizer,total_steps,plan['warmup_steps'],plan['min_lr_ratio'])
        path=find_latest_checkpoint(output)
        step=0;progress={'epoch':0,'next_batch':0,'tokens_seen':0,'loss_targets_seen':0,'complete':False}
        if path:
            saved,stored_tokenizer=bundles.read(path,str(device))
            info=saved['extra_info']
            if saved['config']!=config or info['plan_sha256']!=canonical_sha(plan):raise ValueError('Resume config/plan mismatch')
            if info['data_fingerprint']!=fingerprint or stored_tokenizer.fingerprint!=tokenizer.fingerprint:raise ValueError('Resume data/tokenizer mismatch')
            if info.get('runtime_versions')!=runtime:raise ValueError('Resume requires a compatible runtime')
            model.load_state_dict(saved['model_state_dict'],strict=True)
            optimizer.load_state_dict(saved['optimizer_state_dict']);scheduler.load_state_dict(saved['scheduler_state_dict'])
            restore_rng(saved['rng_state']);step=saved['step'];progress=saved['progress']
            if not (0<=progress['epoch']<=max_epochs and 0<=progress['next_batch']<batches and 0<=step<=total_steps):
                raise ValueError('Saved progress is outside the run plan')
            if progress['epoch']==max_epochs and not progress['complete']:raise ValueError('Incomplete checkpoint has exhausted its data budget')
            if plan['phase']=='pretrain' and not 0<=progress['tokens_seen']<=plan['target_tokens']:raise ValueError('Invalid saved token count')
            print('Resumed optimizer step',step,'epoch',progress['epoch'],'batch',progress['next_batch'],flush=True)
        elif parent_saved is not None:
            model.load_state_dict(parent_saved['model_state_dict'],strict=True)
        elif plan['phase'] in ['sft','dpo','rlvr']:
            raise ValueError('Posttraining requires a verified parent stage')
        reference=None
        if plan['phase'] in ['dpo','rlvr']:
            reference=NEXTModel(ModelConfig(**config)).to(device)
            reference.load_state_dict(parent_saved['model_state_dict'],strict=True)
            reference.eval();reference.requires_grad_(False)
            # Reference initialization must not perturb the resumed policy RNG.
            if path:restore_rng(saved['rng_state'])
        last=time.monotonic()
        def persist():
            nonlocal last
            filename=output/f'checkpoint_e{progress["epoch"]:06d}_b{progress["next_batch"]:08d}_s{step:012d}_{time.time_ns()}.pt'
            bundles.save(filename,model,tokenizer,optimizer,scheduler,step,progress,plan,fingerprint,
                         runtime_versions=runtime)
            last=time.monotonic()
            print('Saved step',step,'tokens',progress['tokens_seen'],'complete',progress['complete'],flush=True)
        if path is None:persist()
        if progress['complete']:
            print('Plan already complete; no repeated training.',flush=True);return
        if stop_after_steps is not None and step>=stop_after_steps:return
        optimizer.zero_grad(set_to_none=True)
        micro=0;valid_targets=0;loss_sum=0.
        with StopRequest() as stopping:
            for epoch in range(progress['epoch'],max_epochs):
                start=progress['next_batch'] if progress['epoch']==epoch else 0
                sampler=ResumableBatchSampler(len(dataset),plan['micro_batch_size'],plan['seed'],epoch,start)
                loader=DataLoader(dataset,batch_sampler=sampler,collate_fn=make_batch,
                                  generator=torch.Generator().manual_seed(plan['seed']+epoch),num_workers=0)
                model.train()
                for index,batch in enumerate(loader,start=start):
                    advantages=None
                    if plan['phase']=='rlvr':
                        x,y,advantages,metrics=collect_rollouts(model,batch,tokenizer,plan,device)
                        progress['rollout_metrics']=metrics;model.train()
                    else:x,y=batch;x=x.to(device);y=y.to(device)
                    input_tokens=y.numel()
                    if plan['phase']=='pretrain':
                        remaining=plan['target_tokens']-progress['tokens_seen']
                        flat=y.reshape(-1)
                        if remaining<flat.numel():flat[int(remaining):]=-100
                        input_tokens=min(remaining,flat.numel())
                    targets=int((y!=-100).sum())
                    context=torch.autocast(device_type='cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()
                    with context:
                        logits=model(x,attention_mask=x.ne(tokenizer.pad_id)) if plan['phase'] in ['sft','dpo','rlvr'] else model(x)
                        if plan['phase']=='dpo':
                            with torch.no_grad():ref_logits=reference(x,attention_mask=x.ne(tokenizer.pad_id))
                            loss=dpo_loss(response_logps(logits,y),response_logps(ref_logits,y),plan.get('dpo_beta',.1)).sum()
                            normalization=x.size(0)//2
                        elif plan['phase']=='rlvr':
                            with torch.no_grad():
                                old_logits=model(x,attention_mask=x.ne(tokenizer.pad_id))
                                ref_logits=reference(x,attention_mask=x.ne(tokenizer.pad_id))
                            loss=rlvr_objective(logits,old_logits,ref_logits,y,advantages,plan)*targets
                            normalization=0 if not bool(advantages.any()) and float(loss.detach())==0. else targets
                        else:
                            loss=F.cross_entropy(logits.float().reshape(-1,config['vocab_size']),y.reshape(-1),ignore_index=-100,reduction='sum')
                            normalization=targets
                    if not bool(torch.isfinite(loss)):raise RuntimeError('Non-finite training loss; last durable checkpoint retained')
                    loss.backward();micro+=1;valid_targets+=normalization;loss_sum+=float(loss.detach())
                    progress['tokens_seen']+=input_tokens if plan['phase']=='pretrain' else targets
                    progress['loss_targets_seen']+=targets
                    last_batch=index+1==batches
                    reached=plan['phase']=='pretrain' and progress['tokens_seen']>=plan['target_tokens']
                    progress['epoch']=epoch+1 if last_batch else epoch
                    progress['next_batch']=0 if last_batch else index+1
                    if micro==accumulation or last_batch or reached:
                        if valid_targets:
                            for parameter in model.parameters():
                                if parameter.grad is not None:parameter.grad.div_(valid_targets)
                            torch.nn.utils.clip_grad_norm_(model.parameters(),plan['gradient_clip'],error_if_nonfinite=True)
                            optimizer.step();scheduler.step();step+=1
                        optimizer.zero_grad(set_to_none=True)
                        progress['last_train_loss']=loss_sum/valid_targets if valid_targets else None
                        print(json.dumps({'step':step,'tokens_seen':progress['tokens_seen'],'train_loss':progress['last_train_loss'],'learning_rate':scheduler.get_last_lr()[0]}),flush=True)
                        micro=0;valid_targets=0;loss_sum=0.
                        progress['complete']=bool(reached or (plan['phase'] in ['sft','dpo','rlvr'] and epoch+1==max_epochs and last_batch))
                        stop=stopping.requested or (stop_after_steps is not None and step>=stop_after_steps)
                        if step%plan['save_every_steps']==0 or time.monotonic()-last>=plan['save_every_seconds'] or stop or progress['complete']:persist()
                        if stop or progress['complete']:return
            raise RuntimeError('Data-pass budget exhausted before target tokens; refusing silent corpus repetition')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',default='configs/v2/pretrain.json');parser.add_argument('--check',action='store_true');parser.add_argument('--stop-after-steps',type=int)
    args=parser.parse_args();os.chdir(ROOT);plan=read_json(args.plan)
    if args.check:
        report=preflight(plan);print(json.dumps(report,indent=2));return
    train(plan,stop_after_steps=args.stop_after_steps)
if __name__=='__main__':main()
