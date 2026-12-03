"""Small CPU SFT diagnostic. Only assistant tokens and EOS contribute to loss.
Keeps original checkpoint immutable and supports exact same-plan resume.
"""
from optim import adamw_groups
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from checkpoint import (find_latest_checkpoint,read_checkpoint,save_checkpoint,
                        load_checkpoint,prune_checkpoints,file_digest)
from config import ModelConfig
from model import NEXTModel
from tokenizer import Tokenizer
from recovery import TrainingLock,StopRequest,ResumableBatchSampler
from train import make_scheduler
from utils import set_seed


def prompt_text(question):
    return f'Kullanıcı: {question} Asistan:'


def read_rows(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:raise ValueError('Empty QA dataset')
    for row in rows:
        if any(not isinstance(row.get(k),str) or not row[k].strip() for k in ['user','assistant']):
            raise ValueError('QA rows require nonempty user and assistant strings')
    if len({row['user'] for row in rows})!=len(rows):raise ValueError('Duplicate training prompts')
    return rows


class AssistantDataset(Dataset):
    def __init__(self,rows,tokenizer,max_length):
        self.examples=[]
        self.target_count=0
        self.prefix_lengths=[]
        for row in rows:
            prompt=prompt_text(row['user'])
            prefix=[tokenizer.bos_id]+tokenizer.encode(prompt)
            answer=tokenizer.encode(' '+row['assistant'])+[tokenizer.eos_id]
            ids=prefix+answer
            assert ids==[tokenizer.bos_id]+tokenizer.encode(prompt+' '+row['assistant'])+[tokenizer.eos_id]
            if len(ids)-1>max_length:raise ValueError('QA exceeds context; silent truncation is forbidden')
            x=torch.tensor(ids[:-1],dtype=torch.long)
            y=torch.tensor(ids[1:],dtype=torch.long)
            # x[prefix_len-1] (the last prompt token) predicts the first answer token.
            y[:len(prefix)-1]=-100
            assert int((y!=-100).sum())==len(answer)
            self.target_count+=len(answer)
            self.prefix_lengths.append(len(prefix))
            self.examples.append((x,y))
    def __len__(self):return len(self.examples)
    def __getitem__(self,i):return self.examples[i]


def collate(examples,pad_id):
    length=max(len(x) for x,y in examples)
    x=torch.full((len(examples),length),pad_id,dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,(a,b) in enumerate(examples):x[i,:len(a)]=a;y[i,:len(b)]=b
    return x,y


@torch.no_grad()
def measure(model,loader):
    model.eval();loss=0.;n=0
    for x,y in loader:
        logits=model(x)
        loss+=float(F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=-100,reduction='sum'))
        n+=int((y!=-100).sum())
    return loss/n


def run(args):
    directory=Path(args.checkpoint_dir)
    with TrainingLock(directory):
        resume=find_latest_checkpoint(directory)
        c=read_checkpoint(resume) if resume else read_checkpoint(args.parent)
        if resume and c['extra_info'].get('objective')!='assistant_only_sft_probe':
            raise ValueError('This checkpoint is not a compatible SFT probe')
        config=ModelConfig(**c['config']);tok=Tokenizer.from_dict(c['tokenizer'])
        train=read_rows(args.train_file);val=read_rows(args.val_file)
        if {r['user'] for r in train}&{r['user'] for r in val}:raise ValueError('Train/validation prompt overlap')
        settings={'epochs':args.epochs,'batch_size':args.batch_size,'lr':args.lr,'seed':args.seed,
                  'train_sha256':file_digest(args.train_file),'val_sha256':file_digest(args.val_file),
                  'torch_version':str(torch.__version__),'python_version':platform.python_version(),
                  'threads':torch.get_num_threads(),'device':'cpu'}
        if resume and c['extra_info']['training_settings']!=settings:
            raise ValueError('Resume requires identical SFT data, plan and runtime')
        train_ds=AssistantDataset(train,tok,config.max_seq_len)
        val_ds=AssistantDataset(val,tok,config.max_seq_len)
        make_batch=lambda batch:collate(batch,tok.pad_id)
        validation=DataLoader(val_ds,batch_size=args.batch_size,collate_fn=make_batch,
                              generator=torch.Generator().manual_seed(args.seed))
        per_epoch=math.ceil(len(train_ds)/args.batch_size)
        total_steps=per_epoch*args.epochs
        set_seed(args.seed)
        model=NEXTModel(config)
        model.load_state_dict(c['model_state_dict'],strict=True)
        optimizer=torch.optim.AdamW(adamw_groups(model,.01),lr=args.lr)
        scheduler=make_scheduler(optimizer,total_steps)
        progress={'epoch':0,'next_batch':0,'metrics':{}}
        step=0
        initialization=(c['extra_info']['initialization'] if resume else
                        {'path':str(args.parent),'sha256':file_digest(args.parent),'step':c['step']})
        if resume:
            meta=load_checkpoint(resume,model,optimizer,scheduler,tokenizer=tok,restore_random=True)
            progress=meta['progress'];step=meta['step']
            if not (0<=progress['epoch']<=args.epochs and 0<=progress['next_batch']<per_epoch):
                raise ValueError('Invalid SFT progress')
            if progress['epoch']==args.epochs and progress['next_batch']!=0:raise ValueError('Invalid completed progress')
            print(f'Resumed SFT at epoch {progress["epoch"]}, batch {progress["next_batch"]}, step {step}',flush=True)
        print(f'SFT: {len(train_ds)} train / {len(val_ds)} held-out questions; {train_ds.target_count} assistant targets/epoch; {total_steps} planned steps',flush=True)
        last_time=time.monotonic()
        def persist(val_loss=None):
            nonlocal last_time
            path=directory/f'checkpoint_e{progress["epoch"]:06d}_b{progress["next_batch"]:08d}_s{step:012d}_{time.time_ns()}.pt'
            info={'objective':'assistant_only_sft_probe','initialization':initialization,
                  'preset':'tiny','training_settings':settings,'train_rows':len(train_ds),'val_rows':len(val_ds),
                  'assistant_targets_per_epoch':train_ds.target_count,'total_steps':total_steps,
                  'validation_answer_loss':val_loss}
            save_checkpoint(path,model,optimizer,scheduler,step=step,epoch=progress['epoch'],
                            progress=progress,tokenizer=tok,extra_info=info)
            prune_checkpoints(directory,3,path)
            last_time=time.monotonic()
            print(f'SFT checkpoint: step {step}, epoch {progress["epoch"]}, batch {progress["next_batch"]}',flush=True)
        if not resume:persist()
        if progress['epoch']==args.epochs:
            print('SFT plan complete; no optimizer steps repeated.',flush=True);return
        if args.stop_after_step and step>=args.stop_after_step:return
        with StopRequest() as stop:
            for epoch in range(progress['epoch'],args.epochs):
                start=progress['next_batch'] if progress['epoch']==epoch else 0
                metrics=progress['metrics'] if start else {}
                total_loss=metrics.get('loss_sum',0.);total_targets=metrics.get('targets',0)
                sampler=ResumableBatchSampler(len(train_ds),args.batch_size,args.seed,epoch,start)
                loader=DataLoader(train_ds,batch_sampler=sampler,collate_fn=make_batch,
                                  generator=torch.Generator().manual_seed(args.seed+epoch))
                model.train()
                for index,(x,y) in enumerate(loader,start=start):
                    optimizer.zero_grad(set_to_none=True)
                    logits=model(x)
                    summed=F.cross_entropy(logits.reshape(-1,config.vocab_size),y.reshape(-1),ignore_index=-100,reduction='sum')
                    targets=int((y!=-100).sum())
                    (summed/targets).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step();scheduler.step();step+=1
                    total_loss+=float(summed.detach());total_targets+=targets
                    ended=index+1==per_epoch
                    progress=({'epoch':epoch+1,'next_batch':0,'metrics':{}} if ended else
                              {'epoch':epoch,'next_batch':index+1,'metrics':{'loss_sum':total_loss,'targets':total_targets}})
                    val_loss=None
                    if ended and ((epoch+1)%10==0 or epoch+1==args.epochs):
                        val_loss=measure(model,validation);model.train()
                        print(f'Epoch {epoch+1}: train answer loss {total_loss/total_targets:.4f}; held-out answer loss {val_loss:.4f}',flush=True)
                    stopping=stop.requested or (args.stop_after_step and step>=args.stop_after_step)
                    if step%10==0 or time.monotonic()-last_time>=30 or ended or stopping:persist(val_loss)
                    if stopping:
                        print('Stopped safely; rerun the same command to resume.',flush=True);return


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--parent',default=str(find_latest_checkpoint('checkpoints/drive-v3')))
    p.add_argument('--train_file',default='data/sft-probe/train.jsonl')
    p.add_argument('--val_file',default='data/sft-probe/val.jsonl')
    p.add_argument('--checkpoint_dir',default='checkpoints/sft-probe')
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--batch_size',type=int,default=4)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--stop_after_step',type=int)
    args=p.parse_args(argv)
    if args.epochs<=0 or args.batch_size<=0 or not math.isfinite(args.lr) or args.lr<=0:
        p.error('Positive epochs, batch size and finite learning rate required')
    run(args)

if __name__=='__main__':main()
