"""Bounded on-policy group-relative RLVR with a registered numeric verifier.
This is a native NEXT adaptation, not Ai2's distributed OLMoRL implementation.
"""
import torch
from torch.utils.data import Dataset
from inference import generate_batch
from .tokenization import chat_prefix
from .data import collate
from .olmo3_data import numeric_answer,numeric_reward
from .preference import group_advantages,clipped_rlvr_loss

class VerifierDataset(Dataset):
    def __init__(self,rows,tokenizer,context,generation_budget):
        self.rows=rows
        if not rows:raise ValueError('Empty RLVR dataset')
        if generation_budget<1:raise ValueError('RLVR generation budget must be positive')
        for row in rows:
            if row.get('verifier')!='exact_numeric' or numeric_answer(row.get('ground_truth')) is None:
                raise ValueError('RLVR supports registered exact_numeric tasks only; no code execution')
            if len(chat_prefix(tokenizer,row['messages']))+generation_budget>context:raise ValueError('RLVR prompt and rollout exceed context')
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):return self.rows[index]

def collect_rollouts(model,records,tokenizer,plan,device):
    group=plan.get('rollouts_per_prompt',4)
    if type(group) is not int or group<2:raise ValueError('RLVR requires at least two rollouts')
    budget=plan.get('max_new_tokens',128)
    prefixes=[chat_prefix(tokenizer,row['messages']) for row in records]
    prompts=[list(prefix) for prefix in prefixes for _ in range(group)]
    outputs=generate_batch(model,prompts,budget,temperature=plan.get('temperature',.8),top_p=plan.get('top_p',.95),
                           eos_id=tokenizer.eos_id,pad_id=tokenizer.pad_id,device=device)
    examples=[];rewards=[]
    for i,(prefix,output) in enumerate(zip(prompts,outputs)):
        completion=output[len(prefix):]
        if not completion:raise ValueError('Empty RLVR rollout')
        response=tokenizer.decode(completion,skip_special_tokens=True)
        rewards.append(numeric_reward(response,records[i//group]['ground_truth']))
        labels=[-100]*len(prefix)+completion
        examples.append((torch.tensor(output[:-1]),torch.tensor(labels[1:])))
    x,y=collate(examples,tokenizer.pad_id)
    rewards=torch.tensor(rewards,device=device).reshape(len(records),group)
    return x.to(device),y.to(device),group_advantages(rewards),{
        'mean_reward':float(rewards.mean()),'zero_variance_groups':int((rewards.std(-1,unbiased=False)==0).sum())}

def token_logps(logits,labels):
    return torch.log_softmax(logits.float(),dim=-1).gather(-1,labels.clamp_min(0)[...,None]).squeeze(-1).masked_fill(labels==-100,0)

def objective(logits,old_logits,reference_logits,labels,advantages,plan):
    shape=(*advantages.shape,labels.size(1));mask=(labels!=-100).reshape(shape)
    return clipped_rlvr_loss(token_logps(logits,labels).reshape(shape),token_logps(old_logits,labels).detach().reshape(shape),
            token_logps(reference_logits,labels).detach().reshape(shape),advantages,mask,
            clip=plan.get('clip_ratio',.2),kl_beta=plan.get('kl_beta',.01))
