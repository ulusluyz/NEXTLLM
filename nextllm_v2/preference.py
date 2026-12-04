"""NEXT-tokenizer DPO objective and RLVR math primitives, independent of Ai2 token IDs."""
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from .tokenization import chat_prefix
from .data import collate

class PreferenceDataset(Dataset):
    def __init__(self,rows,tokenizer,max_length):
        self.examples=[]
        for row in rows:
            chosen,rejected=row['chosen'],row['rejected']
            if chosen[:-1]!=rejected[:-1] or any(c[-1]['role']!='assistant' for c in [chosen,rejected]):raise ValueError('DPO requires identical prefixes and final assistant responses')
            if chosen[-1]['content']==rejected[-1]['content']:raise ValueError('DPO responses must differ')
            prefix=chat_prefix(tokenizer,chosen[:-1]);pair=[]
            for conversation in [chosen,rejected]:
                response=tokenizer.encode(conversation[-1]['content'])+[tokenizer.eos_id]
                ids=prefix+response
                if len(ids)-1>max_length:raise ValueError('DPO pair exceeds context; not silently truncated')
                labels=[-100]*len(prefix)+response
                pair.append((torch.tensor(ids[:-1]),torch.tensor(labels[1:])))
            self.examples.append(pair)
        if not self.examples:raise ValueError('Empty DPO dataset')
    def __len__(self):return len(self.examples)
    def __getitem__(self,index):return self.examples[index]

def collate_preferences(batch,pad_id):return collate([item for pair in batch for item in pair],pad_id)

def response_logps(logits,labels):
    valid=labels!=-100
    values=F.log_softmax(logits.float(),dim=-1).gather(-1,labels.clamp_min(0)[...,None]).squeeze(-1)
    return values.masked_fill(~valid,0).sum(-1)

def dpo_loss(policy_logps,reference_logps,beta=.1):
    if beta<=0:raise ValueError('DPO beta must be positive')
    if policy_logps.shape!=reference_logps.shape or policy_logps.numel()%2:raise ValueError('DPO requires interleaved chosen/rejected pairs')
    p,r=policy_logps.reshape(-1,2),reference_logps.detach().reshape(-1,2)
    return -F.logsigmoid(beta*((p[:,0]-p[:,1])-(r[:,0]-r[:,1])))

def group_advantages(rewards):
    if rewards.ndim!=2 or rewards.shape[1]<2:raise ValueError('RLVR requires at least two rollouts per prompt')
    centered=rewards-rewards.mean(-1,keepdim=True)
    return centered/rewards.std(-1,keepdim=True,unbiased=False).clamp_min(1e-6)

def clipped_rlvr_loss(logps,old_logps,reference_logps,advantages,mask,clip=.2,kl_beta=.01):
    """Clipped group-relative objective kernel; not a rollout/training runner."""
    if not 0<clip<1 or kl_beta<0:raise ValueError('Invalid RLVR objective settings')
    if logps.shape!=old_logps.shape or logps.shape!=reference_logps.shape or logps.shape!=mask.shape:raise ValueError('Rollout token tensors disagree')
    if advantages.shape!=logps.shape[:-1]:raise ValueError('One advantage per rollout is required')
    ratio=torch.exp(logps-old_logps.detach())
    objective=torch.minimum(ratio*advantages.detach()[...,None],ratio.clamp(1-clip,1+clip)*advantages.detach()[...,None])
    delta=reference_logps.detach()-logps
    kl=torch.exp(delta)-delta-1
    return ((-objective+kl_beta*kl)*mask).sum()/mask.sum().clamp_min(1)
