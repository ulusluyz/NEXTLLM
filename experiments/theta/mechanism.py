"""Phase-controlled hidden-state recurrence using frozen existing block weights.
The theta_off ablation has constant read/write gates at the oscillation mean;
its associative operations and block passes are fully active, not dummy work.
"""
import math
from collections import Counter
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class ThetaConfig:
    layers: tuple = (1,2)
    cycles: int = 4
    association_strength: float = .15
    update_strength: float = .25
    temperature: float = .2
    phase_offset: float = 0.
    def __post_init__(self):
        if type(self.cycles) is not int or self.cycles<2:raise ValueError('At least two phase steps required')
        if not self.layers or len(set(self.layers))!=len(self.layers) or any(type(i) is not int or i<0 for i in self.layers):raise ValueError('Invalid layer selection')
        if not 0<=self.association_strength<=1 or not 0<=self.update_strength<=1 or not 0<self.temperature<=1:raise ValueError('Invalid strengths/temperature')
        if not math.isfinite(self.phase_offset):raise ValueError('Invalid phase')

class ThetaReprocessor(nn.Module):
    def __init__(self,config=ThetaConfig(),mode='theta_on'):
        super().__init__()
        if mode not in ['theta_on','theta_off']:raise ValueError('Unknown theta condition')
        self.config=config;self.mode=mode;self.signatures=Counter();self.last_trace=[]
    def reset_statistics(self):self.signatures.clear();self.last_trace=[]
    def selected(self,index):return index in self.config.layers
    def gates(self):
        amplitude=1. if self.mode=='theta_on' else 0.
        return [(.5+amplitude*.5*math.sin(self.config.phase_offset+2*math.pi*(i+.5)/self.config.cycles)) for i in range(self.config.cycles)]
    def forward(self,layer,x,*,layer_index,start_pos=0,attention_mask=None,position_ids=None):
        if self.training or layer.training:raise ValueError('THETA is inference-only; model and processor must be in eval mode')
        if not self.selected(layer_index):return x
        if start_pos!=0:raise ValueError('THETA reprocesses a complete prefix; cached offsets are unsupported')
        anchor=x;state=x;batch,length,hidden=x.shape
        valid=torch.ones((batch,length),dtype=torch.bool,device=x.device) if attention_mask is None else attention_mask.bool()
        if valid.shape!=(batch,length):raise ValueError('THETA requires a full-prefix padding mask')
        allowed=(torch.ones((length,length),dtype=torch.bool,device=x.device).tril()[None]
                 & valid[:,None,:] & valid[:,:,None])
        anchor_rms=anchor.float().square().mean(-1,keepdim=True).add(1e-8).sqrt()
        keys=F.normalize(anchor.float(),dim=-1,eps=1e-8)
        gates=self.gates();trace=[]
        for cycle,read in enumerate(gates):
            write=1.-read
            scores=torch.matmul(F.normalize(state.float(),dim=-1,eps=1e-8),keys.transpose(-1,-2))/self.config.temperature
            # All-masked padding queries get zero weights, not NaNs.
            scores=scores.masked_fill(~allowed,-1e9)
            weights=F.softmax(scores,dim=-1)*allowed
            weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
            retrieved=torch.matmul(weights,anchor.float()).to(state.dtype)
            a=self.config.association_strength*read
            proposal_input=(1.-a)*state+a*retrieved
            proposal=layer(proposal_input,start_pos=0,use_cache=False,attention_mask=attention_mask,position_ids=position_ids)
            b=self.config.update_strength*write
            mixed=(1.-b)*state+b*proposal
            rms=mixed.float().square().mean(-1,keepdim=True).add(1e-8).sqrt()
            state=(mixed.float()*anchor_rms/rms).to(x.dtype)
            self.signatures[('association',layer_index,batch,length,hidden)]+=1
            trace.append({'cycle':cycle,'read_gate':read,'write_gate':write})
        self.last_trace.append({'layer':layer_index,'gates':trace,'relative_hidden_change':float((state-anchor).float().norm()/anchor.float().norm().clamp_min(1e-8))})
        return state
