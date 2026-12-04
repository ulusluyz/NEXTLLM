"""Actual module-call shape ledger + dense-equivalent matmul FLOP accounting.
This is not wall-clock equality or a claim about exact physical CPU instructions.
"""
import math
from collections import Counter
from torch import nn
from attention import CausalSelfAttention
from lm_head import LMHead
from rmsnorm import RMSNorm
from nextllm_v2.planning import canonical_sha

class BudgetMeter:
    def __init__(self,model):self.model=model;self.calls=Counter();self.flops=0;self.handles=[]
    def __enter__(self):
        for name,module in self.model.named_modules():
            if isinstance(module,(nn.Linear,LMHead,RMSNorm,nn.Embedding,CausalSelfAttention)):
                def hook(current,args,output,key=name):
                    shape=tuple(args[0].shape);self.calls[(current.__class__.__name__,key,shape)]+=1
                    if isinstance(current,(nn.Linear,LMHead)):
                        out_dim,in_dim=current.weight.shape
                        self.flops+=2*math.prod(shape[:-1])*in_dim*out_dim
                    elif isinstance(current,CausalSelfAttention):
                        b,t,h=shape;self.flops+=4*b*current.num_heads*t*t*current.head_dim
                self.handles.append(module.register_forward_hook(hook))
        return self
    def __exit__(self,*args):
        for handle in self.handles:handle.remove()
    def result(self,processor=None):
        calls=[[kind,name,list(shape),count] for (kind,name,shape),count in sorted(self.calls.items())]
        assoc=[];flops=self.flops
        if processor is not None:
            assoc=[[list(key),count] for key,count in sorted(processor.signatures.items())]
            for (kind,layer,b,t,h),count in processor.signatures.items():flops+=count*4*b*t*t*h
        return {'module_signature_sha256':canonical_sha(calls),'association_signature_sha256':canonical_sha(assoc),
          'module_calls':sum(self.calls.values()),'associative_cycles':sum(processor.signatures.values()) if processor else 0,
          'dense_equivalent_matmul_flops':flops,'scope':'learned linear/LM head, SDPA QK/AV and associative read matmuls; other elementwise operations have fixed identical shapes in both theta conditions'}
