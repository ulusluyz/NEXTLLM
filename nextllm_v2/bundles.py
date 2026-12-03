"""Durable V2 bundles using the existing atomic/checksummed storage primitive."""
from pathlib import Path
from checkpoint import save_checkpoint,read_checkpoint,load_checkpoint,prune_checkpoints
from .tokenization import TurkishTokenizer
from .planning import canonical_sha

def save(path,model,tokenizer,optimizer,scheduler,step,progress,plan,data_fingerprint,scaler=None,runtime_versions=None):
    info={'runtime_versions':runtime_versions,'runtime':'nextllm-v2','phase':plan['phase'],'model_plan':plan,
          'plan_sha256':canonical_sha(plan),'data_fingerprint':data_fingerprint,
          'tokenizer_v2':tokenizer.to_dict(),'tokenizer_fingerprint':tokenizer.fingerprint}
    save_checkpoint(path,model,optimizer,scheduler,step=step,epoch=progress['epoch'],
                    progress=progress,extra_info=info,scaler=scaler)
    prune_checkpoints(Path(path).parent,plan['keep_checkpoints'],path)

def read(path,device='cpu'):
    return validate(read_checkpoint(path,device))

def validate(c):
    """Validate an already loaded bundle without allocating a second copy."""
    info=c.get('extra_info',{})
    if info.get('runtime')!='nextllm-v2':raise ValueError('A V1 checkpoint is not a V2 model')
    t=TurkishTokenizer.from_dict(info['tokenizer_v2'])
    if t.fingerprint!=info['tokenizer_fingerprint']:raise ValueError('Tokenizer fingerprint mismatch')
    if c['config']['vocab_size']!=t.vocab_size:raise ValueError('Vocabulary/config mismatch')
    if canonical_sha(info['model_plan'])!=info['plan_sha256']:raise ValueError('Run plan is not intact')
    return c,t
