"""Construct on meta, then assign EVERY learned tensor from a real checkpoint."""
from pathlib import Path
import torch
from checkpoint import read_checkpoint
from config import ModelConfig
from model import NEXTModel
from rope import RoPE
from tokenizer import Tokenizer
from nextllm_v2.planning import file_sha

def load_frozen_checkpoint(path):
    path=Path(path)
    if not path.is_file():raise FileNotFoundError('A trained checkpoint is required; random fallback is prohibited')
    saved=read_checkpoint(path,'cpu')
    if saved.get('step',0)<=0:raise ValueError('Checkpoint has no completed training steps')
    config=ModelConfig(**saved['config'])
    # Meta initialization allocates no learned values. Real parameters are never
    # randomly initialized; missing keys are fatal, not filled in.
    with torch.device('meta'):model=NEXTModel(config)
    model.load_state_dict(saved['model_state_dict'],strict=True,assign=True)
    if config.tie_embeddings:
        if not torch.equal(saved['model_state_dict']['lm_head.weight'],saved['model_state_dict']['tok_embeddings.embedding.weight']):raise ValueError('Invalid tied checkpoint')
        model.lm_head.weight=model.tok_embeddings.embedding.weight
    # RoPE is a deterministic, nonlearned, nonpersistent buffer absent from state.
    rope=RoPE(config.head_dim,config.max_seq_len,config.rope_theta)
    model.rope=rope
    for block in model.layers:block.attention.rope=rope
    model.eval().requires_grad_(False)
    if any(value.is_meta for value in list(model.parameters())+list(model.buffers())):raise ValueError('Unmaterialized checkpoint tensor')
    for name,tensor in model.state_dict().items():
        if not torch.equal(tensor,saved['model_state_dict'][name]):raise ValueError('Loaded weights differ from checkpoint')
    if saved.get('tokenizer') is None:raise ValueError('This experiment requires the historical trained model tokenizer')
    tokenizer=Tokenizer.from_dict(saved['tokenizer'])
    return model,tokenizer,{'path':str(path),'sha256':file_sha(path),'step':saved['step'],
      'parameters':sum(p.numel() for p in model.parameters()),'config':saved['config'],
      'loading':'meta skeleton + strict assign of every checkpoint tensor; no random-weight fallback'}
