"""Export an inference-only ONNX graph; preserve original trained checkpoint.
Complex RoPE is lowered to the mathematically equivalent real cos/sin operations
in an export copy only. Equivalence is explicitly checked before writing.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import os
os.chdir(Path(__file__).resolve().parents[1])
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from checkpoint import find_latest_checkpoint,read_checkpoint
from config import ModelConfig
from model import NEXTModel

class RealRoPE(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.register_buffer('cos',original.freqs_cis.real.clone())
        self.register_buffer('sin',original.freqs_cis.imag.clone())
    def forward(self,x,start_pos=0):
        cos=self.cos[start_pos:start_pos+x.shape[1]][None,:,None,:]
        sin=self.sin[start_pos:start_pos+x.shape[1]][None,:,None,:]
        even=x[...,0::2].float();odd=x[...,1::2].float()
        return torch.stack((even*cos-odd*sin,even*sin+odd*cos),dim=-1).flatten(-2).type_as(x)

class InferenceOnly(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,input_ids):
        return self.model(input_ids,start_pos=0,kv_cache=None,use_cache=False)

torch.set_num_threads(2)
torch.manual_seed(42)
path=Path(find_latest_checkpoint('checkpoints/drive-v3'))
c=read_checkpoint(path)
model=NEXTModel(ModelConfig(**c['config'])).eval()
model.load_state_dict(c['model_state_dict'],strict=True)
export=copy.deepcopy(model)
real=RealRoPE(export.rope)
export.rope=real
for layer in export.layers: layer.attention.rope=real
checks=[]
for length in [1,7,32,128,256]:
    x=torch.randint(0,model.config.vocab_size,(1,length))
    with torch.no_grad(): ref=model(x);out=export(x)
    error=float((ref-out).abs().max())
    assert torch.allclose(ref,out,atol=2e-5,rtol=2e-5),error
    checks.append({'length':length,'real_rope_max_abs_error':error})
output=Path('diagnostics/netron/NEXTLLM-drive-v3.onnx')
x=torch.randint(0,model.config.vocab_size,(1,32))
torch.onnx.export(InferenceOnly(export),(x,),str(output),input_names=['input_ids'],output_names=['logits'],
                  dynamic_axes={'input_ids':{0:'batch',1:'sequence'},'logits':{0:'batch',1:'sequence'}},
                  opset_version=18,dynamo=False)
graph=onnx.load(str(output))
onnx.helper.set_model_props(graph,{'model':'NEXTLLM tiny / MELA','checkpoint_step':str(c['step']),
    'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
    'parameter_count':str(sum(p.numel() for p in model.parameters())),
    'scope':'eval forward, no KV cache; real-valued equivalent RoPE for ONNX only',
    'config':json.dumps(c['config'])})
onnx.checker.check_model(graph,full_check=True)
onnx.save(graph,str(output))
opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
session=ort.InferenceSession(str(output),sess_options=opts,providers=['CPUExecutionProvider'])
for check in checks:
    x=torch.randint(0,model.config.vocab_size,(1,check['length']))
    with torch.no_grad(): ref=model(x).numpy()
    result=session.run(['logits'],{'input_ids':x.numpy()})[0]
    error=float(np.max(np.abs(result-ref)))
    assert np.allclose(result,ref,atol=5e-5,rtol=5e-5),error
    check['onnx_max_abs_error']=error
    check['argmax_agreement']=float(np.mean(result.argmax(-1)==ref.argmax(-1)))
report={'source_checkpoint':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'onnx':str(output),'opset':18,'nodes':len(graph.graph.node),'initializers':len(graph.graph.initializer),
        'config':c['config'],'parameters':sum(p.numel() for p in model.parameters()),
        'equivalence_checks':checks,'limitation':'ONNX is an inference-only export copy; complex RoPE lowered to real operations. Original PyTorch model/checkpoint unchanged.'}
Path('diagnostics/netron/export-checks.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
