import hashlib,json,os,shutil
from pathlib import Path
import torch
from config import ModelConfig
from model import NEXTModel

ROOT=Path(__file__).resolve().parents[1]
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def canonical_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def parameter_count(config):
    with torch.device('meta'):model=NEXTModel(ModelConfig(**config))
    return sum(p.numel() for p in model.parameters())
def hardware():
    cpu_limit=Path('/sys/fs/cgroup/cpu.max');mem=Path('/sys/fs/cgroup/memory.max')
    cpu=None
    if cpu_limit.exists():
        quota,period=cpu_limit.read_text().split()
        cpu=None if quota=='max' else int(quota)/int(period)
    memory=None
    if mem.exists() and mem.read_text().strip()!='max':memory=int(mem.read_text())
    return {'cuda':torch.cuda.is_available(),'gpus':torch.cuda.device_count(),'cpu_quota':cpu,
            'memory_bytes':memory,'free_disk_bytes':shutil.disk_usage(ROOT).free,
            'torch_version':str(torch.__version__)}
def preflight(plan):
    h=hardware();issues=[]
    if not h['cuda']:issues.append('GPU_NOT_AVAILABLE')
    elif not torch.cuda.is_bf16_supported():issues.append('BF16_NOT_SUPPORTED')
    elif torch.cuda.mem_get_info()[0]<plan['minimum_free_cuda_gib']*1024**3:issues.append('INSUFFICIENT_GPU_MEMORY')
    if h['free_disk_bytes']<plan['minimum_free_disk_gib']*1024**3:issues.append('INSUFFICIENT_CHECKPOINT_DISK')
    if h.get('memory_bytes') is not None and h['memory_bytes']<plan.get('minimum_host_memory_gib',32)*1024**3:issues.append('INSUFFICIENT_HOST_MEMORY')
    for name in ['model_config','tokenizer','data_manifest']:
        if not (ROOT/plan[name]).is_file():issues.append('MISSING_'+name.upper())
    manifest=ROOT/plan['data_manifest']
    if manifest.is_file():
        data=read_json(manifest)
        if plan['phase']=='pretrain':
            unique=data.get('train',{}).get('tokens',0)
            if unique<plan['minimum_unique_train_tokens']:issues.append('INSUFFICIENT_UNIQUE_PRETRAIN_TOKENS')
            usable=max(0,(unique-1)//plan['sequence_length'])*plan['sequence_length']
            if usable*plan['max_data_passes']<plan['target_tokens']:issues.append('TOKEN_BUDGET_EXCEEDS_DATA_PASS_LIMIT')
        elif not data.get('ready_for_general_assistant_sft',False):issues.append('ASSISTANT_DATA_SCOPE_INSUFFICIENT')
    if plan['phase']=='sft':
        parent=ROOT/plan['parent_evaluation']
        if not parent.is_file() or not read_json(parent).get('language_gate',{}).get('passed',False):issues.append('PRETRAIN_LANGUAGE_GATE_NOT_PASSED')
    return {'ready':not issues,'issues':issues,'hardware':h,'plan_name':plan['name'],
            'phase':plan['phase'],'parameter_count':parameter_count(read_json(ROOT/plan['model_config']))}
