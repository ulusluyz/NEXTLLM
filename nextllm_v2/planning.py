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
def memory_status(proc_root=Path('/proc'), cgroup_root=Path('/sys/fs/cgroup'), sysconf=None):
    """Use physical RAM even without cgroups; apply tighter container limits.

    Unknown measurements remain unknown and production preflight fails closed.
    Available memory is separate from capacity so an occupied host cannot pass
    merely because its installed RAM is large.
    """
    sysconf = getattr(os,'sysconf',lambda key: -1) if sysconf is None else sysconf
    total = available = None
    try:
        fields = {}
        for line in (Path(proc_root)/'meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            fields[key] = int(value.strip().split()[0]) * 1024
        total = fields.get('MemTotal')
        available = fields.get('MemAvailable')
    except (OSError, ValueError, IndexError):
        pass
    try:
        page_size = sysconf('SC_PAGE_SIZE')
        if page_size > 0:
            if total is None:
                pages=sysconf('SC_PHYS_PAGES');total=page_size*pages if pages>0 else None
            if available is None:
                pages=sysconf('SC_AVPHYS_PAGES');available=page_size*pages if pages>=0 else None
    except (OSError, ValueError, AttributeError):
        pass
    total = total if total and total > 0 else None
    available = available if available is not None and available >= 0 else None
    limits = []
    remaining = []
    usage_unknown = False
    for limit_name, current_name in [('memory.max','memory.current'),
            ('memory/memory.limit_in_bytes','memory/memory.usage_in_bytes')]:
        try:
            value = (Path(cgroup_root)/limit_name).read_text().strip()
            limit = int(value) if value != 'max' else None
            if limit is None or not 0 <= limit < 2**60:continue
            limits.append(limit)
            try:
                used = int((Path(cgroup_root)/current_name).read_text().strip())
                remaining.append(max(0, limit-used))
            except (OSError, ValueError):
                usage_unknown = True
        except (OSError, ValueError):
            pass
    capacities = ([total] if total is not None else []) + limits
    free = ([available] if available is not None else []) + remaining
    return {'physical_memory_bytes':total,'physical_available_memory_bytes':available,
            'cgroup_memory_limit_bytes':min(limits) if limits else None,
            'memory_bytes':min(capacities) if capacities else None,
            'available_memory_bytes':min(free+capacities) if free and not usage_unknown else None}

def hardware():
    cpu_limit=Path('/sys/fs/cgroup/cpu.max')
    cpu=None
    try:
        quota,period=cpu_limit.read_text().split()
        cpu=None if quota=='max' else int(quota)/int(period)
    except (OSError,ValueError):pass
    return {'cuda':torch.cuda.is_available(),'gpus':torch.cuda.device_count(),'cpu_quota':cpu,
            **memory_status(),'free_disk_bytes':shutil.disk_usage(ROOT).free,
            'torch_version':str(torch.__version__)}
def preflight(plan):
    h=hardware();issues=[]
    if not h['cuda']:issues.append('GPU_NOT_AVAILABLE')
    elif not torch.cuda.is_bf16_supported():issues.append('BF16_NOT_SUPPORTED')
    elif torch.cuda.mem_get_info()[0]<plan['minimum_free_cuda_gib']*1024**3:issues.append('INSUFFICIENT_GPU_MEMORY')
    if h['free_disk_bytes']<plan['minimum_free_disk_gib']*1024**3:issues.append('INSUFFICIENT_CHECKPOINT_DISK')
    if h.get('memory_bytes') is None:issues.append('HOST_MEMORY_UNKNOWN')
    elif h['memory_bytes']<plan.get('minimum_host_memory_gib',32)*1024**3:issues.append('INSUFFICIENT_HOST_MEMORY')
    if h.get('available_memory_bytes') is None:issues.append('HOST_AVAILABLE_MEMORY_UNKNOWN')
    elif h['available_memory_bytes']<plan.get('minimum_available_host_memory_gib',plan.get('minimum_host_memory_gib',32))*1024**3:issues.append('INSUFFICIENT_AVAILABLE_HOST_MEMORY')
    for name in ['model_config','tokenizer','data_manifest']:
        if not (ROOT/plan[name]).is_file():issues.append('MISSING_'+name.upper())
    manifest=ROOT/plan['data_manifest']
    if manifest.is_file():
        data=read_json(manifest)
        if data.get('audit_only',False):issues.append('AUDIT_PREVIEW_NOT_PRODUCTION_CORPUS')
        if plan.get('minimum_turkish_token_fraction') is not None:
            language=data.get('language_content_tokens',{});total=sum(language.values())
            if not total:issues.append('LANGUAGE_MIX_UNMEASURED')
            elif (language.get('tr',0)/total<plan['minimum_turkish_token_fraction']-1e-9
                  or language.get('en',0)/total>plan.get('maximum_english_token_fraction',1)+1e-9):issues.append('TURKISH_FIRST_MIX_NOT_MET')
        if data.get('train',{}).get('records',0)<plan.get('minimum_train_records',0):issues.append('INSUFFICIENT_STAGE_RECORDS')
        if plan['phase']=='pretrain':
            unique=data.get('train',{}).get('tokens',0)
            if unique<plan['minimum_unique_train_tokens']:issues.append('INSUFFICIENT_UNIQUE_PRETRAIN_TOKENS')
            usable=max(0,(unique-1)//plan['sequence_length'])*plan['sequence_length']
            if usable*plan['max_data_passes']<plan['target_tokens']:issues.append('TOKEN_BUDGET_EXCEEDS_DATA_PASS_LIMIT')
        elif plan['phase']=='rlvr':
            if not data.get('ready_for_rlvr',False):issues.append('RLVR_DATA_NOT_QUALIFIED')
        elif plan['phase']=='dpo':
            if not data.get('ready_for_dpo',False):issues.append('DPO_DATA_NOT_QUALIFIED')
        elif not data.get('ready_for_general_assistant_sft',False):issues.append('ASSISTANT_DATA_SCOPE_INSUFFICIENT')
    if plan.get('parent_run'):
        parent=ROOT/plan['parent_evaluation']
        gate='overall_passed' if plan.get('parent_phase') in ['sft','dpo'] else None
        valid=parent.is_file() and (read_json(parent).get(gate,False) if gate else read_json(parent).get('language_gate',{}).get('passed',False))
        if not valid:issues.append('PARENT_EVALUATION_NOT_PASSED')
    return {'ready':not issues,'issues':issues,'hardware':h,'plan_name':plan['name'],
            'phase':plan['phase'],'parameter_count':parameter_count(read_json(ROOT/plan['model_config']))}
