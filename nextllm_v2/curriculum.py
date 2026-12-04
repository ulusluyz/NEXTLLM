"""Verified stage transitions for the NEXT adaptation of the Olmo 3 curriculum."""
from checkpoint import find_latest_checkpoint
from . import bundles
from .planning import read_json,file_sha,canonical_sha

def compatible_config(parent,current,allow_context_extension=False):
    if parent==current:return True
    if not allow_context_extension:return False
    old,new=dict(parent),dict(current)
    before,after=old.pop('max_seq_len'),new.pop('max_seq_len')
    return old==new and after>before

def load_parent(plan,config,tokenizer):
    path=find_latest_checkpoint(plan['parent_run'])
    if path is None:raise ValueError('Missing completed parent-stage checkpoint')
    saved,tok=bundles.read(path);info=saved['extra_info']
    expected=plan.get('parent_phase','pretrain')
    if info['phase']!=expected or not saved['progress'].get('complete'):raise ValueError('Parent stage is incomplete or has the wrong phase')
    if plan.get('purpose')=='production' and info['model_plan'].get('purpose')!='production':raise ValueError('Qualification weights cannot initialize a production stage')
    if plan.get('parent_stage') and info['model_plan'].get('stage','pretrain')!=plan['parent_stage']:raise ValueError('Parent curriculum stage mismatch')
    if not compatible_config(saved['config'],config,plan.get('allow_context_extension',False)) or tok.fingerprint!=tokenizer.fingerprint:
        raise ValueError('Parent architecture/tokenizer mismatch')
    evaluation=read_json(plan['parent_evaluation']);sha=file_sha(path)
    evaluation_phase='pretrain' if expected=='pretrain' else 'assistant'
    passed=evaluation.get('language_gate',{}).get('passed') if expected=='pretrain' else evaluation.get('overall_passed')
    if (not passed or evaluation.get('checkpoint_sha256')!=sha or evaluation.get('tokenizer_fingerprint')!=tok.fingerprint
        or evaluation.get('phase')!=evaluation_phase or evaluation.get('split')!='test'
        or evaluation.get('gates_sha256')!=canonical_sha(read_json('configs/v2/gates.json'))):
        raise ValueError('Matching independent parent evaluation required before stage transition')
    return path,saved
