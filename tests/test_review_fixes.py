"""Review regressions: norm decay, bare-metal memory and document-boundary loss."""
import copy,json,math
from pathlib import Path
import numpy as np
import pytest
import torch
from model import NEXTModel
from rmsnorm import RMSNorm
from optim import adamw_groups
from nextllm_v2 import planning,bundles
from nextllm_v2.data import PackedDataset
from nextllm_v2.evaluation import language_statistics
from nextllm_v2.trainer import train
from checkpoint import find_latest_checkpoint
from test_v2 import tok,config,plan_fixture,assert_nested


def test_norm_decay_exclusion_and_tied_parameter_deduplication(tok):
    model=NEXTModel(config(tok));groups=adamw_groups(model,.1)
    flat=[p for group in groups for p in group['params']]
    assert len(flat)==len({id(p) for p in model.parameters()})==len({id(p) for p in flat})
    assert sum(p is model.lm_head.weight for p in flat)==1
    normalizers=[module.weight for module in model.modules() if isinstance(module,RMSNorm)]
    exempt={id(p) for g in groups if g['weight_decay']==0 for p in g['params']}
    assert all(id(p) in exempt for p in normalizers)
    snapshots=[p.detach().clone() for p in normalizers]
    matrix=model.lm_head.weight.detach().clone()
    optimizer=torch.optim.AdamW(groups,lr=.01)
    for p in model.parameters():p.grad=torch.zeros_like(p)
    optimizer.step()
    for p,previous in zip(normalizers,snapshots):assert torch.equal(p,previous)
    torch.testing.assert_close(model.lm_head.weight,matrix*(1-.01*.1),atol=1e-9,rtol=1e-6)


def fake_memory(tmp_path,total=64,available=48,limit=None,used=0):
    proc=tmp_path/'proc';cg=tmp_path/'cg';proc.mkdir();cg.mkdir()
    if total is not None:(proc/'meminfo').write_text(f'MemTotal: {total*1024**2} kB\nMemAvailable: {available*1024**2} kB\n')
    if limit is not None:
        (cg/'memory.max').write_text(str(limit*1024**3) if type(limit) is int else limit)
        (cg/'memory.current').write_text(str(used*1024**3))
    return proc,cg

def unsupported_sysconf(key):raise ValueError('not available')

@pytest.mark.parametrize('limit',[None,'max'])
def test_physical_memory_is_checked_without_container_limit(tmp_path,limit):
    proc,cg=fake_memory(tmp_path,total=16,available=12,limit=limit)
    result=planning.memory_status(proc,cg,unsupported_sysconf)
    assert result['memory_bytes']==16*1024**3
    assert result['available_memory_bytes']==12*1024**3


def test_container_uses_tighter_capacity_and_remaining_memory(tmp_path):
    proc,cg=fake_memory(tmp_path,limit=8,used=3)
    result=planning.memory_status(proc,cg,unsupported_sysconf)
    assert result['physical_memory_bytes']==64*1024**3
    assert result['memory_bytes']==8*1024**3
    assert result['available_memory_bytes']==5*1024**3


def test_sysconf_fallback_and_unknown_memory(tmp_path):
    proc,cg=fake_memory(tmp_path,total=None)
    values={'SC_PAGE_SIZE':4096,'SC_PHYS_PAGES':48*1024**3//4096,'SC_AVPHYS_PAGES':24*1024**3//4096}
    result=planning.memory_status(proc,cg,values.__getitem__)
    assert result['memory_bytes']==48*1024**3 and result['available_memory_bytes']==24*1024**3
    unknown=planning.memory_status(proc,cg,unsupported_sysconf)
    assert unknown['memory_bytes'] is None and unknown['available_memory_bytes'] is None


def test_v1_cgroup_and_zero_available_memory(tmp_path):
    proc,cg=fake_memory(tmp_path,available=0)
    (cg/'memory').mkdir();(cg/'memory/memory.limit_in_bytes').write_text(str(12*1024**3))
    (cg/'memory/memory.usage_in_bytes').write_text(str(5*1024**3))
    result=planning.memory_status(proc,cg,unsupported_sysconf)
    assert result['memory_bytes']==12*1024**3 and result['available_memory_bytes']==0

@pytest.mark.parametrize('capacity,available,issue',[(None,None,'HOST_MEMORY_UNKNOWN'),(16,12,'INSUFFICIENT_HOST_MEMORY'),(64,12,'INSUFFICIENT_AVAILABLE_HOST_MEMORY')])
def test_preflight_fails_closed_for_missing_or_insufficient_ram(monkeypatch,capacity,available,issue):
    monkeypatch.setattr(planning,'hardware',lambda:{'cuda':False,'free_disk_bytes':200*1024**3,
      'memory_bytes':None if capacity is None else capacity*1024**3,
      'available_memory_bytes':None if available is None else available*1024**3})
    result=planning.preflight(planning.read_json('configs/v2/pretrain.json'))
    assert not result['ready'] and issue in result['issues']


def test_boundary_mask_keeps_eos_and_does_not_mutate_inputs(tmp_path):
    path=tmp_path/'stream.bin';np.array([2,5,3,2,6,3,2,7,3],dtype='<u4').tofile(path)
    ds=PackedDataset(path,3,bos_id=2,eos_id=3)
    x,y=ds[0];assert x.tolist()==[2,5,3] and y.tolist()==[5,3,-100]
    x,y=ds[1];assert x.tolist()==[2,6,3] and y.tolist()==[6,3,-100]
    ds=PackedDataset(path,2)
    assert sum(int((ds[i][1]==-100).sum()) for i in range(len(ds)))==2
    assert np.fromfile(path,dtype='<u4').tolist()==[2,5,3,2,6,3,2,7,3]


def test_ppl_denominator_ignores_boundary_targets(tmp_path):
    path=tmp_path/'stream.bin';np.array([2,5,3,2,6,3,2],dtype='<u4').tofile(path)
    ds=PackedDataset(path,3)
    class Oracle(torch.nn.Module):
        def forward(self,x):
            logits=torch.zeros((*x.shape,8))
            # A deliberately bad EOS->BOS prediction must not alter PPL.
            logits[...,0][x==3]=100
            return logits
    report=language_statistics(Oracle(),ds,'cpu',max_target_tokens=100)
    assert report['target_tokens']==4 and report['masked_boundary_targets']==2
    assert report['perplexity']==pytest.approx(8.,rel=1e-6)
    capped=language_statistics(Oracle(),ds,'cpu',max_target_tokens=3)
    assert capped['target_tokens']==3 and capped['perplexity']==pytest.approx(8.,rel=1e-6)


def test_masked_stream_resume_preserves_input_budget_and_valid_target_counts(tmp_path,tok):
    torch.set_num_threads(1)
    plan=plan_fixture(tmp_path,tok);path=tmp_path/'train.bin'
    np.array([tok.bos_id,7,tok.eos_id]*48+[tok.bos_id],dtype='<u4').tofile(path)
    manifest=planning.read_json(plan['data_manifest'])
    for split in ['train','val']:manifest[split]['sha256']=planning.file_sha(path)
    Path(plan['data_manifest']).write_text(json.dumps(manifest))
    plan.update(target_tokens=144,max_data_passes=1)
    train(plan,qualification=True);full,_=bundles.read(find_latest_checkpoint(plan['output_dir']))
    assert full['progress']['tokens_seen']==144 and full['progress']['loss_targets_seen']==96
    plan['output_dir']=str(tmp_path/'resume');train(plan,qualification=True,stop_after_steps=1);train(plan,qualification=True)
    resumed,_=bundles.read(find_latest_checkpoint(plan['output_dir']))
    for key in ['model_state_dict','optimizer_state_dict','scheduler_state_dict','rng_state','step','progress']:assert_nested(full[key],resumed[key])


def test_fully_masked_microbatch_never_updates_weights(tmp_path,tok):
    plan=plan_fixture(tmp_path,tok);path=tmp_path/'train.bin'
    np.array([tok.eos_id,tok.bos_id],dtype='<u4').tofile(path)
    manifest=planning.read_json(plan['data_manifest'])
    for split in ['train','val']:manifest[split].update(sha256=planning.file_sha(path),tokens=2)
    Path(plan['data_manifest']).write_text(json.dumps(manifest))
    plan.update(sequence_length=1,micro_batch_size=1,gradient_accumulation=1,target_tokens=1,max_data_passes=1)
    train(plan,qualification=True)
    saved,_=bundles.read(find_latest_checkpoint(plan['output_dir']))
    assert saved['step']==0 and saved['progress']['complete'] and saved['progress']['loss_targets_seen']==0
    assert not saved['optimizer_state_dict']['state']


def test_unknown_container_usage_cannot_report_full_limit_as_free(tmp_path):
    proc,cg=fake_memory(tmp_path,limit=8,used=1);(cg/'memory.current').unlink()
    result=planning.memory_status(proc,cg,unsupported_sysconf)
    assert result['memory_bytes']==8*1024**3 and result['available_memory_bytes'] is None


def test_old_optimizer_layout_is_rejected_without_changing_weights(tok,tmp_path):
    from checkpoint import save_checkpoint,load_checkpoint
    model=NEXTModel(config(tok));path=tmp_path/'legacy.pt'
    save_checkpoint(path,model,torch.optim.AdamW(model.parameters()))
    checksum=planning.file_sha(path)
    target=NEXTModel(config(tok));before=copy.deepcopy(target.state_dict())
    optimizer=torch.optim.AdamW(adamw_groups(target,.1))
    with pytest.raises(ValueError,match='Optimizer grouping changed'):
        load_checkpoint(path,target,optimizer)
    assert_nested(before,target.state_dict());assert planning.file_sha(path)==checksum
