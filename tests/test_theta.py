"""THETA mathematical invariants; actual model tests use trained checkpoint only."""
from pathlib import Path
import math
import pytest
import torch
from checkpoint import find_latest_checkpoint,read_checkpoint
from experiments.theta.loading import load_frozen_checkpoint
from experiments.theta.mechanism import ThetaConfig,ThetaReprocessor
from experiments.theta.verification import verify,oracle
from experiments.theta.budget import BudgetMeter

@pytest.fixture
def trained():
    directory=Path('checkpoints/hf-native-sft')
    if not directory.exists():pytest.skip('Real trained checkpoint unavailable; random substitute prohibited')
    path=find_latest_checkpoint(directory)
    if path is None:pytest.skip('Real trained checkpoint unavailable; random substitute prohibited')
    model,tok,metadata=load_frozen_checkpoint(path)
    return model,tok,path


def test_phase_gates_have_same_mean_with_different_dynamics():
    on=ThetaReprocessor(ThetaConfig(), 'theta_on').gates();off=ThetaReprocessor(ThetaConfig(),'theta_off').gates()
    assert on!=off and sum(on)/len(on)==pytest.approx(.5) and off==[.5]*4
    assert all(0<=v<=1 for v in on)


def test_no_random_fallback(tmp_path):
    with pytest.raises(FileNotFoundError,match='random fallback'):load_frozen_checkpoint(tmp_path/'missing.pt')


def test_meta_loader_exactly_matches_every_trained_weight(trained):
    model,tok,path=trained;saved=read_checkpoint(path)
    assert all(torch.equal(value,saved['model_state_dict'][key]) for key,value in model.state_dict().items())
    assert not any(p.requires_grad for p in model.parameters())
    assert not any(p.is_meta for p in model.parameters())


@torch.inference_mode()
def test_default_forward_is_original_single_pass(trained):
    model,tok,path=trained;x=torch.tensor([[tok.bos_id]+tok.encode('Kullanıcı: Merhaba Asistan:')])
    expected=model.tok_embeddings(x)
    for block in model.layers:expected=block(expected)
    expected=model.lm_head(model.norm(expected))
    torch.testing.assert_close(model(x),expected,atol=0,rtol=0)


@torch.inference_mode()
def test_theta_is_causal_and_keeps_original_weights(trained):
    model,tok,path=trained;before={k:v.clone() for k,v in model.state_dict().items()}
    model.activation_reprocessor=ThetaReprocessor().eval()
    first=torch.tensor([[2,10,20,30,40,50]]);changed=first.clone();changed[0,-2:]=torch.tensor([60,70])
    a=model(first);b=model(changed)
    torch.testing.assert_close(a[:,:4],b[:,:4],atol=1e-6,rtol=1e-5)
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert list(model.activation_reprocessor.parameters())==[]
    assert torch.isfinite(a).all()


@torch.inference_mode()
def test_phase_change_modifies_activations_with_identical_compute(trained):
    model,tok,path=trained;x=torch.tensor([[2]+tok.encode('Kullanıcı: Bir hipotez yaz. Asistan:')])
    results=[];budgets=[]
    for mode in ['theta_off','theta_on']:
        processor=ThetaReprocessor(mode=mode).eval();model.activation_reprocessor=processor
        with BudgetMeter(model) as budget:results.append(model(x).clone())
        budgets.append(budget.result(processor))
    assert not torch.equal(*results)
    assert budgets[0]==budgets[1]
    assert budgets[0]['associative_cycles']==8


def test_theta_refuses_stale_single_pass_cache(trained):
    model,tok,path=trained;model.activation_reprocessor=ThetaReprocessor().eval()
    with pytest.raises(ValueError,match='without KV cache'):model(torch.tensor([[2,10]]),use_cache=True)


def test_independent_verifier_does_not_reward_keyword_coincidences():
    task={'kind':'physics_hypothesis','law':'inverse','factor':'2','subject_aliases':['akım']}
    assert verify(task,'Akım azalır.')['supported']
    assert verify(task,'Akım artar.')['status']=='contradicted_by_law'
    assert not verify(task,'Mehmet akım azalır belki artar')['supported']
    assert not verify(task,'azalır')['supported']
    assert verify(task,'')['status']=='no_hypothesis'


def test_graph_verifier_recomputes_transitive_consequence():
    task={'kind':'symbolic_composition','greater_edges':[['A','B'],['B','C']],'query':['A','C']}
    assert oracle(task)['relation']=='A>C'
    assert verify(task,'A>C')['supported'] and not verify(task,'A<C')['supported']
    assert not verify(task,'A>C veya C>A olabilir')['supported']


@torch.inference_mode()
def test_oracle_labels_do_not_enter_model_inputs(trained):
    from experiments.theta.run import generate
    from dataclasses import asdict
    model,tok,path=trained
    protocol={'theta':asdict(ThetaConfig()),'max_new_tokens':2,'top_k':40,'top_p':.9}
    task={'id':'no_label_leak','kind':'physics_hypothesis','prompt':'Kullanıcı: Basınç? Asistan:','law':'direct','factor':'2','subject_aliases':['basınç']}
    decoding={'id':'greedy','seed':0,'temperature':0.}
    first=generate(model,tok,task,'theta_on',decoding,protocol)
    altered={**task,'law':'inverse','factor':'9','subject_aliases':['tamamen farklı hedef']}
    second=generate(model,tok,altered,'theta_on',decoding,protocol)
    assert first['generated_ids']==second['generated_ids']
    assert first['first_logits']==second['first_logits'] and first['prompt_sha256']==second['prompt_sha256']
