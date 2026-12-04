"""NEXT adaptation tests; no Ai2 weights, production training or quality claims."""
import copy,json,math
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from checkpoint import find_latest_checkpoint
from model import NEXTModel
from nextllm_v2 import bundles
from nextllm_v2.curriculum import compatible_config,load_parent
from nextllm_v2.olmo3_data import adapt,messages,numeric_reward,numeric_answer
from nextllm_v2.preference import PreferenceDataset,collate_preferences,response_logps,dpo_loss,group_advantages,clipped_rlvr_loss
from nextllm_v2.planning import read_json,file_sha,canonical_sha
from nextllm_v2.trainer import train
from test_v2 import tok,config,plan_fixture,assert_nested

def pair():
    prefix=[{'role':'user','content':'Kısa yanıt ver.'}]
    return {'chosen':copy.deepcopy(prefix)+[{'role':'assistant','content':'Kısa.'}], 'rejected':copy.deepcopy(prefix)+[{'role':'assistant','content':'Uzun ve gereksiz yanıt.'}]}

def test_adapters_keep_source_and_never_import_foreign_token_ids():
    row=adapt({'text':'Türkçe metin.','input_ids':[999999]},'pretrain')
    assert row['text']=='Türkçe metin.' and 'input_ids' not in row
    with pytest.raises(ValueError,match='removed'):adapt({'text':'[REMOVED]'},'pretrain')
    with pytest.raises(ValueError,match='identity'):messages([{'role':'user','content':'Who are you?'},{'role':'assistant','content':'I am Olmo.'}])


def test_tool_arguments_and_schemas_are_data_only_and_preserved():
    source=[{'role':'user','content':'Hesapla','functions':[{'name':'calc','parameters':{'type':'object'}}]},
            {'role':'assistant','content':None,'function_calls':[{'name':'calc','arguments':{'expression':'2+2'}}]},
            {'role':'function','content':'4','name':'calc'}, {'role':'tool','content':'ikinci sonuç','tool_call_id':'other'},
            {'role':'assistant','content':'Sonuç 4.'}]
    canonical=messages(source)
    assert [m['role'] for m in canonical]==['user','assistant','tool','assistant']
    assert json.loads(canonical[1]['content'])['function_calls'][0]['arguments']=={'expression':'2+2'}
    assert 'parameters' in canonical[0]['content'] and 'other' in canonical[2]['content']


def test_dpo_adapter_rejects_prefix_change_and_identical_answers():
    row=pair();adapt(row,'dpo')
    row['rejected'][0]['content']='Different input'
    with pytest.raises(ValueError,match='prefix'):adapt(row,'dpo')
    row=pair();row['rejected']=copy.deepcopy(row['chosen'])
    with pytest.raises(ValueError,match='identical'):adapt(row,'dpo')


def test_dpo_masks_all_prompt_turns_and_trains_only_final_response(tok):
    row=pair();earlier=[{'role':'user','content':'Önceki soru'},{'role':'assistant','content':'Önceki yanıt'}]
    row={k:earlier+v for k,v in row.items()}
    ds=PreferenceDataset([row],tok,4096);batch=collate_preferences([ds[0]],tok.pad_id)
    for i,key in enumerate(['chosen','rejected']):
        labels=batch[1][i];assert labels[labels!=-100].tolist()==tok.encode(row[key][-1]['content'])+[tok.eos_id]
    with pytest.raises(ValueError,match='exceeds'):PreferenceDataset([row],tok,2)


def test_dpo_formula_gradient_and_reference_is_frozen():
    policy=torch.tensor([-2.,-3.],requires_grad=True);reference=torch.tensor([-2.,-3.],requires_grad=True)
    loss=dpo_loss(policy,reference,.1).sum();assert float(loss.detach())==pytest.approx(math.log(2))
    loss.backward();assert policy.grad[0]<0 and policy.grad[1]>0 and reference.grad is None
    assert float(dpo_loss(torch.tensor([-1.,-4.]),reference,.1).detach())<float(loss.detach())


def test_response_scores_are_sums_over_labels_only():
    logits=torch.tensor([[[.1,.2,.3],[.4,.5,.6],[.7,.8,.9]]]);labels=torch.tensor([[-100,2,1]])
    expected=F.log_softmax(logits,dim=-1)[0,1,2]+F.log_softmax(logits,dim=-1)[0,2,1]
    torch.testing.assert_close(response_logps(logits,labels)[0],expected)

@pytest.mark.parametrize('answer,target,expected',[('Cevap: 0.5','1/2',1),('Answer: 41','42',0),(r'\boxed{42}','42',1),('#### 42','42',1),('I said 42 before.','42',0)])
def test_registered_numeric_reward(answer,target,expected):assert numeric_reward(answer,target)==expected


def test_code_and_unregistered_judgements_never_execute():
    assert numeric_answer('__import__("os").system("bad")') is None
    with pytest.raises(ValueError,match='Unsupported'):numeric_reward('yes','assert f() == 3')
    row=adapt({'prompt':'write code','ground_truth':['assert f() == 3'],'input_ids_prompt':[999]},'rlvr')
    assert row['verifier']=='unsupported' and 'input_ids_prompt' not in row


def test_group_relative_rlvr_objective_and_mask():
    rewards=torch.tensor([[0.,1.],[1.,1.]])
    advantages=group_advantages(rewards)
    torch.testing.assert_close(advantages,torch.tensor([[-1.,1.],[0.,0.]]))
    logps=torch.full((2,2,3),-1.,requires_grad=True);mask=torch.ones_like(logps);mask[:,:,-1]=0
    loss=clipped_rlvr_loss(logps,logps.detach(),logps.detach(),advantages,mask)
    loss.backward();assert torch.all(logps.grad[0,0,:2]>0) and torch.all(logps.grad[0,1,:2]<0)
    assert torch.all(logps.grad[:,:,-1]==0) and torch.isfinite(loss)


def test_context_extension_allows_only_explicit_length_change(tok):
    from dataclasses import asdict
    before=asdict(config(tok,max_seq_len=16));after={**before,'max_seq_len':32}
    assert not compatible_config(before,after)
    assert compatible_config(before,after,True)
    assert not compatible_config(before,{**after,'rope_theta':50000},True)
    assert not compatible_config(before,{**before,'max_seq_len':8},True)
    model=NEXTModel(type(config(tok))(**after));source=NEXTModel(type(config(tok))(**before))
    model.load_state_dict(source.state_dict(),strict=True)


def test_turkish_mix_uses_token_counts_and_never_repeats(tok):
    from scripts.blend_olmo3 import constrained_mix
    rows=[{'text':'Türkçe soru yanıt '*50,'language':'tr','group':'a'},
          {'text':'English answer','language':'en','group':'b'},
          {'text':'English long '*300,'language':'en','group':'c'}]
    selected,counts=constrained_mix(rows+rows,tok)
    assert counts['tr']/sum(counts.values())>=.8
    assert len({r['group'] for r in selected})==len(selected)
    no_tr,counts=constrained_mix(rows[1:],tok);assert not no_tr


def test_native_dpo_training_resumes_against_same_parent(tmp_path,tok):
    torch.set_num_threads(1)
    plan=plan_fixture(tmp_path,tok);model=NEXTModel(config(tok,max_seq_len=16))
    # Use a larger context for this test-only pair and keep parameters < 1M.
    cfg=read_json(plan['model_config']);cfg['max_seq_len']=128;Path(plan['model_config']).write_text(json.dumps(cfg));model=NEXTModel(type(config(tok))(**cfg))
    parent=tmp_path/'parent'/'checkpoint_e000001_b00000000_s000000000001_1.pt'
    parent_plan={'purpose':'qualification','phase':'sft','stage':'sft','keep_checkpoints':1}
    bundles.save(parent,model,tok,None,None,1,{'epoch':1,'complete':True},parent_plan,'parent-fixture')
    report={'phase':'assistant','split':'test','overall_passed':True,'checkpoint_sha256':file_sha(parent),'tokenizer_fingerprint':tok.fingerprint,'gates_sha256':canonical_sha(read_json('configs/v2/gates.json'))}
    evaluation=tmp_path/'parent-eval.json';evaluation.write_text(json.dumps(report))
    train_rows=tmp_path/'pairs.jsonl';train_rows.write_text(''.join(json.dumps(pair(),ensure_ascii=False)+'\n' for _ in range(3)))
    manifest={'tokenizer_fingerprint':tok.fingerprint,'train':{'file':str(train_rows),'sha256':file_sha(train_rows)},'val':{'file':str(train_rows),'sha256':file_sha(train_rows)}}
    Path(plan['data_manifest']).write_text(json.dumps(manifest))
    plan.update(phase='dpo',stage='dpo',parent_phase='sft',parent_stage='sft',parent_run=str(parent.parent),parent_evaluation=str(evaluation),sequence_length=128,epochs=2,micro_batch_size=1,gradient_accumulation=2,dpo_beta=.1)
    train(plan,qualification=True);full,_=bundles.read(find_latest_checkpoint(plan['output_dir']))
    plan['output_dir']=str(tmp_path/'resumed');train(plan,qualification=True,stop_after_steps=1);train(plan,qualification=True)
    saved,_=bundles.read(find_latest_checkpoint(plan['output_dir']))
    for key in ['model_state_dict','optimizer_state_dict','scheduler_state_dict','rng_state','step','progress']:assert_nested(full[key],saved[key])
    assert saved['progress']['complete'] and saved['extra_info']['runtime_versions']['parent_sha256']==file_sha(parent)
    assert file_sha(parent)==report['checkpoint_sha256']


def test_rlvr_flow_records_restricted_native_runner():
    flow=read_json('configs/olmo3/flow.json')
    assert [s['id'] for s in flow['stages']]==['pretrain','midtrain','longcontext','sft','dpo','rlvr']
    assert flow['stages'][-1]['training_runner']
    assert 'exact_numeric' in flow['stages'][-1]['scope']


def test_native_numeric_rlvr_training_and_resume(tmp_path,tok,monkeypatch):
    from nextllm_v2 import rlvr
    from test_v2 import plan_fixture
    torch.set_num_threads(1);plan=plan_fixture(tmp_path,tok)
    cfg=read_json(plan['model_config']);cfg.update(max_seq_len=128,dropout=0.);Path(plan['model_config']).write_text(json.dumps(cfg))
    model=NEXTModel(type(config(tok))(**cfg));parent=tmp_path/'parent'/'checkpoint_e000001_b00000000_s000000000001_1.pt'
    bundles.save(parent,model,tok,None,None,1,{'epoch':1,'complete':True},{'purpose':'qualification','phase':'dpo','stage':'dpo','keep_checkpoints':1},'test-only')
    report={'phase':'assistant','split':'test','overall_passed':True,'checkpoint_sha256':file_sha(parent),'tokenizer_fingerprint':tok.fingerprint,'gates_sha256':canonical_sha(read_json('configs/v2/gates.json'))}
    evaluation=tmp_path/'parent-eval.json';evaluation.write_text(json.dumps(report))
    rows=tmp_path/'rl.jsonl';row={'messages':[{'role':'user','content':'1+0?'}],'ground_truth':'1','verifier':'exact_numeric'}
    rows.write_text(''.join(json.dumps(row)+'\n' for _ in range(3)))
    manifest={'tokenizer_fingerprint':tok.fingerprint,'train':{'file':str(rows),'sha256':file_sha(rows)},'val':{'file':str(rows),'sha256':file_sha(rows)}}
    Path(plan['data_manifest']).write_text(json.dumps(manifest))
    plan.update(phase='rlvr',stage='rlvr',parent_phase='dpo',parent_stage='dpo',parent_run=str(parent.parent),parent_evaluation=str(evaluation),sequence_length=128,epochs=2,micro_batch_size=1,gradient_accumulation=2,max_new_tokens=4,rollouts_per_prompt=2,weight_decay=0.)
    # Controlled rollout fixture; the actual numeric verifier and gradient engine run.
    def sampler(model,prompts,*args,**kwargs):
        return [list(p)+tok.encode('1' if i%2 else '2')+[tok.eos_id] for i,p in enumerate(prompts)]
    monkeypatch.setattr(rlvr,'generate_batch',sampler)
    train(plan,qualification=True);full,_=bundles.read(find_latest_checkpoint(plan['output_dir']))
    plan['output_dir']=str(tmp_path/'resumed');train(plan,qualification=True,stop_after_steps=1);train(plan,qualification=True)
    saved,_=bundles.read(find_latest_checkpoint(plan['output_dir']))
    for key in ['model_state_dict','optimizer_state_dict','scheduler_state_dict','rng_state','step','progress']:assert_nested(full[key],saved[key])
    assert saved['progress']['rollout_metrics']['mean_reward']==.5 and saved['progress']['complete']
    assert saved['step']>0 and file_sha(parent)==report['checkpoint_sha256']


def test_rlvr_rejects_unknown_verifier_and_overlength_prompt(tok):
    from nextllm_v2.rlvr import VerifierDataset
    row={'messages':[{'role':'user','content':'soru'}],'ground_truth':'assert f()==1','verifier':'code'}
    with pytest.raises(ValueError,match='exact_numeric'):VerifierDataset([row],tok,128,8)
    row.update(ground_truth='1',verifier='exact_numeric')
    with pytest.raises(ValueError,match='exceed'):VerifierDataset([row],tok,2,8)


def test_midtraining_initializes_from_verified_base_without_optimizer_reuse(tmp_path,tok):
    plan=plan_fixture(tmp_path,tok);cfg=read_json(plan['model_config']);model=NEXTModel(type(config(tok))(**cfg))
    parent=tmp_path/'base'/'checkpoint_e000001_b00000000_s000000000001_1.pt'
    bundles.save(parent,model,tok,None,None,1,{'epoch':1,'complete':True},{'purpose':'qualification','phase':'pretrain','stage':'pretrain','keep_checkpoints':1},'test-fixture')
    evaluation=tmp_path/'base-eval.json';evaluation.write_text(json.dumps({'phase':'pretrain','split':'test','language_gate':{'passed':True},'checkpoint_sha256':file_sha(parent),'tokenizer_fingerprint':tok.fingerprint,'gates_sha256':canonical_sha(read_json('configs/v2/gates.json'))}))
    plan.update(stage='midtrain',parent_run=str(parent.parent),parent_stage='pretrain',parent_phase='pretrain',parent_evaluation=str(evaluation))
    train(plan,qualification=True,stop_after_steps=0)
    initialized,_=bundles.read(find_latest_checkpoint(plan['output_dir']))
    assert_nested(model.state_dict(),initialized['model_state_dict'])
    assert initialized['step']==0 and not initialized['optimizer_state_dict']['state']
    corrupted=read_json(evaluation);corrupted['checkpoint_sha256']='incorrect';evaluation.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError,match='Matching independent'):load_parent(plan,cfg,tok)


def test_new_curriculum_requires_measured_turkish_mix(monkeypatch,tmp_path):
    from nextllm_v2 import planning
    data=tmp_path/'manifest.json';data.write_text(json.dumps({'train':{'tokens':20000000000},'language_content_tokens':{'en':1000,'tr':1}}))
    plan=read_json('configs/olmo3/pretrain.json');plan['data_manifest']=str(data)
    monkeypatch.setattr(planning,'hardware',lambda:{'cuda':False,'free_disk_bytes':200*1024**3,'memory_bytes':64*1024**3,'available_memory_bytes':48*1024**3})
    assert 'TURKISH_FIRST_MIX_NOT_MET' in planning.preflight(plan)['issues']
    data.write_text(json.dumps({'audit_only':True,'train':{'tokens':20000000000},'language_content_tokens':{'tr':1000}}))
    assert 'AUDIT_PREVIEW_NOT_PRODUCTION_CORPUS' in planning.preflight(plan)['issues']

