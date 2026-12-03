"""Padding, batched KV generation and beam ranking against independent references."""
import itertools,math
from types import SimpleNamespace
import pytest
import torch
from config import ModelConfig
from model import NEXTModel
from inference import generate_tokens,generate_batch,beam_search

def small_model(context=16):
    torch.manual_seed(571)
    return NEXTModel(ModelConfig(vocab_size=24,hidden_size=32,num_layers=2,
        num_attention_heads=4,num_kv_heads=2,intermediate_size=48,
        max_seq_len=context,dropout=0.,tie_embeddings=False)).eval()

@pytest.mark.parametrize('left',[False,True])
def test_padding_logits_and_masked_token_invariance(left):
    model=small_model();a=[3,4,5];b=[6,7,8,9,10]
    padded=([0,0]+a) if left else (a+[0,0]);valid=([0,0,1,1,1] if left else [1,1,1,0,0])
    x=torch.tensor([padded,b]);mask=torch.tensor([valid,[1]*5])
    with torch.no_grad():
        expected=model(torch.tensor([a]));actual=model(x,attention_mask=mask)
        indices=mask[0].bool();torch.testing.assert_close(actual[0,indices],expected[0],atol=1e-6,rtol=1e-5)
        changed=x.clone();changed[0,~indices]=23
        other=model(changed,attention_mask=mask)
        torch.testing.assert_close(actual[0,indices],other[0,indices],atol=0,rtol=0)
        torch.testing.assert_close(actual[1],model(torch.tensor([b]))[0],atol=1e-6,rtol=1e-5)

@pytest.mark.parametrize('prefix',[[0,0,3,4],[3,4,0,0]])
def test_padding_cache_chunk_uses_logical_positions(prefix):
    model=small_model();mask=torch.tensor([[v!=0 for v in prefix]])
    with torch.no_grad():
        _,cache=model(torch.tensor([prefix]),attention_mask=mask,use_cache=True)
        full_mask=torch.cat([mask,torch.ones(1,2,dtype=torch.bool)],dim=1)
        cached,_=model(torch.tensor([[5,6]]),kv_cache=cache,use_cache=True,attention_mask=full_mask)
        reference=model(torch.tensor([[3,4,5,6]]))
    torch.testing.assert_close(cached,reference[:,-2:],atol=1e-6,rtol=1e-5)

@pytest.mark.parametrize('mask',[[[1,1]],[[1,.5,1]],[[1,-1,1]]])
def test_invalid_padding_masks_fail(mask):
    with pytest.raises(ValueError,match='attention_mask'):small_model()(torch.tensor([[3,4,5]]),attention_mask=torch.tensor(mask))

def test_all_padding_rows_are_finite_and_do_not_contaminate_batch():
    model=small_model();x=torch.tensor([[0,0,0],[3,4,5]]);mask=torch.tensor([[0,0,0],[1,1,1]])
    logits=model(x,attention_mask=mask);assert bool(torch.isfinite(logits).all())
    torch.testing.assert_close(logits[1],model(x[1:])[0],atol=1e-6,rtol=1e-5)

@pytest.mark.parametrize('cache',[False,True])
def test_ragged_batch_matches_individual_with_rollover(cache):
    model=small_model(context=7);prompts=[[3],[4,5,6],[7,8,9,10,11,12,13,14]]
    actual=generate_batch(model,prompts,12,temperature=0.,pad_id=0,use_cache=cache)
    expected=[generate_tokens(model,p,12,temperature=0.,use_cache=cache) for p in prompts]
    assert actual==expected

@pytest.mark.parametrize('cache',[False,True])
def test_batch_per_row_eos_is_not_appended_repeatedly(cache):
    model=small_model();prompts=[[3,4],[7,8,9]]
    first=generate_tokens(model,prompts[0],1,temperature=0.)[-1]
    actual=generate_batch(model,prompts,8,temperature=0.,eos_id=first,pad_id=0,use_cache=cache)
    expected=[generate_tokens(model,p,8,temperature=0.,eos_id=first,use_cache=cache) for p in prompts]
    assert actual==expected
    assert len(actual[0])==3
    assert len(actual[1])>len(prompts[1])+1


def test_batched_sampling_zero_budget_and_validation():
    model=small_model()
    assert generate_batch(model,[[3],[4,5]],0,pad_id=0)==[[3],[4,5]]
    torch.manual_seed(42)
    output=generate_batch(model,[[3],[4,5]],3,temperature=.8,top_k=4,top_p=.8,pad_id=0)
    assert [len(row) for row in output]==[4,5]
    for kwargs in [{'prompts':[]},{'prompts':[[]]},{'prompts':[[999]]},{'prompts':[[3]],'pad_id':-1},{'prompts':[[3]],'temperature':float('nan')}]:
        with pytest.raises(ValueError):generate_batch(model,**kwargs)


def test_beam_cache_parent_reordering_and_context_rollover():
    model=small_model(context=7);prompt=[3,4,5]
    for penalty in [0.,1.,2.]:
        a=beam_search(model,prompt,10,4,penalty,eos_id=2,use_cache=True)
        b=beam_search(model,prompt,10,4,penalty,eos_id=2,use_cache=False)
        assert a==b
    assert beam_search(model,prompt,6,1,eos_id=2)==generate_tokens(model,prompt,6,temperature=0.,eos_id=2)
    assert generate_tokens(model,prompt,6,num_beams=3)==beam_search(model,prompt,6,3)
    assert generate_batch(model,[prompt,[7,8]],6,num_beams=3,pad_id=0)==[beam_search(model,p,6,3) for p in [prompt,[7,8]]]

class TransitionModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.anchor=torch.nn.Parameter(torch.zeros(1))
        self.config=SimpleNamespace(vocab_size=4,max_seq_len=8)
        self.probs=torch.tensor([[0.,.55,.45,0.],[0.,.45,.45,.1],[0.,.005,.005,.99],[0.,0.,0.,1.]])
    def forward(self,x,**kwargs):return self.probs[x].log()

def exhaustive(model,prompt,budget,penalty):
    live=[(list(prompt),0.)];finished=[]
    for step in range(budget):
        next_live=[]
        for row,score in live:
            for token,p in enumerate(model.probs[row[-1]].tolist()):
                if p==0:continue
                item=(row+[token],score+math.log(p))
                if token==3:finished.append(item)
                else:next_live.append(item)
        live=next_live
    return max(finished+live,key=lambda r:r[1]/(len(r[0])-len(prompt))**penalty)[0]

@pytest.mark.parametrize('penalty',[0.,1.,2.])
def test_beam_matches_exhaustive_probability_reference(penalty):
    model=TransitionModel()
    assert beam_search(model,[0],3,16,penalty,eos_id=3,use_cache=False)==exhaustive(model,[0],3,penalty)
    assert beam_search(model,[0],2,4,0.,eos_id=3,use_cache=False)==[0,2,3]
    assert generate_tokens(model,[0],2,temperature=0.,use_cache=False)==[0,1,1]

@pytest.mark.parametrize('kwargs',[{'num_beams':0},{'num_beams':1.5},{'length_penalty':-1},{'length_penalty':float('nan')}])
def test_beam_rejects_invalid_search_configuration(kwargs):
    with pytest.raises(ValueError):beam_search(small_model(),[3],**kwargs)


def test_padding_gradient_checkpointing_preserves_forward_and_gradients():
    import copy
    torch.manual_seed(42);a=small_model().train();b=copy.deepcopy(a);b.gradient_checkpointing=True
    x=torch.tensor([[0,0,3,4],[5,6,7,8]]);mask=x.ne(0)
    la=a(x,attention_mask=mask);lb=b(x,attention_mask=mask)
    la[mask].square().mean().backward();lb[mask].square().mean().backward()
    torch.testing.assert_close(la,lb,atol=0,rtol=0)
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)

@pytest.mark.parametrize('v2',[False,True])
def test_generation_cli_batch_and_beam_supports_checkpoint_formats(tmp_path,v2):
    import json,subprocess,sys
    from dataclasses import asdict
    from checkpoint import save_checkpoint
    from tokenizer import Tokenizer
    from nextllm_v2.tokenization import TurkishTokenizer
    from nextllm_v2 import bundles
    tok=TurkishTokenizer.train(['Türkçe kısa soru yanıt']*4,300) if v2 else Tokenizer()
    model=NEXTModel(ModelConfig(vocab_size=tok.vocab_size,hidden_size=16,num_layers=1,
        num_attention_heads=2,num_kv_heads=1,intermediate_size=32,max_seq_len=64,dropout=0.))
    checkpoint=tmp_path/'checkpoint_test.pt'
    if v2:
        plan={'purpose':'qualification','phase':'pretrain','keep_checkpoints':1}
        bundles.save(checkpoint,model,tok,None,None,0,{'epoch':0,'complete':False},plan,'fixture-only')
    else:save_checkpoint(checkpoint,model,tokenizer=tok)
    prompts=tmp_path/'prompts.json';prompts.write_text(json.dumps(['Merhaba','Kısa soru']))
    result=subprocess.run([sys.executable,'generate.py','--checkpoint',str(checkpoint),
        '--prompts_file',str(prompts),'--max_new_tokens','2','--num_beams','2'],
        capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    records=json.loads(result.stdout.strip().splitlines()[-1]);assert [r['prompt'] for r in records]==['Merhaba','Kısa soru']
    assert all(isinstance(r['continuation'],str) for r in records)


def test_beam_eos_stops_once_future_candidates_cannot_win():
    class CountingModel(TransitionModel):
        def __init__(self):super().__init__();self.calls=0
        def forward(self,x,**kwargs):self.calls+=1;return super().forward(x,**kwargs)
    model=CountingModel()
    assert beam_search(model,[0],50,4,0.,eos_id=3,use_cache=False)==[0,2,3]
    assert model.calls==2

@pytest.mark.parametrize('left',[False,True])
def test_padded_training_gradients_match_unpadded_reference(left):
    import copy
    import torch.nn.functional as F
    a=small_model().train();b=copy.deepcopy(a)
    short=[3,4];long=[5,6,7,8]
    x=torch.tensor([([0,0]+short if left else short+[0,0]),long])
    targets=torch.tensor([([-100,-100,4,9] if left else [4,9,-100,-100]),[6,7,8,9]])
    loss=F.cross_entropy(a(x,attention_mask=x.ne(0)).reshape(-1,24),targets.reshape(-1),ignore_index=-100,reduction='sum')/6
    loss.backward()
    expected=(F.cross_entropy(b(torch.tensor([short])).reshape(-1,24),torch.tensor([4,9]),reduction='sum')+
              F.cross_entropy(b(torch.tensor([long])).reshape(-1,24),torch.tensor([6,7,8,9]),reduction='sum'))/6
    expected.backward()
    torch.testing.assert_close(loss,expected,atol=1e-6,rtol=1e-6)
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-5)
