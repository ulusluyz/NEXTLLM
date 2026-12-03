import torch
from checkpoint import save_checkpoint,read_checkpoint,find_latest_checkpoint
from config import ModelConfig
from model import NEXTModel
from tokenizer import Tokenizer
from sft_probe import AssistantDataset,collate,main,prompt_text


def test_only_answer_and_eos_targets_have_loss():
    tok=Tokenizer()
    rows=[{'user':'Adın ne?','assistant':'MELA.'},{'user':'Kısa cevap','assistant':'Evet.'}]
    ds=AssistantDataset(rows,tok,256)
    x,y=ds[0]
    prefix=[tok.bos_id]+tok.encode(prompt_text(rows[0]['user']))
    answer=tok.encode(' '+rows[0]['assistant'])+[tok.eos_id]
    assert torch.all(y[:len(prefix)-1]==-100)
    assert y[len(prefix)-1:].tolist()==answer
    bx,by=collate([ds[0],ds[1]],tok.pad_id)
    logits=torch.randn(*by.shape,tok.vocab_size,requires_grad=True)
    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,tok.vocab_size),by.reshape(-1),ignore_index=-100)
    loss.backward()
    assert torch.count_nonzero(logits.grad[by==-100])==0
    assert torch.count_nonzero(logits.grad[by!=-100])>0


def test_sft_mid_epoch_resume_matches_uninterrupted(tmp_path):
    import json
    tok=Tokenizer()
    config=ModelConfig(vocab_size=tok.vocab_size,hidden_size=16,num_layers=1,
                       num_attention_heads=2,num_kv_heads=2,intermediate_size=32,max_seq_len=128,dropout=.1)
    model=NEXTModel(config)
    parent=tmp_path/'parent.pt'
    save_checkpoint(parent,model,tokenizer=tok,extra_info={'preset':'tiny'})
    train=tmp_path/'train.jsonl';val=tmp_path/'val.jsonl'
    train.write_text(''.join(json.dumps({'user':f'Soru {i}?','assistant':f'Cevap {i}.'})+'\n' for i in range(12)))
    val.write_text(json.dumps({'user':'Farklı soru?','assistant':'Yeni cevap.'})+'\n')
    common=['--parent',str(parent),'--train_file',str(train),'--val_file',str(val), '--epochs','2']
    full=tmp_path/'full';split=tmp_path/'split'
    main(common+['--checkpoint_dir',str(full)])
    main(common+['--checkpoint_dir',str(split),'--stop_after_step','1'])
    assert read_checkpoint(find_latest_checkpoint(split))['progress']['next_batch']==1
    main(common+['--checkpoint_dir',str(split)])
    a=read_checkpoint(find_latest_checkpoint(full));b=read_checkpoint(find_latest_checkpoint(split))
    assert a['step']==b['step']==6
    assert all(torch.equal(t,b['model_state_dict'][k]) for k,t in a['model_state_dict'].items())
    main(common+['--checkpoint_dir',str(split)])
    assert read_checkpoint(find_latest_checkpoint(split))['step']==6
