"""New-data training preserves weights/token IDs and resumes its own new plan."""
import torch
import pytest
from checkpoint import save_checkpoint, read_checkpoint, find_latest_checkpoint
from config import ModelConfig
from model import NEXTModel
from tokenizer import Tokenizer
from train import train


def test_new_data_initialization_and_exact_resume(tmp_path):
    tok = Tokenizer()
    config = ModelConfig(vocab_size=tok.vocab_size, hidden_size=16, num_layers=1,
                         num_attention_heads=2, num_kv_heads=2,
                         intermediate_size=32, max_seq_len=16)
    model = NEXTModel(config)
    source = tmp_path / 'source.pt'
    save_checkpoint(source, model, tokenizer=tok, step=777, extra_info={'preset':'tiny'})
    corpus = tmp_path / 'train.txt'
    validation = tmp_path / 'val.txt'
    corpus.write_text('new corpus for a new training plan ' * 3 + '\n')
    validation.write_text('held out content with other words\n')
    common = ['--corpus_file', str(corpus), '--val_file', str(validation),
              '--epochs', '2', '--keep_checkpoints', '5', '--seed', '42']
    full = tmp_path / 'full'
    split = tmp_path / 'split'
    train(common + ['--init_from',str(source),'--checkpoint_dir',str(full)])
    initial = read_checkpoint(next(full.glob('checkpoint_e000000_b00000000_s000000000000_*.pt')))
    assert initial['step'] == 0
    assert initial['optimizer_state_dict']['state'] == {}
    assert initial['tokenizer_hash'] == tok.fingerprint
    assert all(torch.equal(value, initial['model_state_dict'][key])
               for key, value in model.state_dict().items())
    assert initial['extra_info']['initialization']['parent_step'] == 777
    train(common + ['--init_from',str(source),'--checkpoint_dir',str(split), '--stop_after_step','1'])
    partial = read_checkpoint(find_latest_checkpoint(split))
    assert partial['step'] == 1
    train(['--checkpoint_dir',str(split),'--resume_from','auto'])
    a = read_checkpoint(find_latest_checkpoint(full))
    b = read_checkpoint(find_latest_checkpoint(split))
    assert a['step'] == b['step'] and a['step'] > 1
    assert a['extra_info']['initialization'] == b['extra_info']['initialization']
    assert all(torch.equal(value,b['model_state_dict'][key]) for key,value in a['model_state_dict'].items())
    assert any(not torch.equal(value,a['model_state_dict'][key]) for key,value in model.state_dict().items())
    with pytest.raises(SystemExit):
        train(['--init_from',str(source),'--resume_from','auto'])
