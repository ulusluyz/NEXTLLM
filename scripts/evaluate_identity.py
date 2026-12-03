"""Record loss and raw greedy answers; loss reduction is not proof of personality."""
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from checkpoint import find_latest_checkpoint, read_checkpoint
from config import ModelConfig
from dataset import TextDataset
from inference import generate_tokens
from model import NEXTModel
from tokenizer import Tokenizer
from train import evaluate
from utils import set_seed

root = Path(__file__).resolve().parents[1]
os.chdir(root)
torch.set_num_threads(2)
path = find_latest_checkpoint('checkpoints/identity-v1')
checkpoint = read_checkpoint(path)
config = ModelConfig(**checkpoint['config'])
tokenizer = Tokenizer.from_dict(checkpoint['tokenizer'])
set_seed(42)
model = NEXTModel(config)

def loss(split):
    tokens = []
    for doc in Path(f'data/identity/{split}.txt').read_text(encoding='utf-8').splitlines():
        tokens.extend([tokenizer.bos_id] + tokenizer.encode(doc) + [tokenizer.eos_id])
    loader = DataLoader(TextDataset(tokens, config.max_seq_len, tokenizer.pad_id), batch_size=4)
    return evaluate(model, loader, torch.device('cpu'))

report = {'checkpoint': str(path), 'step': checkpoint['step'], 'epoch': checkpoint['epoch'],
          'parameter_count': sum(p.numel() for p in model.parameters()),
          'initial_train_loss': loss('train'), 'initial_validation_loss': loss('val')}
model.load_state_dict(checkpoint['model_state_dict'])
report.update(final_train_loss=loss('train'), final_validation_loss=loss('val'))
model.eval()
probes = []
for question in ['Adın ne?', 'Modelinin adı ne?', 'Seni kim geliştirdi?',
                 'Kendini bir cümlede tanıtır mısın?', 'Bir programı denemediysen sonuç için ne söylersin?']:
    prompt = f'Kullanıcı: {question} Asistan:'
    ids = [tokenizer.bos_id] + tokenizer.encode(prompt)
    output = generate_tokens(model, ids, max_new_tokens=60, temperature=0,
                             eos_id=tokenizer.eos_id, device=torch.device('cpu'))
    probes.append({'question': question, 'generated_answer': tokenizer.decode(output[len(ids):])})
report['greedy_probes'] = probes
report['limitation'] = 'Small from-scratch CPU experiment; no demonstrated general Turkish ability or reliable identity/behavior compliance.'
Path('training_runs/identity-v1-evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
