"""Read training progress and a verified checkpoint; status is a point-in-time snapshot."""
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from checkpoint import find_latest_checkpoint,read_checkpoint
root=Path(__file__).resolve().parents[1]
os.chdir(root)
process=json.loads(Path('training_runs/drive-v3-process.json').read_text())
try:
    os.kill(process['pid'],0)
    live=True
    stat=Path(f'/proc/{process["pid"]}/stat')
    if stat.exists():
        live=stat.read_text().split()[2]!='Z'
except ProcessLookupError:
    live=False
# Atomic checkpoint publication is used; pruning can race a read, so rediscover.
for attempt in range(5):
    path=find_latest_checkpoint('checkpoints/drive-v3')
    try:
        checkpoint=read_checkpoint(path)
        break
    except FileNotFoundError:
        if attempt==4: raise
settings=checkpoint['extra_info']['training_settings']
print(json.dumps({'pid':process['pid'],'process_alive':live,'checkpoint':str(path),
                  'step':checkpoint['step'],'total_steps':settings['total_steps'],
                  'progress_percent':round(100*checkpoint['step']/settings['total_steps'],2),
                  'epoch':checkpoint['progress']['epoch'],
                  'next_batch':checkpoint['progress']['next_batch'],
                  'checkpoint_train_loss':checkpoint['extra_info'].get('train_loss'),
                  'checkpoint_validation_loss':checkpoint['extra_info'].get('val_loss'),
                  'plan_completed':checkpoint['progress']['epoch']==settings['epochs']},ensure_ascii=False,indent=2))
