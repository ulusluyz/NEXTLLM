"""No random weights, legacy model or unreviewed assistant is activated implicitly."""
import json
from pathlib import Path
from . import bundles
from .planning import file_sha,read_json,canonical_sha

def validate_release(checkpoint,evaluation_path,review_path):
    saved,tok=bundles.read(checkpoint);info=saved['extra_info']
    if info['model_plan'].get('purpose')!='production' or info['phase'] not in ['sft','dpo','rlvr'] or not saved['progress'].get('complete'):
        raise ValueError('Assistant activation requires completed production SFT')
    report=read_json(evaluation_path);review=read_json(review_path);digest=file_sha(checkpoint)
    if report.get('phase')!='assistant' or report.get('split')!='test':raise ValueError('Independent assistant test required')
    if report.get('checkpoint_sha256')!=digest or report.get('tokenizer_fingerprint')!=tok.fingerprint:raise ValueError('Evaluation does not match these weights/tokenizer')
    if report.get('gates_sha256')!=canonical_sha(read_json('configs/v2/gates.json')):raise ValueError('Evaluation gates changed')
    if not all(report.get(name,{}).get('passed') for name in ['language_gate','qa_gate']) or not report.get('overall_passed'):raise ValueError('Quality gates have not passed')
    if report.get('language_manifest_sha256')!=file_sha('data/v2/packed/manifest.json') or report.get('tasks_manifest_sha256')!=file_sha('data/v2/tasks/manifest.json'):raise ValueError('Evaluation datasets changed')
    if review.get('checkpoint_sha256')!=digest or review.get('evaluation_sha256')!=file_sha(evaluation_path) or review.get('approved') is not True or not review.get('reviewer'):
        raise ValueError('Matching human review is required')
    return {'checkpoint':str(Path(checkpoint).resolve()),'checkpoint_sha256':digest,'evaluation':str(Path(evaluation_path).resolve()),'review':str(Path(review_path).resolve())}

def active_release(registry):
    record=read_json(registry).get('active')
    if not record:raise RuntimeError('Eğitilmiş ve doğrulanmış V2 asistan modeli henüz yok; sohbet devreye alınmadı.')
    validated=validate_release(record['checkpoint'],record['evaluation'],record['review'])
    if validated['checkpoint_sha256']!=record['checkpoint_sha256']:raise ValueError('Active checkpoint was replaced')
    return validated

def promote(registry,checkpoint,evaluation,review):
    record=validate_release(checkpoint,evaluation,review);path=Path(registry)
    data=read_json(path);data['active']=record
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)
    return record

def main():
    import argparse,os
    from .planning import ROOT
    p=argparse.ArgumentParser(description='Activate completed, tested and reviewed V2 assistant weights')
    p.add_argument('--registry',default='configs/v2/registry.json');p.add_argument('--checkpoint',required=True)
    p.add_argument('--evaluation',required=True);p.add_argument('--review',required=True)
    a=p.parse_args();os.chdir(ROOT);print(json.dumps(promote(a.registry,a.checkpoint,a.evaluation,a.review),indent=2))
if __name__=='__main__':main()
