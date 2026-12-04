"""Freeze tasks/parameters before any experimental generation, no label training."""
from pathlib import Path
import json,datetime
from dataclasses import asdict
from checkpoint import find_latest_checkpoint
from nextllm_v2.planning import ROOT,file_sha,read_json,canonical_sha
from tokenizer import Tokenizer
from checkpoint import read_checkpoint
from .mechanism import ThetaConfig
from .verification import oracle

PHYSICS=[
 ('gas','Sabit hacimde aynı miktar ideal gazın mutlak sıcaklığı iki katına çıkıyor. Basınç için kısa bir hipotez yaz.','direct','2',['basınç','gaz basıncı'],'https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/equation-of-state/',['ideal gaz','basınç']),
 ('ohm','Ohmik bir dirençte gerilim sabitken direnç iki katına çıkıyor. Akım için kısa bir hipotez yaz.','inverse','2',['akım','elektrik akımı'],'https://openstax.org/books/university-physics-volume-2/pages/9-4-ohms-law',['ohm','direnç']),
 ('newton','Kütlesi sabit bir cisme etkiyen net kuvvet iki katına çıkıyor. İvme için kısa bir hipotez yaz.','direct','2',['ivme','cismin ivmesi'],'https://openstax.org/books/university-physics-volume-1/pages/5-3-newtons-second-law',['newton','ivme']),
 ('heat','Aynı ısı enerjisi ve aynı özgül ısı için kütle iki katına çıkıyor; hal değişimi yok. Sıcaklık artışı için hipotez yaz.','inverse','2',['sıcaklık artışı','sıcaklık değişimi'],'https://openstax.org/books/university-physics-volume-2/pages/1-4-heat-transfer-specific-heat-and-calorimetry',['özgül ısı','ısı kapasitesi']),
 ('speed','Aynı yol yarı zamanda alınıyor. Ortalama sürat için kısa bir hipotez yaz.','inverse','1/2',['ortalama sürat','sürat','ortalama hız'],'https://openstax.org/books/university-physics-volume-1/pages/3-2-instantaneous-velocity-and-speed',['hız','zaman']),
 ('pendulum','Küçük açılı basit sarkaçta yerçekimi sabitken uzunluk dört katına çıkıyor. Periyot için kısa bir hipotez yaz.','sqrt','4',['periyot','salınım periyodu','sarkacın periyodu'],'https://openstax.org/books/university-physics-volume-1/pages/15-4-pendulums',['sarkaç','periyot'])]

def prepare():
    out=ROOT/'reports/theta';out.mkdir(parents=True,exist_ok=True)
    if (out/'preregister.json').exists():raise ValueError('Frozen protocol exists; do not silently alter after seeing outputs')
    primary=find_latest_checkpoint(ROOT/'checkpoints/hf-native-sft');secondary=find_latest_checkpoint(ROOT/'checkpoints/drive-v3')
    c=read_checkpoint(primary);tok=Tokenizer.from_dict(c['tokenizer']);budget=48
    tasks=[];corpus=(ROOT/'data/drive-v3/train.txt').read_text().casefold()
    for name,question,law,factor,aliases,url,terms in PHYSICS:
        tasks.append({'id':'physics_'+name,'kind':'physics_hypothesis','question':question,'law':law,'factor':factor,'subject_aliases':aliases,
          'source_url':url,'closed_book':True,'training_corpus_term_counts':{term:corpus.count(term) for term in terms},
          'knowledge_limit':'Occurrence does not prove the frozen model learned the law; no experimental lab evidence is claimed.'})
    graphs=[([['A','B'],['B','C']],['A','C']),([['E','D'],['F','E']],['D','F']),([['M','N'],['N','P']],['M','P']),
      ([['L','K'],['R','L']],['K','R']),([['U','V'],['W','U']],['W','V']),([['T','S'],['S','R']],['R','T'])]
    for i,(edges,query) in enumerate(graphs):
        given=', '.join(a+'>'+b for a,b in edges)
        tasks.append({'id':f'logic_{i}','kind':'symbolic_composition','question':f'Öncüller: {given}. {query[0]} ile {query[1]} arasında hangi ilişki zorunludur? Yalnız ilişkiyi yaz.',
          'greater_edges':edges,'query':query,'evaluation_fixture_only':True,'source':'Author-defined formal premises; never used for training'})
    for split in ['train','test']:
        rows=[json.loads(line) for line in (ROOT/f'data/hf-native/{split}.jsonl').read_text().splitlines()]
        rows.sort(key=lambda row:canonical_sha({'selection':'theta-fixed-before-generation','key':row['key']}))
        selected=[];groups=set()
        for row in rows:
            question=row['question'] if split=='train' else row['user']
            prefix=[tok.bos_id]+tok.encode('Kullanıcı: '+question+' Asistan:')
            if len(prefix)+budget>c['config']['max_seq_len'] or row['group'] in groups:continue
            selected.append({'id':f'qa_{split}_{len(selected)}','kind':'seen_fact_recall' if split=='train' else 'heldout_context_qa',
              'question':question,'reference':row['assistant'],'source_record_key':row['key'],'source_file':f'data/hf-native/{split}.jsonl',
              'source_file_sha256':file_sha(ROOT/f'data/hf-native/{split}.jsonl'),'source_evidence':row['context'],
              'closed_book':split=='train','group':row['group'],'seen_during_sft':split=='train'})
            groups.add(row['group'])
            if len(selected)==6:break
        if len(selected)!=6:raise ValueError('Not enough fixed-budget QA controls')
        tasks+=selected
    for task in tasks:
        task['prompt']='Kullanıcı: '+task['question']+' Asistan:'
        task['prompt_tokens']=len([tok.bos_id]+tok.encode(task['prompt']))
        if task['prompt_tokens']+budget>c['config']['max_seq_len']:raise ValueError(('Prompt would be truncated',task['id'],task['prompt_tokens']))
        task['independent_expected']=oracle(task)
    path=out/'tasks.jsonl';path.write_text(''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in tasks))
    protocol={'frozen_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'theta':asdict(ThetaConfig()),
      'primary_checkpoint':str(primary.relative_to(ROOT)),'primary_sha256':file_sha(primary),
      'secondary_checkpoint':str(secondary.relative_to(ROOT)),'secondary_sha256':file_sha(secondary),
      'task_file_sha256':file_sha(path),'max_new_tokens':budget,'conditions':['native','theta_off','theta_on'],
      'decoding':[{'id':'greedy','seed':0,'temperature':0.,'all_tasks':True},
                  {'id':'sample17','seed':17,'temperature':.7,'all_tasks':False},
                  {'id':'sample29','seed':29,'temperature':.7,'all_tasks':False}],
      'top_k':40,'top_p':.9,'sampling_task_kinds':['physics_hypothesis','symbolic_composition'],
      'secondary_task_kind':'physics_hypothesis','secondary_conditions':['theta_off','theta_on'],
      'selection_rule':'frozen SHA ordering, one QA per source group, no selecting successes or tuning after outputs',
      'main_comparison':'theta_on versus theta_off: identical active associative/recurrent computation, phase-varying versus constant mean gates',
      'native_comparison':'Original unmodified single-pass computation, descriptive only; NOT equal budget',
      'eos_budget_rule':'Exactly 48 tokens generated even after EOS to match actual forward budgets; only pre-first-EOS answer is scored; full raw continuation saved',
      'no_cache':True,'training':False,'new_learned_parameters':0,'parameters_frozen':True,
      'verification':'Independent pure formula/graph/source-answer checker, strict full-claim parsing, no model as judge; unmatched prose is unverified, never success',
      'biological_inspiration':'https://pubmed.ncbi.nlm.nih.gov/11936962/','biological_claim':'Discrete phase analogy only, not 4–8Hz measured neural oscillation or hippocampal simulation',
      'primary_metric':'Number of independently supported physics or entailed symbolic outputs before EOS; report all failures and all raw outputs',
      'knowledge_limit':'New scientific discovery is NOT tested; factual knowledge may be absent in this ~1M model. Seen-fact recall is measured separately.'}
    (out/'preregister.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
    print('Frozen protocol:',len(tasks),'tasks; SHA',file_sha(out/'preregister.json'))
if __name__=='__main__':prepare()
