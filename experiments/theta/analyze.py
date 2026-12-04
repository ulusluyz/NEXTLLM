"""Read frozen raw evidence; produce comparisons without rerunning/tuning a model."""
import csv,json,math
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction
from nextllm_v2.planning import ROOT,read_json,file_sha

def analyze():
    folder=ROOT/'reports/theta/main';summary=read_json(folder/'summary.json')
    rows=[json.loads(line) for line in (folder/'outputs.jsonl').read_text().splitlines()]
    tasks={r['id']:r for r in [json.loads(line) for line in (ROOT/'reports/theta/tasks.jsonl').read_text().splitlines()]}
    # Recompute the frozen physical consequences directly from canonical laws,
    # using constants, independently of the model and verifier's law tags.
    ratios={
      'physics_gas':(Fraction(600,1)/Fraction(300,1),'P=nRT/V; fixed n,V; T:300->600'),
      'physics_ohm':(Fraction(12,12)/Fraction(12,6),'I=V/R; V=12; R:6->12'),
      'physics_newton':(Fraction(20,2)/Fraction(10,2),'a=F/m; m=2; F:10->20'),
      'physics_heat':(Fraction(1000,2*500)/Fraction(1000,1*500),'deltaT=Q/(mc); Q=1000,c=500; m:1->2'),
      'physics_speed':(Fraction(100,10)/Fraction(100,20),'v=d/t; d=100; t:20->10'),
      'physics_pendulum':(Fraction(2,1),'T=2*pi*sqrt(L/g); fixed g; L:1->4; T ratio=sqrt(4)=2')}
    independent=[]
    for key,(ratio,equation) in ratios.items():
        expected=tasks[key]['independent_expected'];direction='up' if ratio>1 else ('down' if ratio<1 else 'same')
        assert expected['ratio']==str(ratio) and expected['direction']==direction
        independent.append({'task':key,'equation_check':equation,'ratio':str(ratio),'direction':direction,'source_url':tasks[key]['source_url'],'matches_frozen_oracle':True})
    # Separate simple transitive-closure implementation for symbolic ground truth.
    for task in tasks.values():
        if task['kind']!='symbolic_composition':continue
        reach=set(map(tuple,task['greater_edges']))
        while True:
            extra={(a,d) for a,b in reach for c,d in reach if b==c}-reach
            if not extra:break
            reach|=extra
        a,b=task['query'];expected=a+'>'+b if (a,b) in reach else (a+'<'+b if (b,a) in reach else 'unknown')
        assert expected==task['independent_expected']['relation']
    matched=defaultdict(dict)
    for row in rows:matched[(row['checkpoint_family'],row['task_id'],row['decoding'])][row['condition']]=row
    comparisons=[]
    for key,conditions in matched.items():
        if not all(c in conditions for c in ['theta_off','theta_on']):continue
        off,on=conditions['theta_off'],conditions['theta_on']
        assert off['budget']==on['budget'] and off['prompt_sha256']==on['prompt_sha256'] and off['generated_tokens']==on['generated_tokens']==48
        comparisons.append({'family':key[0],'task':key[1],'decoding':key[2],
          'question':tasks[key[1]]['question'],'theta_off':off['scored_answer'],'theta_on':on['scored_answer'],
          'off_status':off['verification']['status'],'on_status':on['verification']['status'],
          'budget_equal':True,'matmul_flops_per_condition':on['budget']['dense_equivalent_matmul_flops']})
    with (ROOT/'reports/theta/comparison.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    both_physics=[r for r in rows if r['kind']=='physics_hypothesis']
    # Human/assistant audit is explicitly identified, not represented as a
    # blinded outside scientist, a lab experiment, or another model's judge score.
    audit={'scope':'Every physical hypothesis output before EOS was inspected in the saved transcript; no readable source-checkable physical claim was found.',
      'independent_law_checks':independent,'physical_outputs_reviewed':len(both_physics),
      'empirical_scientific_discoveries_validated':0,'empirical_experiments_performed':False,
      'outside_human_reviewer':False,'automated_judge_model_used':False,
      'caveat':'Source laws and pure symbolic oracles independently check conditional claims; they do not validate novel real-world scientific discoveries.',
      'raw_physical_outputs':[{'checkpoint':r['checkpoint_family'],'task':r['task_id'],'mode':r['condition'],'decoding':r['decoding'],'answer':r['scored_answer'],'status':r['verification']['status']} for r in both_physics]}
    (ROOT/'reports/theta/independent-verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    visible_changes=sum(c['theta_on']!=c['theta_off'] for c in comparisons)
    def score(kind,condition,family='primary'):
        subset=[r for r in rows if r['checkpoint_family']==family and r['kind']==kind and r['condition']==condition]
        return f"{sum(bool(r['verification']['supported']) for r in subset)}/{len(subset)}"
    table=['# THETA — gerçek çalıştırma sonucu','',
      '**Sonuç: aktivasyonlar değişti; bu checkpoint ve bu protokolde doğrulanmış hipotez üretimi artmadı.**','',
      f"Ana model: {summary['checkpoints'][0]['parameters']:,} parametre, eğitim adımı {summary['checkpoints'][0]['step']}; 1B hedef model değil.",
      f"{len(rows)} üretim, {len(comparisons)} eşit hesaplamalı çift. {visible_changes} çiftte EOS öncesi cevap, {summary['different_output_pairs']} çiftte tam token dizisi değişti.",'',
      '| Ölçüm (ana checkpoint) | Özgün, düşük bütçe | THETA kapalı, sabit kapı | THETA açık, fazlı |','|---|---:|---:|---:|',
      '| Fizik hipotezi: koşullu doğrulanan | '+' | '.join(score('physics_hypothesis',c) for c in ['native','theta_off','theta_on'])+' |',
      '| Kontrollü mantık: çıkarılan ilişki | '+' | '.join(score('symbolic_composition',c) for c in ['native','theta_off','theta_on'])+' |',
      '| Eğitimde görülmüş olgu, bağlamsız hatırlama | '+' | '.join(score('seen_fact_recall',c) for c in ['native','theta_off','theta_on'])+' |',
      '| Ayrı QA, kaynak paragrafıyla cevaplama | '+' | '.join(score('heldout_context_qa',c) for c in ['native','theta_off','theta_on'])+' |','',
      'İkincil akademik checkpoint: THETA açık '+score('physics_hypothesis','theta_on','secondary')+', kapalı '+score('physics_hypothesis','theta_off','secondary')+'.','',
      '## Gerçek greedy çıktılar (ana checkpoint, ilk EOS öncesi)','',
      '| Görev | Özgün | THETA kapalı | THETA açık |','|---|---|---|---|']
    for task_id in ratios:
        source=matched[('primary',task_id,'greedy')]
        escaped=lambda s:s.replace('|','\\|').replace('\n',' / ')
        table.append('| '+task_id+' | '+' | '.join(escaped(source[c]['scored_answer']) for c in ['native','theta_off','theta_on'])+' |')
    table+=['','## Eşit bütçe ne demek?',
      'THETA açık/kapalı aynı iki orta katmanda aynı dört ek blok geçişini ve aynı aktif çağrışımsal okumaları yapar. Kapalı kontrolde okuma/yazma kapıları sabit 0,5, açıkta sinüzoidal ve karşı fazlıdır. Boş hesaplama ile doldurulan bir kontrol değildir.',
      'Özgün model dört blok geçişi yapar; diğer ikisi toplam on iki blok geçişi yapar. Özgün model eşit bütçeli ana karşılaştırma olarak kullanılmaz.',
      'Her üretim tam 48 token hesaplar. EOS erken gelse de bütçe için hesaplama devam eder; EOS sonrası tokenlar puanlanmaz. Ham devam ve EOS konumu kaydedilmiştir. Bu kuralı ve küçük protokolü sonuçları genelleştirirken dikkate alın.',
      'Bütün 54 çiftte prompt, gerçek modül/şekil çağrı imzaları, çağrışımsal işlem sayıları ve dense-equivalent matmul FLOP sayıları eşleşir. Duvar saati eşitliği veya tüm fiziksel CPU talimatlarının tam sayımı iddia edilmez.',
      '', '## Başarısızlığın anlamı',
      'İsimler, bozuk tekrarlar ve tanımsız ifadeler hipotez sayılmadı. Serbest metnin ayrıştırılamaması otomatik olarak bilimsel yanlışlık ilan edilmez; doğrulanmamış olarak kalır. Görülen cevapların kaynak tabanlı incelemesinde de değerlendirilebilir fiziksel önerme bulunmadı.',
      'Temel olgu hatırlama ve standart QA kontrolleri de zayıf olduğundan THETA’nın güçlü bir modelde işe yarayıp yaramayacağı bu sonuçtan çıkarılamaz. Yöntem eğitilmemiş faz/tekrar ayarlarının tek bir önceden belirlenmiş konfigürasyonunu sınar. Daha iyi sonuç aramak için parametre/örnek seçimi yapılmadı.',
      'Bu, yeni bilimsel keşif veya biyolojik theta’nın doğrulanması değildir. Mevcut yaklaşık 1M model üzerinde başarım artışı kanıtı bulunmadı.','',
      'Tam kanıt: `main/outputs.jsonl`, `main/pairs.json`, `main/summary.json`, `comparison.csv`, `independent-verification.json`, `preregister.json` ve `profiler.json`.']
    (ROOT/'reports/theta/RESULTS.md').write_text('\n'.join(table)+'\n')
    print(json.dumps({'pairs':len(comparisons),'visible_changed_pairs':visible_changes,'reviewed_physical_outputs':len(both_physics),'all_independent_oracles_match':True},indent=2))
if __name__=='__main__':analyze()
