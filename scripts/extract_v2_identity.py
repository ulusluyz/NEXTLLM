"""Extract only user-supplied training examples; never ingest the whole specification."""
import argparse,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nextllm_v2.planning import file_sha

def extract(source,output):
    text=Path(source).read_text(encoding='utf-8')
    section=text.split('## **2. Kimlik eğitimi için soru-cevap örnekleri**',1)[1].split('## **3.',1)[0]
    rows=[];excluded=[]
    for line in section.splitlines():
        if not line.strip().startswith('|'):continue
        cells=[c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells)!=2 or cells[0]=='Kullanıcı girdisi' or re.fullmatch(r'[- :]+',cells[0]):continue
        question,answer=cells
        if question=='Hangi sistemde geliştirildin?':
            excluded.append({'question':question,'reason':'Historical Debian 13 development claim not independently verified'})
            continue
        rows.append({'messages':[{'role':'user','content':question},{'role':'assistant','content':answer}],
                     'source':'user-supplied MELA specification v1.1','source_sha256':file_sha(source),'source_section':'2. Kimlik eğitimi için soru-cevap örnekleri'})
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    report={'source_sha256':file_sha(source),'examples':len(rows),'file':str(path),'sha256':file_sha(path),'excluded':excluded,
            'policy':'Only literal supplied question/answer rows extracted; no 4,400-example synthetic expansion or whole-document training. Identity data alone is insufficient for assistant training.',
            'parameter_answer':'1.012B identity value is valid only for the planned new target, not historical 1M checkpoints.'}
    Path('reports/v2/identity-extraction.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--output',default='data/v2/identity/train.jsonl');a=p.parse_args();extract(a.source,a.output)
