"""Train V2 tokenizer only on the sealed training split, then pack all splits."""
import array,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])
from nextllm_v2.tokenization import TurkishTokenizer
from nextllm_v2.planning import file_sha,read_json
root=Path('data/v2');source=root/'corpus'
manifest=read_json(source/'manifest.json')
path=root/'tokenizer/tokenizer.json'
if path.exists():raise SystemExit('Frozen tokenizer exists; use a new version directory instead of overwriting')
def texts(split):
    with (source/f'{split}.jsonl').open(encoding='utf-8') as f:
        for line in f:yield json.loads(line)['text']
t=TurkishTokenizer.train(texts('train'),32768)
assert t.vocab_size==32768
samples=['Çığ, öğüt, ıslak ışık: İSTANBUL.','Merhaba\nDünya!','Français Ελληνικά 中文 😀','  boşluk  korunur\t']
for text in samples:assert t.decode(t.encode(text))==text
path.parent.mkdir(parents=True,exist_ok=True);t.save(path)
loaded=TurkishTokenizer.load(path);assert loaded.fingerprint==t.fingerprint
report={'vocab_size':t.vocab_size,'fingerprint':t.fingerprint,'trained_on':{'split':'train','file_sha256':manifest['train']['sha256'],'documents':manifest['train']['documents'],'characters':manifest['train']['characters']},'roundtrips_passed':len(samples),'held_out_compression':{}}
for split in ['val','test']:
    chars=tokens=0
    for i,text in enumerate(texts(split)):
        if i==200:break
        ids=t.encode(text);assert t.decode(ids)==text
        chars+=len(text);tokens+=len(ids)
    report['held_out_compression'][split]={'characters':chars,'tokens':tokens,'characters_per_token':chars/tokens}
Path('reports/v2/tokenizer.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
packed=root/'packed';packed.mkdir(parents=True,exist_ok=True)
p={'runtime':'nextllm-v2','tokenizer_fingerprint':t.fingerprint,'dtype':'uint32-little-endian','loss_boundary_policy':'mask_eos_to_bos','token_budget_unit':'input_stream_tokens','corpus_manifest_sha256':file_sha(source/'manifest.json')}
for split in ['train','val','test']:
    count=0;documents=0;file=packed/f'{split}.bin';temporary=file.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        for text in texts(split):
            documents+=1
            ids=[t.bos_id]+t.encode(text)+[t.eos_id]
            a=array.array('I',ids)
            if sys.byteorder!='little':a.byteswap()
            stream.write(a.tobytes());count+=len(ids)
    temporary.replace(file)
    p[split]={'file':str(file),'tokens':count,'sha256':file_sha(file),'masked_eos_bos_transitions':max(0,documents-1),'unmasked_stream_targets':max(0,count-1-max(0,documents-1))}
    print('Packed',split,count,'tokens',flush=True)
(packed/'manifest.json').write_text(json.dumps(p,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
