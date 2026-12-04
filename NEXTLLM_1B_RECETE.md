# NEXT LLM 1B — OLMo 3'ten uyarlanan uygulanabilir reçete

Bu reçetenin hedefi sıfırdan **NEXT LLM / MELA** geliştirmektir. Ai2 ağırlıkları kullanılmaz. Aşağıdaki bütçeler 1B NEXT için önerilen başlangıç ayarlarıdır; Ai2'nin ayarlarının birebir kopyası veya başarısı ölçülmüş bir reçete değildir.

## 1. Sabit model

- 1.012.500.480 parametre; 24 katman; hidden size 2048; FFN 4704.
- 32 Q head / 8 KV head GQA; RoPE; Pre-RMSNorm; SwiGLU; bağlı embedding/LM head.
- Kendi Türkçe byte-level BPE tokenizer'ımız: 32.768 token.
- İlk iki aşama 4096 bağlam; üçüncü aşamada ayrı config ile 8192 hedefi.
- Dropout 0; BF16 autocast; FP32 model/optimizer durumları; gradient checkpointing.
- AdamW beta=(0.9,0.95); gradient clip=1.0; norm/bias weight decay=0.
- Türkçe içerik token oranı en az %80; İngilizce en fazla %20. Bu NEXT'e özgü tercihtir. Kaynaklar makine üretimi içerik de barındırabilir; native insan Türkçesi diye sunulmaz.

## 2. Altı aşama ve gerçek dosyaları

| Sıra / config | Veri ve amaç | Bağlam | Bütçe | LR | Microbatch × accumulation |
|---|---|---:|---:|---:|---:|
| `pretrain.json` | Türkçe temel korpus + Dolma 3; dil öğrenimi | 4096 | 20B giriş tokeni | 3e-4 | 1 × 128 |
| `midtrain.json` | Türkçe okuma-anlama/bilim + Dolmino; beceri odaklı devam | 4096 | 1B giriş tokeni | 1e-4 | 1 × 128 |
| `longcontext.json` | Uzun Türkçe belgeler + Longmino | 8192 | 250M giriş tokeni | 3e-5 | 1 × 32 |
| `sft.json` | Türkçe asistan görevleri + Dolci Instruct; çok turlu konuşma ve kimlik | 8192 | 2 epoch | 1e-5 | 1 × 32 |
| `dpo.json` | Aynı istek için tercih edilen/reddedilen yanıt | 8192 | 1 epoch | 1e-6 | 1 çift × 16 |
| `rlvr.json` | Doğrulanabilir sayısal görevler, grup göreli ödül | 8192 | 1 epoch | 1e-5 | 1 istek × 8; 4 rollout/istek |

Bütün ayarlar `configs/olmo3/` içindedir. İlk üç aşama toplam 21,25B giriş tokeni hedefler. Bu sayı SFT/DPO/RLVR tokenlarını kapsamaz. Temel aşama en az 10B farklı eğitim tokeni, ara aşama 500M, uzun bağlam aşaması 125M ister; her birinde en fazla iki veri geçişi yapılır. Az veriyi binlerce kez tekrar ederek bu bütçe tamamlanmaz.

Temelde warmup 1000 optimizer adımı, diğerlerinde 100; warmup üst sınırı toplam adımın yaklaşık onda biridir. Sonrasında cosine decay ve 0,1 LR tabanı vardır. DPO beta=0,1. RLVR: 4 rollout, sıcaklık 0,8, top-p 0,95, clip=0,2, KL beta=0,01, üretim sınırı 128 token; yalnızca kesin sayısal cevap doğrulayıcısı. Kod çalıştıran veya genel LLM yargıçlı ödül sistemi eklenmedi. RLVR weight decay=0; referansa bağlılık KL ile sağlanır.

## 3. Eğitim verisinin biçimi

Temel/ara/uzun bağlam, NEXT tokenizer ile `<BOS> metin <EOS>` biçiminde paketlenmiş little-endian uint32 akışıdır. EOS→BOS hedefi loss dışında kalır; EOS öğrenimi korunur.

SFT JSONL:

```json
{"messages":[{"role":"user","content":"Kullanıcının gerçek isteği"},{"role":"assistant","content":"Kaynak verideki gerçek yanıt"}]}
```

DPO JSONL:

```json
{"chosen":[{"role":"user","content":"Aynı istek"},{"role":"assistant","content":"Tercih edilen yanıt"}],"rejected":[{"role":"user","content":"Aynı istek"},{"role":"assistant","content":"Daha kötü yanıt"}]}
```

RLVR JSONL:

```json
{"messages":[{"role":"user","content":"Doğrulanabilir sayısal görev"}],"ground_truth":"42","verifier":"exact_numeric"}
```

Bu üç JSON örneği yalnızca şema gösterimidir; eğitim verisine eklenmez. Her aşamanın manifesti tokenizer fingerprint'i, dosya SHA256'ları, train/val/test ve dil sayımlarını taşır. SFT yalnızca asistan hedeflerinden; DPO yalnızca son tercih yanıtından öğrenir. Her aşamada belge/prompt grupları ayrılır. Kaynak, lisans ve yakın kopya değerlendirmesi [ayrıntılı raporda](OLMO3_ADAPTATION.md) açıklanır.

## 4. Kurulum ve başlatma

Zip paketini ayrı klasöre açın. Proje kökü `NEXTLLM/` olur. Uygun CUDA destekli PyTorch kurulu Python ortamında:

```bash
python -m pip install -r requirements-olmo3.txt
bash scripts/run_olmo3.sh check
# Ön kontrol ve veri yeterliliği geçtikten sonra:
bash scripts/run_olmo3.sh train pretrain
```

Komut `.venv/bin/python` varsa onu, yoksa `python3` kullanır. Farklı interpreter için `NEXTLLM_PYTHON=/tam/yol/python` tanımlanabilir. Paket Ai2 kaynaklarını veya checkpoint'leri otomatik indirmez. Ekli veri paketleri önizlemedir; üretim uygunluk bayrakları false kalır.

Bir aşama tamamlandığında `eval` komutu son sağlam checkpoint'i kendisi seçer ve sonraki aşamanın beklediği raporu yazar:

```bash
bash scripts/run_olmo3.sh eval pretrain
bash scripts/run_olmo3.sh train midtrain
bash scripts/run_olmo3.sh eval midtrain
bash scripts/run_olmo3.sh train longcontext
bash scripts/run_olmo3.sh eval longcontext
bash scripts/run_olmo3.sh train sft
bash scripts/run_olmo3.sh eval sft
bash scripts/run_olmo3.sh train dpo
bash scripts/run_olmo3.sh eval dpo
bash scripts/run_olmo3.sh train rlvr
bash scripts/run_olmo3.sh eval rlvr
```

Aşama bitmeden sonraki komuta geçmeyin. `eval` tamamlanmamış veya doğrulanamayan checkpoint'i değerlendirmeye kabul etmez. Her geçiş, önceki aşamanın tamamlanmış ağırlıklarına ve aynı SHA256'ya bağlı bağımsız testine ihtiyaç duyar. Mevcut dil/QA testleri asgari kontrol sağlar; genel konuşma, uzun bağlam ve muhakeme başarısı ayrıca ölçülmelidir. MELA etkinleştirmesi gerçek insan incelemesine bağlı kalır.

## 5. Kesinti ve kaldığı yerden devam

Aynı `train ASAMA` komutunu yeniden çalıştırın. Kayıtlar `runs/olmo3-ASAMA/` altında; optimizer, scheduler, RNG, veri konumu ve tokenizer/config/kod/öncül imzalarıyla saklanır. Aşamalar arasında yalnızca doğrulanmış ağırlık aktarılır; yeni optimizer planı açılır.

Her 100 optimizer adımında veya 300 saniye dolduktan sonraki ilk optimizer sınırında kayıt alınır; son üç sağlam kayıt tutulur. SIGINT/SIGTERM aynı sınırda kaydeder. Ani kesintide son sağlam kayda dönülür; kaydedilmeyen adımlar tekrar edilir. Fiziksel elektrik kesintisinde mutlak veri kaybı garantisi yoktur.

Geçici oturum kapanmadan `runs/`, raporlar, tokenizer, config ve manifestleri kalıcı olarak yedekleyin. Geri yüklerken `.pt` ile `.pt.sha256` dosyalarını birlikte, aynı dizin yapısına koyun. Kod/veri/runtime değişirse exact resume reddedilebilir; eski optimizer'ı sessizce yeni plana taşımayın.

## 6. Kaggle notebook

`notebooks/NEXTLLM_OLMo3.ipynb` paket açma, veri önizlemesini bağlama, kaynak kontrolü ve aynı aşama komutlarını içerir. Kaggle'a kod zip'ini ve gerekiyorsa veri arşivini ekleyerek açılabilir. Notebook'ta `RUN_TRAINING=False` varsayılandır; gerçek eğitim için donanım/veri/öncül kontrollerinin geçmesi gerekir.

Bu reçete ücretsiz Kaggle donanımına sığdığı doğrulanmış bir 1B eğitim reçetesi değildir. Mevcut motor en az 32 GiB boş VRAM (8192 ve posttraining aşamalarında 48 GiB), 32 GiB toplam ve kullanılabilir sistem RAM'i ve veri dosyaları yüklendikten sonra 64 GiB boş disk ister. Başlangıç donanım önerisi 80 GiB CUDA/BF16 GPU, 64 GiB RAM ve en az 200 GiB disktir; kesin hız ve tepe bellek ölçülmedi. Birden fazla GPU'nun belleği bu tek süreçli motorda kendiliğinden birleşmez. BF16 desteği olmayan kart için otomatik FP16 yolu eklenmiş değildir.

## 7. Bugünkü hazırlık durumu

Temel önizleme 19,85M token; hedef 20B. Türkçe oranı korunduğunda DPO önizlemesi 3 çift, kayıtlı sayısal doğrulayıcıya uygun Türkçe RLVR eğitim önizlemesi 0 kayıttır. SFT önizlemesi genel Türkçe asistan kapsamı için yeterli sayılmaz. Bu eksikler üretim eğitiminin ön kontrolünde açıkça engellenir.

Paket eğitim motorunu, gerçek tokenizer'ı ve ayarları içerir; eğitilmiş 1B ağırlık veya tam üretim korpusu içermez. Temel/ara/uzun bağlam/SFT/DPO/RLVR yollarının yerel yazılım doğrulaması 158 CPU testidir. Modelin dil veya muhakeme başarısı henüz ölçülmedi.
