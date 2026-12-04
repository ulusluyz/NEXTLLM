# Ai2 Olmo 3 → NEXT LLM 1B uyarlaması

## İncelenen gerçek kaynaklar

- [Ai2 Olmo 3 duyurusu](https://allenai.org/blog/olmo3): temel eğitim, ara eğitim, uzun bağlam; Instruct/Think yollarında SFT, DPO ve RLVR.
- [Resmî OLMo-core eğitim akışı](https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo3/README.md): aşama checkpoint'leri ve veri karışımları.
- [Open Instruct Olmo 3 notları](https://github.com/allenai/open-instruct/blob/main/docs/olmo3.md): chat şablonu, asistan hedefleri ve model kimliğinin tutarlılığı.
- [Ana Dolma 3](https://huggingface.co/datasets/allenai/dolma3_mix-6T), [Dolmino](https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025), [Longmino](https://huggingface.co/datasets/allenai/dolma3_longmino_mix-50B-1025).
- [Dolci Instruct SFT](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT), [DPO](https://huggingface.co/datasets/allenai/Dolci-Instruct-DPO), [RL](https://huggingface.co/datasets/allenai/Dolci-Instruct-RL).

Yeni eğitim için eski `dolma3_mix-6T-1025-7B` yeniden üretim paketini kullanmadık: kartı bazı metinlerin kaldırıldığını belirtiyor ve ana `dolma3_mix-6T` kaynağını öneriyor. Veri kartları yerelde `data/olmo3/raw/*/README.md` altında korunur. Seçilen gerçek dosyalar, tam revision ve SHA256 bilgileri `configs/olmo3/sources.lock.json` içindedir. Eski 7B/alternatif veri kartları yalnızca inceleme bağlamıdır, eğitim kaynağı değildir.

Bu çalışma Ai2 modelinin yeniden üretimi değildir. NEXT LLM'nin 1.012.500.480 parametreli mimarisi, kendi 32.768 parçalı tokenizer'ı ve MELA kimliği korunur. Olmo ağırlıkları indirilmez. Ai2'nin hazır token ID'leri kullanılmaz; ham metin NEXT tokenizer'ıyla yeniden işlenir. Dolci insan ve sentetik kaynakları birlikte içerir; bu veri saf insan kaynaklı Türkçe veri diye sunulmaz.

## Uygulanan aşamalar

| Aşama | NEXT uygulaması | Önerilen plan / durum |
|---|---|---|
| Temel dil | Türkçe korpus + Dolma ham metni; mevcut temel eğitim motoru | 4096 bağlam, 20B giriş tokeni; GPU ve en az 10B farklı token koşulu korunur |
| Ara eğitim | Türkçe özgün okuma-anlama + Dolmino; doğrulanmış temel checkpoint'ten yeni optimizer planı | 1B giriş tokeni önerisi, düşük LR; öncülün bağımsız dil testi gerekir |
| Uzun bağlam | Uzun Türkçe belgeler + Longmino; yalnızca açıkça izin verilen bağlam büyümesi | 8192 hedefi ayrı model config'i ve 250M tokenlik deney planıdır; aktif modelin kanıtlanmış kapasitesi değildir |
| SFT | Çok turlu Dolci mesajları, Türkçe kaynak QA ve kullanıcının 15 kimlik örneği; yalnızca asistan hedefleri | 2 epoch önerisi; genel Türkçe asistan kapsamı henüz yeterli değil |
| DPO | Seçilen/reddedilen cevaplar, aynı prompt kontrolü, sadece son asistan cevabının log-olasılığı; donmuş SFT referansı | Yerel native eğitim ve kesinti/devam motoru uygulandı; Türkçe tercih verisi yetersiz |
| RLVR | On-policy grup örneklemeleri, grup içi ödül normalizasyonu, clipped amaç ve donmuş DPO referansına KL | Native eğitim ve devam yolu uygulandı; doğrulayıcı kapsamı **yalnızca kesin sayısal cevaplar** |

Token/LR/batch bütçeleri 1B NEXT modeli için önerilen mühendislik başlangıçlarıdır; Ai2'nin aynı oranları kullandığı veya bu ayarların en iyi olduğu iddia edilmez. Donanım üzerinde hız/tepe bellek ve bağımsız başarı ölçülmelidir. Ai2'nin dağıtık OLMoRL, kod sandbox'ı, genel talimat doğrulayıcıları ve LLM-judge altyapısı bu uygulamada yeniden üretilmedi. RLVR tek güncellemelik on-policy rollout gruplarıyla native uyarlamadır; matematik ödülü sayısal eşitliğe bakar, gerekçenin doğruluğunu kanıtlamaz. Ödüllerde hiç çeşitlilik ve referansa göre fark yoksa optimizer adımı atılmaz.

## Gerçekte indirilen ve hazırlanan veri

Her aşamadan sınırlı sayıda gerçek dosya indirildi; her dosya boyutu ve tam SHA256 ile doğrulandı. Dosya seçimi inceleme için sınırlıdır; tüm trilyon tokenlik havuzun veya temsili bir örneklemin indirildiği iddia edilmez. Her seçilen dosyanın ilk 1000 kaydına kadar denetlendi. Kaynak sınıfı, revision, dosya, satır, kaynak kimliği ve kart hash'i kayıtlara bağlandı.

Bozuk/boş/kaldırılmış metinler, açık e-posta içeren kayıtlar, belirsiz dil sınıfları, aynı tercih cevapları ve farklı prompt'lu DPO çiftleri dışarı alındı. Kaynak kodu ve satır sonları korunur; cevap çevresinden kırpma veya otomatik çeviri yapılmaz. Tool şemaları, argümanları ve çağrı kimlikleri eğitim metni olarak korunur; bu içerikler yürütülmez. SFT/DPO eğitim formatı ve MELA üretim formatı aynı NEXT formatter'ını kullanır.

Yeni veride prompt ve uzun ortak pasaj grupları bütün aşamalarda birlikte ayrıldı. Önceki doğrulama/test kümeleriyle paylaşılan 64 kelimelik pencereler kontrol edildi; çeviri ve anlamsal yakın kopyalar tamamen elenmiş sayılamaz. Eski kaynakların bütün yeniden karışımları için kapsamlı benchmark decontamination ayrıca gerekir. Veritabanı lisansı alttaki her içeriğin kullanım hakkını tek başına doğrulamaz; kaynağa özgü bilgiler korunur. RL kartı lisans alanı eksik olduğundan eksik bilgi açıkça kaydedilir; bu kayıtlar üretime uygun işaretlenmez.

Yeni **önizleme** temel eğitim karışımı: 19.852.663 giriş tokeni. Ara eğitim: 3.922.366. Uzun bağlam önizlemesi: 1.766.686. Bunlar aşamaların büyük eğitim bütçelerini karşılamaz. SFT eğitim önizlemesinde 11.911 kayıt vardır. Türkçe ağırlık korununca DPO için yalnızca 3 çift kalır; kayıtlı sayısal doğrulayıcıya uygun Türkçe RLVR eğitim örneği kalmaz. İngilizce asıl örnekler `prepared/` altında ayrıca saklanır; yokmuş gibi gösterilmez.

Türkçe içerik token oranı en az %80, İngilizce en fazla %20 olarak uygulanır. Bu NEXT'e özgü bir tercihtir, Ai2'nin oranı değildir. Dil etiketi belge/prompt dil sınıflandırmasından gelir; kod, alıntı ve çok dilli cevaplar için kusursuz token-dili tespiti iddia edilmez. Eksik Türkçe veri, tekrar veya sentetik üretimle doldurulmaz. Bütün önizleme manifestleri `audit_only: true` ve üretim yeterlilik bayrakları `false` kalır.

## Çalıştırma

```bash
.venv/bin/pip install -r requirements-olmo3.txt
# Başlangıç Türkçe veriler için önce eski hazırlık arşivinden data/v2 verilerini alın.
.venv/bin/python scripts/fetch_olmo3.py --download
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/prepare_olmo3.py
.venv/bin/python scripts/blend_olmo3.py
# Altı aşamanın ayrı donanım/veri/öncül kontrolleri:
.venv/bin/python -m nextllm_v2.flow
# Yalnızca gereken donanım, tam veri ve bağımsız öncül testleri hazırsa:
.venv/bin/python -m nextllm_v2.flow --stage pretrain --train
.venv/bin/python -m nextllm_v2.flow --stage midtrain --train
.venv/bin/python -m nextllm_v2.flow --stage longcontext --train
.venv/bin/python -m nextllm_v2.flow --stage sft --train
.venv/bin/python -m nextllm_v2.flow --stage dpo --train
.venv/bin/python -m nextllm_v2.flow --stage rlvr --train
```

Her aşamadan sonra tamamlanmış checkpoint ve ona bağlı bağımsız test raporu gerekir. Dil aşamalarının rapor adı `reports/olmo3/{stage}-evaluation.json` olur; mevcut evaluation CLI'si `--phase pretrain --split test` ile temel dil testini yapabilir. SFT/DPO/RLVR için `--phase assistant --split test` kullanılır. Mevcut dil/QA eşikleri asgari kontrollerdir; yeni genel asistan, tercih, uzun bağlam ve ödül görevlerinin başarısını tek başlarına kanıtlamaz. Yeni heldout kayıtları hazırlanmıştır; görev kapsamı için ayrıca değerlendirme gerekir. MELA etkinleştirmesi bağımsız test ve gerçek insan incelemesine bağlı kalır.

Aynı aşama komutu kendi sağlam checkpoint'inden devam eder. Aşama geçişi önceki ağırlığı alır, optimizer/scheduler/veri planını sıfırlar. Önceki ağırlık dosyası değişmez. DPO/RLVR referansı başlangıçtaki öncül checkpoint'e SHA256 ile bağlanır; devam sırasında eğitilmiş politika yanlışlıkla referans yapılmaz. Kod/tokenizer/veri/öncül değişirse eski koşu sessizce sürmez.

## Sınırlar ve doğrulama

Gerçek 1B temel eğitim, SFT, DPO veya RLVR başlatılmadı. Bu ortam CPU/8 GiB RAM olduğundan üretim koşulları geçmez. Sayısal RLVR ve DPO motorları küçük, geçici test fixture'larıyla doğrulandı; bunlar yayımlanmış asistan modeli değildir. Testler objective hesabını, prompt maskesini, donmuş referansı, gerçek sayısal ödül fonksiyonunu ve optimizer/RNG/veri konumuyla devamı sınar. RLVR devam testindeki rollout metinleri kontrollü test fixture'larıdır; gerçek modelin muhakeme başarısı ölçülmez.

Sonuçlar: `reports/olmo3/tests-all.log`, `data-audit.json`, `mixtures.json` ve `preflight.json`. Kaynak/veri önizleme paketi Git LFS üzerinden sağlanır; ham indirilen kaynak dosyaları lock'tan tekrar alınabilir. Eski 95 MB paket ilk sürümün sabit anlık görüntüsüdür; kodunu güncel dosyaların üzerine açmayın.
