# NEXT LLM V2 ve MELA — uygulama durumu

Bu sürüm, önceki 1.004.672 parametreli denemelerin üzerine yeni isim yapıştırmaz.
Eski ağırlıklar değişmeden korunmuştur. Yeni model yeni tokenizer ile sıfırdan başlayacaktır.
**1 milyarlık yeni modelin ağırlıkları henüz eğitilmedi.**

## Altı aşamanın durumu

| Aşama | Gerçekleşen iş | Kalan iş |
|---|---|---|
| 1. Model boyutu | 1.012.500.480 parametre; meta-device üzerinde gerçek sayım; 24 katman, 2048 genişlik, GQA 32/8 | GPU üzerinde bellek ve hız ölçümü |
| 2. Türkçe tokenizer | Byte-level BPE gerçekten eğitildi, 32.768 sözlük; 40.755 eğitim belgesi, 71,7 milyon karakter; test/val eğitime katılmadı | Çok daha geniş veriyle kapsama değerlendirmesi; değişirse yeni model sürümü gerekir |
| 3. Bağlam | 4096 token planlandı; sınır kontrolü, gradient checkpointing ve küçük test mimarisinde 4096 ileri geçişi doğrulandı | 1B ağırlıklarında eğitim ve uzun bağlam görev testleri |
| 4. Temel dil eğitimi | Token paketleri, GPU ön kontrolü, AdamW/BF16, deterministik veri sırası, atomik kayıt, otomatik devam betiği hazır | GPU/RAM/disk ve yeterli farklı veri yok; gerçek eğitim engelleniyor |
| 5. Bağımsız test | Ayrı belge grupları; 1.426.411 dil test tokeni; 2026 kaynak doğrulanmış QA testi; PPL/EM/F1/tekrar ölçümü ve önceden sabit eşikler hazır | Eğitilmiş V2 ağırlıkları olmadığı için modelin genelleme başarısı ölçülmedi |
| 6. Asistan/MELA | Kullanıcının özgün şartnamesinden 15 doğrudan kimlik örneği ayrıldı; asistan hedef maskesi, SFT/devam altyapısı, sürüm kontrollü sohbet belleği, gerçek hesap/dosya araçları ve model etkinleştirme kontrolü hazır | Genel çok turlu konuşma, araç ve yazma/planlama verisi; tamamlanmış temel eğitim; SFT ve bağımsız insan incelemesi |

## Veri ve kaynaklar

- `wikimedia/wikipedia`, `20231101.tr`, sabit revizyon `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`: iki dosya tamamen indirildi, SHA256 doğrulandı. CC-BY-SA-3.0/GFDL kaynak kimliği, URL, başlık ve lisans bilgisi korundu.
- Kaynaklardan seçilen Türkçe Wikipedia belgeleri ve kullanıcının önceki akademik korpusu birlikte temizlendi. Dil olasılığı, bozuk kodlama, açık e-posta, tam kopya ve ayrılmış rol belirteci kontrolleri uygulandı. Akademik verinin kullanım hakları ayrıca doğrulanmış sayılmıyor.
- Belge grupları ile 64 kelimelik ortak pencereler kullanılarak eğitim/val/test ayrıldı. Daha kısa ortaklıklar ve anlamsal benzerlikler bütünüyle elenmiş sayılamaz.
- Eğitim: **16.025.695 token**; val: 1.403.489; test: 1.426.411. Bunlar 20 milyarlık eğitim bütçesinin yerine geçmez.
- İnsan kaynaklı TQuAD-2018/THQuAD-2020 örnekleri özgün kaynakla eşleştirildi; cevap etrafından metin kesilmedi. 11.078 eğitim, 1.361 val, 2.026 test. QA test grupları temel eğitimin train/val ve QA train verisinde ortak 64 kelimelik pencere açısından kontrol edildi.
- QA verisi yalnızca okuma-anlama içindir. Genel asistanlık için yeterli olduğu işaretlenmedi. Eski Codex tarafından yazılmış 32 örnek yeni veriye katılmadı.
- Kimlik belgesinin tamamı eğitime verilmedi; yalnızca kendi soru-cevap tablosundaki 15 örnek `data/v2/identity/train.jsonl` dosyasına çıkarıldı. Doğrulanmayan geçmiş Debian iddiası çıkarıldı. 1,012 milyar ifadesi yeni hedef mimari içindir. Bu örnekler genel SFT karışımına henüz eklenmedi; yapay çoğaltma yapılmadı.

## Gerçek eğitimi engelleyen koşullar

Bu ortam: 2 CPU kotası, 8 GiB RAM, **GPU yok**, yaklaşık 4 GiB boş disk.
Plan: 20 milyar hedef token, en az 10 milyar farklı eğitim tokeni ve en fazla iki veri geçişi. Bu bir mühendislik bütçesidir; genel zekâ garantisi değildir.

Başlangıç donanım önerisi: bir CUDA/BF16 80 GiB GPU, 64 GiB sistem RAM'i, en az 200 GiB disk. Ön kontrol en az 32 GiB boş VRAM, 32 GiB sistem RAM'i ve **veriler yüklendikten sonra** 64 GiB boş disk ister. Kesin tepe bellek ve hız GPU üzerinde ölçülmelidir. FP32 parametre/gradient/Adam durumları tek başına yaklaşık 16,2 GB'tır; aktivasyon ve geçici alan buna eklenir.

Bu ortamda iki üretim eğitimi komutu da gerçekten çalıştırıldı ve ön kontrolde durdu. Yeni bir küçük modeli asıl hedef yerine eğitme veya rastgele ağırlıkları MELA adıyla sunma yapılmadı. Kaynak: `reports/v2/launch-attempts.json`.

## Çalıştırma sırası

GPU sisteminde CUDA destekli PyTorch kurulduktan sonra:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-v2.txt
# CUDA'nın gerçekten kullanılabildiğini doğrulayın.
.venv/bin/python -m nextllm_v2.trainer --check
# En az 10B farklı tokenlik, aynı tokenizer ile paketlenmiş kaynak denetimli
# korpus ve yeni manifest hazır olmadan ön kontrol geçmez.
bash scripts/resume_v2.sh
```

Aynı komut son sağlam checkpoint'ten devam eder. Kontrol noktası ağırlık, optimizer, scheduler, RNG, tokenizer, kaynak manifesti, kod/runtime imzası ve veri konumunu içerir. Plan/veri/tokenizer/kod değişirse eski eğitim sessizce devam etmez. 100 adımda veya 300 saniye dolduktan sonraki ilk optimizer sınırında kayıt yapılır. SIGINT/SIGTERM aynı sınırda kaydeder; ani kesinti son sağlam kayda döner ve henüz kaydedilmeyen adımları tekrarlar. Son üç sağlam kayıt korunur. Bitmiş eğitim yeniden başlatılmaz.

CPU üzerinde küçük, geçici test modelleri yalnızca altyapı doğrulamasında kullanıldı. Kesintisiz çalışma ile kontrollü devamın ağırlık/optimizer/RNG eşitliği kontrol edildi; gerçek SIGKILL ile gradient birikimi ortasında kesinti testi de vardır. Bu, GPU üzerinde fiziksel elektrik kesintisi veya eğitilmiş 1B model başarısı testi değildir.

Temel eğitim bitince, önce val, ardından bağımsız test:

```bash
.venv/bin/python -m nextllm_v2.evaluation --checkpoint TAM_CHECKPOINT_YOLU --phase pretrain --split val --output reports/v2/pretrain-validation.json
.venv/bin/python -m nextllm_v2.evaluation --checkpoint TAM_CHECKPOINT_YOLU --phase pretrain --split test --output reports/v2/pretrain-evaluation.json
# Daha geniş insan kaynaklı asistan verisini hazırlayın; kimlik örneklerini
# ve çok turlu görevleri bilinçli bir karışımla ekleyip manifesti güncelleyin.
bash scripts/resume_v2.sh configs/v2/sft.json
.venv/bin/python -m nextllm_v2.evaluation --checkpoint SFT_CHECKPOINT_YOLU --phase assistant --split test --output reports/v2/assistant-evaluation.json
```

SFT başlangıcı tamamlanmış, aynı tokenizer/config ile eğitilmiş temel ağırlıkları ve bu ağırlıkların SHA256'sına bağlı bağımsız dil testi ister. Kalite eşikleri `configs/v2/gates.json` içinde eğitimden önce sabitlendi; başarısız sonuçları geçirmek için düşürülmemelidir. PPL ve dar QA testleri genel zekâ kanıtı değildir.

## MELA araçları ve sohbet

```bash
.venv/bin/python -m nextllm_v2.mela status
.venv/bin/python -m nextllm_v2.mela calc '(12+8)*3/2'
.venv/bin/python -m nextllm_v2.mela write not.txt 'Merhaba' --confirm-write
.venv/bin/python -m nextllm_v2.mela read not.txt
.venv/bin/python -m nextllm_v2.mela chat 'Merhaba'
```

İlk dört komutun araçları bağımsızdır. Dosyalar varsayılan `mela-workspace` içinde kalır; mevcut dosyanın üstüne yazılmaz. Araçlar yalnızca açık CLI komutlarıyla çağrılır; modelin ürettiği metin kendiliğinden kod veya araç çağrısı olarak yürütülmez. Doğal dille otomatik araç planlama henüz öğretilmedi.

Sohbet şu an anlaşılır hata verir: doğrulanmış V2 model yok. Registry `active: null` kalır. Geçerli üretim SFT ağırlıkları, ağırlığa/tokenizer'a/veriye bağlı geçmiş test raporu ve insan incelemesi sonrasında etkinleştirilir. İnceleme JSON'u `approved: true`, `reviewer`, `checkpoint_sha256` ve `evaluation_sha256` alanlarını taşır. İnsan incelemesi henüz yapılmadı; onay dosyası uydurulmadı.

```bash
.venv/bin/python -m nextllm_v2.registry --checkpoint SFT_CHECKPOINT_YOLU --evaluation reports/v2/assistant-evaluation.json --review GERCEK_INCELEME.json
```

Etkinleştirme sonrası sohbet geçmişi model SHA256'sıyla bağlanır. Bağlam dolunca en eski tam kullanıcı/asistan turları çıkarılır; son istek sessizce kesilmez. Uzun süreli anlamsal bellek ve internet/robotik entegrasyonu bu CLI'nin tamamlanmış özellikleri değildir.

## Dosyalar ve doğrulama

- Model ve eğitim ayarları: `configs/v2/`.
- Uygulama: `nextllm_v2/`; hazırlama/çalıştırma betikleri: `scripts/*v2*`.
- Veri kaynak, filtreleme ve SHA kayıtları: `data/v2/*/manifest.json`, `data/v2/raw/sources.json`.
- Testler: `tests/test_v2.py` ve mevcut testler; sonuçlar `reports/v2/tests*.log`.
- Korunan eski ağırlıklar: `reports/v2/legacy-preservation.json`; sonunda SHA256 eşitliği yeniden doğrulandı.

Bu hazırlığın kodu, ayarları, tokenizer'ı ve raporları GitHub deposunda; hazırlanmış veri paketi `packages/` altında ve bağlantısı [V2 hazırlık sürümünde](https://github.com/ulusluyz/NEXTLLM/releases/tag/v2-preparation-2026-12-03) yayımlanır. V2 paketi eski ağırlıkları ve eski deneme eğitimlerini içermez; yeni kaynakları, hazır temiz veri/token paketlerini, gerçek tokenizer'ı, ayarları ve raporları içerir. Ham Wikipedia indirmeleri tekrar indirilebilir kaynak URL/SHA kayıtlarıyla temsil edilir. Eski akademik/QA köken dosyalarının yeniden üretim için önceki çalışma alanından ayrıca korunması gerekir.

## Eğitim dışı çıkarım güncellemesi

- Soldan/sağdan padding için genel attention maskesi ve gerçek tokenlara göre RoPE pozisyonları eklendi. Maskeli cached chunk ve gradient checkpointing yolları da desteklenir.
- Farklı uzunlukta promptların tek batch içinde üretimi, satır başına EOS durdurma ve bağlam dolduğunda maskeli cache yeniden kurma eklendi.
- Beam search, log-olasılık/uzunluk puanlaması, beam ebeveynlerine göre KV cache yeniden sıralaması ve güvenli erken bitirme eklendi.
- V1/V2 checkpoint destekli üretim CLI'sine toplu prompt dosyası ve beam seçenekleri; MELA sohbet CLI'sine beam seçenekleri bağlandı.
- V2 SFT yolu padding maskesini modele iletiyor; yeni eğitim başlatılmadı.
- Yerel toplam doğrulama: 122 test. Paddingli/paddingsiz gradient referansı, tekli/toplu çıktı eşitliği, cache açık/kapalı eşitliği, tüm olası yollarla beam puanı karşılaştırması ve CLI testleri dahil.

Bu güncelleme büyük modelin eğitimini tamamlamaz; encoder veya cross-attention eklenmesini gerektirmez. GPU üzerinde performans ve dil yeteneği doğrulaması ayrı işlerdir. Önceki hazırlık arşivi sabit kalır; güncel kod Git dalındadır.

## Son inceleme düzeltmeleri

RMSNorm decay grubu, fiziksel RAM ön kontrolü, EOS→BOS loss/perplexity maskesi ve arşivin Git LFS'e geçişi uygulandı. Önceki optimizer grupları veya kod imzası değiştiğinde exact resume sessizce sürmez. Güncel toplam doğrulama 137 CPU testidir; [ayrıntılar](REVIEW_FIXES.md). Eski arşiv blob'u Git geçmişinde korunur; depo geçmişi küçültülmüş sayılmaz.

## Olmo 3 uyarlaması — 4 Aralık 2026

Ai2'nin açık veri aşamalarının 1B/Türkçe öncelikli uyarlaması `configs/olmo3` altında; kaynak, veri, native DPO/sayısal RLVR ve sınırlamalar [OLMO3_ADAPTATION.md](OLMO3_ADAPTATION.md) içinde açıklanır. Mevcut 4096 config'i korunur, 8192 yalnızca ayrı bir aşama hedefidir. Önizleme verileri üretime uygun değildir; gerçek 1B eğitim yapılmadı. Toplam yerel doğrulama 158 test.
