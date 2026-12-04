# Değişiklik kaydı

## 2026-12-04 — Donmuş checkpoint üzerinde THETA deneyi

- Model ileri geçişine varsayılan kapalı, parametresiz ve yalnız inference için aktivasyon yeniden işleme girişi eklendi.
- Gerçek eğitilmiş ~1M checkpoint'ler meta skeleton + strict tensor assignment ile yüklendi; rastgele ağırlıkla model deneyi yapılmadı.
- Fazlı okuma/yazma ve aynı aktif hesaplamayı yapan sabit-kapılı kontrol; 156 üretim, 54 eşit matmul/modül şekil bütçeli çift çalıştırıldı.
- Kaynaklı fizik yasaları ve bağımsız sembolik doğrulama: hipotez/mantık başarısında artış görülmedi; ham başarısız çıktılar saklandı.
- Asıl checkpoint dosyaları/tensörleri korundu; 168 yazılım testi geçti. Bunlar modelin hipotez üretme başarısı değildir.

## 2026-12-04 — Olmo 3 kaynak ve aşama uyarlaması

- Ai2'nin resmî veri kartları/kodları incelendi; 10 gerçek kaynak dosyası sabit revision, boyut ve SHA256 ile doğrulandı.
- Türkçe içerik token oranı en az %80 olacak biçimde sınırlı Dolma/Dolci önizlemeleri ve karışımları hazırlandı; tam korpus veya üretim yeterliliği iddia edilmez.
- Temel→ara→uzun bağlam→SFT→DPO→sayısal RLVR aşama ayarları; doğrulanmış öncül checkpoint ve değerlendirme zorunluluğu eklendi.
- Donmuş referanslı native DPO ve on-policy grup göreli sayısal RLVR; optimizer/RNG/veri konumuyla devam testleri eklendi.
- Kendi tokenizer'ımız ve MELA kimliği korundu; Ai2 ağırlıkları ve token ID'leri aktarılmadı. Gerçek 1B eğitim başlatılmadı.
- Yerel doğrulama: 158 CPU testi. Veri önizleme paketi Git LFS ile yönetilir.

## 2026-12-03 — İnceleme düzeltmeleri

- Norm/bias parametreleri AdamW decay dışına alındı; tied ağırlıklar tekilleştirilir.
- Fiziksel RAM, sysconf ve cgroup v1/v2 toplam/kullanılabilir bellek ön kontrolleri eklendi; bilinmeyen kapasiteyle eğitim başlatılmaz.
- EOS→BOS hedefleri temel eğitim loss'u ve perplexity dışında tutulur; giriş token bütçesiyle loss hedef sayımı ayrı izlenir.
- Arşiv Git LFS'e taşındı; eski commit'ler ve içlerindeki blob korunur.
- 137 yerel CPU testi; gerçek 1B eğitimi yapılmadı.

## 2026-12-03 — Padding ve üretim desteği

- Decoder attention maskesi, soldan/sağdan padding ve maskeden çıkarılan RoPE pozisyonları eklendi; causal ve cache maskeleri birlikte uygulanır.
- Farklı uzunluktaki promptlar için gerçek toplu greedy/sampling üretimi ve satır başına EOS durdurma eklendi.
- Beam search; normalize log-olasılık sıralaması, cache ebeveyn yeniden sıralaması ve iyimser puan sınırıyla erken bitirme içerir.
- Üretim CLI'si V1/V2 checkpoint'lerini, toplu prompt dosyasını ve beam seçeneklerini destekler; MELA beam seçenekleriyle bağlandı.
- V2 SFT model çağrısına padding maskesi bağlandı. Parametre şekilleri ve eski checkpoint ağırlıkları korunur.
- Doğrulama: 122 yerel CPU testi; GPU/dil kalitesi eğitimi bu değişikliğin doğrulaması değildir.

## 2026-11-29 — Bağımsız NEXTLLM deposu

- Model çekirdeği, eğitim/kurtarma akışı, testler, CI ve MIT lisansı kopyalandı.
- Proje adı, CLI metinleri, model sınıfı (`NEXTModel`) ve Python seçim değişkeni
  (`NEXTLLM_PYTHON`) NEXTLLM için güncellendi.
- Kurulum adresi `ulusluyz/NEXTLLM` olarak değiştirildi; kaynak depoya çalışma
  zamanı bağımlılığı veya ortak Git geçmişi eklenmedi.
- Doğrulama: Linux / Python 3.12.14 / PyTorch 2.15.0+cpu ile 74 test geçti
  (24,55 saniye); eğitim betiğinin Bash sözdizimi kontrol edildi.

## 2026-11-24 — Çekirdek doğrulama ve kesintiye dayanıklı eğitim

Bu güncelleme ilk depodaki çekirdeğin doğruluk sorunlarını ve eğitim/kayıt akışını
düzeltir. Pretrained ağırlık veya eğitilmiş Türkçe model yayımlamaz.

### Düzeltilenler

- Küçük corpus'un tek tokene dönüşmesi; düşük frekanslı BPE birleşimleri ve
  boşluklar arasında sınırsız birleşme engellendi.
- `<unk>` ile padding ve padding hedefleri üzerinde loss; gerçek pad kimliği,
  `ignore_index=-100`, korunan son pencere ve token ağırlıklı metrikler eklendi.
- Eğitim/doğrulama için aynı örneğin kullanılması kaldırıldı; belge bazında ayırma,
  ayrı doğrulama dosyası ve tam belge kopyası kontrolü eklendi.
- Eksik son accumulation grubunun ölçeklenmesi, sabit 100 adımlık cosine plan ve
  AMP'nin atladığı adımlarda scheduler'ın ilerlemesi düzeltildi.
- Residual projeksiyonların her alt modülde yeniden başlatılması kaldırıldı.
- Yanlış corpus/tokenizer/checkpoint yolunda sessiz fallback kaldırıldı.
- Eğitimde gizli 64-token sınırı kaldırıldı; gerçek bağlam config'e kaydediliyor.
- Model boyutu etiketlerinin yaklaşık adlar olduğu ve gerçek sayılar belgelendi.

### Eklenenler

- Config/tokenizer/hash, optimizer, scheduler, scaler, RNG ve veri kimliği içeren
  bağımsız checkpoint paketleri; checkpoint-only üretim ve tokenizer uyuşmazlık hatası.
- v3 checkpoint: epoch ortası batch konumu, deterministik veri sırası, loss/token
  sayaçları ve global optimizer adımıyla devam.
- İlk adım öncesi, adım/süre bazında, epoch sonunda ve kontrollü duruşta kayıt.
- Dosya/klasör fsync, benzersiz dosya isimleri, SHA-256 yan dosyası, yarım/bozuk
  kayıttan önceki sağlam kayda dönüş ve yapılandırılabilir en az iki sağlam yedek.
- SIGINT/SIGTERM için accumulation sınırında kayıt; SIGKILL sonrası önceki kayıttan
  devam ve otomatik bırakılan OS eğitim kilidi.
- `--resume_from auto`, ayar/veri yolu geri yükleme, tamamlanan planı tekrar etmeme,
  `run_training.sh`, `--stop_after_step` ve `--stop_after_epoch`.
- Akış halinde corpus tokenizasyonu, bellek eşlemeli token'lar ve lazy dataset.
- SDPA, GQA uyumlu KV cache, cache'siz referans yoluyla eşdeğer pencere davranışı.
- EOS, boş prompt ve config/RoPE/örnekleme parametre kontrolleri.
- Bağımlılık dosyası, Ubuntu CPU CI ve kesinti/hata enjeksiyonu testleri.

### Yerel doğrulama

Linux / Python 3.13.5 / PyTorch 2.15.0+cpu ile 74 test geçti (22,13 saniye).
SIGINT/SIGTERM/SIGKILL gerçek alt süreçlerde uygulandı. Bu sonuç fiziksel elektrik
kesintisi veya gerçek GPU/AMP testi anlamına gelmez.

### Açık sınırlar

Son sağlam kayıttan sonraki yazılmamış ilerleme ani kesintide kaybolur. Checkpoint
iki dosyasıyla birlikte taşınır; aynı diskteki yedekler fiziksel disk yedeği değildir.
Fiziksel elektrik kesintisi, Windows, gerçek GPU/AMP ve büyük ölçekli dil kalitesi
doğrulanmadı. Yeni eğitim resume v3 ister; v2 paketleri yalnız yeterli config/tokenizer
varsa üretimde kullanılabilir. Ayrıntılar [README.md](README.md) içinde açıklanır.
