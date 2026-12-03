# İnceleme bulgularının düzeltilmesi

Paylaşılan 95 testlik özet ilk hazırlık sürümünü anlatıyordu. İnceleme başladığında güncel dalda padding, toplu üretim ve beam search ile 122 test vardı. Bu düzeltmelerde eklenen testler gerçek 1B eğitimi veya dil başarısı testi değildir.

## 1. RMSNorm ve optimizer

Ortak `optim.adamw_groups` yordamı, 1 boyutlu norm/bias parametrelerini `weight_decay=0.0` grubuna, matrisleri yapılandırılan decay grubuna ayırır. Paylaşılan embedding/LM head ağırlığı bir kez eklenir. V2 temel/SFT eğitimi ile önceki çekirdek ve SFT deneme betikleri aynı yordamı kullanır.

Sıfır gradient ile gerçek bir AdamW adımında normların değişmediği ve matrislerin beklenen oranda decay aldığı test edilir. Eski tek gruplu optimizer durumunu iki gruba sessizce yüklemeyiz: exact resume açık hatayla reddedilir. Gerekirse eski ağırlıklarla yeni bir dizinde `train.py --init_from ...` başlatılabilir; bu yeni optimizer planıdır. Eski checkpoint dosyaları değiştirilmez. V2 kod/runtime imzası da uyumsuz devamı engeller.

## 2. Fiziksel RAM

Linux `/proc/meminfo` üzerinden fiziksel toplam ve kullanılabilir RAM ölçülür; yoksa `os.sysconf` sayfa ölçümlerine geçilir. Cgroup v2/v1 sınırı varsa fiziksel belleğin daha düşük sınırı kullanılır; cgroup kullanımı da kalan kapasiteyi sınırlar. Cgroup olmayan veya `memory.max=max` fiziksel sunucular kontrol dışına çıkmaz.

Toplam/kullanılabilir RAM bilinmiyorsa veya minimumun altındaysa üretim ön kontrolü başarısız olur. Belleğin dolu olması da ayrıca kontrol edilir. Bu kontrol donanım tahminidir; GPU tepe bellek performans ölçümü değildir.

## 3. EOS → BOS loss ve perplexity

`PackedDataset`, `(girdi == EOS) ve (hedef == BOS)` konumunda hedefi `-100` yapar. Belgenin sonundaki EOS'un öğrenilmesi korunur; maskenin giriş tokenlarını değiştirmemesi için hedef ayrı kopyalanır. Aynı dataset politikası temel eğitim ve bağımsız dil değerlendirmesinde kullanılır.

Perplexity payına yalnızca geçerli hedeflerin cross-entropy toplamı, paydasına yalnızca geçerli hedef sayısı girer. Hedef sayısı sınırı da maskelenmemiş hedefler üzerinden uygulanır. Tamamen maskeli microbatch tek başına optimizer/weight-decay adımı oluşturmaz.

`tokens_seen` ve 20B token bütçesi **giriş akışında işlenen token sayısıdır**; `loss_targets_seen` gerçekten loss'a katılan hedef sayısını ayrı tutar. Gradient ortalaması geçerli hedef sayısıyla yapılır. Bu ayrım scheduler/bütçe ve en fazla iki veri geçişi planının anlamını korur. Belge sınırını maskelemek, belgeler arasında attention'ı yalıtmak anlamına gelmez; bu değişiklik loss hedeflerine uygulanır.

Mevcut akışta eğitimde 40.754, val'de 3.411 ve testte 3.612 EOS→BOS geçişi vardır. Ham token dosyaları/tokenizer yeniden yazılmadı; SHA256'lar aynı kaldı. Manifest politika ve sayım alanlarıyla genişletildi.

## 4. Arşiv yönetimi

95 MB arşiv Git LFS sunucusuna yüklendi; güncel Git ağacı küçük bir LFS pointer içerir. İndirme talimatları [packages/README.md](packages/README.md) içindedir. İçerik SHA256'sı korunur.

**Eski Git geçmişindeki blob kaldırılmadı.** Kaldırmak geçmişi yeniden yazıp force-push yapmayı gerektirir; mevcut commit ve etiketleri koruduk. Bu nedenle eski geçmişin disk boyutu küçülmüş gibi sunulmaz. Güncel ve sonraki sürümlerde arşiv LFS üzerinden yönetilir.

## Doğrulama

Norm decay, tied-weight tekilliği, fiziksel/cgroup/sysconf RAM yolları, bilinmeyen RAM'in reddi, sınır maskesi, bağımsız perplexity referansı, maskeli veriyle kesinti/devam ve tamamen maskeli microbatch testleri eklendi. Tam sonuç `reports/v2/review-fixes-tests.log`, bulgu raporu `reports/v2/review-fixes.json` içindedir.

Üretim eğitimi başlatılmadı. GPU, yeterli RAM/disk, geniş korpus, temel eğitim ve SFT gereksinimleri devam ediyor. Yazılım testleri dil/muhakeme başarısı kanıtı değildir.
