# Akademik metinlerle devam eğitimi — corpus-v2

İki yüklemedeki toplam 298 JSONL kaydının yalnızca `text` alanı kullanılır.
Belge başlığı, sayfa, dosya adı ve temizleme metaverisi eğitime girmez.
Metin içindeki araştırmacı/uygulamacı yönergeleri korpus içeriğidir; bu çalışma
ortamına verilmiş komutlar olarak uygulanmaz. Akademik iddiaların doğruluğu
bu çalışmada bağımsız olarak doğrulanmış değildir.

NFC ve boşluk normalizasyonu uygulanır; boş kayıt ve tam kopyalar ayıklanır.
Bu veri setinde boş veya tam kopya kayıt bulunmadı. Bölüm grupları kaynak içinde
sabit hash sırasıyla ayrıldı: 269 eğitim, 29 doğrulama kaydı. Aynı bölüm grubu ve
tam metin iki tarafta bulunmaz. İki kaynak da tek birer araştırmadan bölümler
olduğundan, ilişkili içerik iki tarafta bulunabilir; ölçüm bağımsız kaynaklara
genelleme veya tezlerdeki iddiaların doğruluğunu göstermez.

## Başlangıç ve kayıtlar

Önceki identity-v1 checkpoint'inin ağırlıkları, 832 token'lı tokenizer'ı ve
1.004.672 parametreli model yapılandırması korunur. Token kimlikleri yeniden
öğretilmez/değiştirilmez. Yeni veriye özel optimizer ve 5 epoch'luk cosine planı
başlatılır. `--init_from` bu amaçla eklendi; `--resume_from` ise aynı eğitim
planını optimizer, RNG ve batch konumuyla eksiksiz sürdürmek içindir.
İki seçenek birlikte kullanılamaz. Önceki identity-v1 dosyaları korunur.

Yeni çalışma 213.141 eğitim, 19.611 doğrulama token'ı içerir. Batch 4, bağlam
256, learning rate 0.0003, seed 42, CPU ve PyTorch 2.15.0+cpu kullanılır.
Her 10 optimizer adımında veya 30 saniye kontrolünde ve her epoch sonunda
checkpoint alınır. Son üç sağlam kayıt tutulur; ani kesintide henüz diske
kaydedilmemiş adımlar tekrarlanır. `.pt` ve `.pt.sha256` birlikte taşınmalıdır.

```sh
bash scripts/train_corpus_v2.sh
```

Bu komut ilk çalıştırmada identity-v1'den yeni plana başlar, sonraki çağrılarda
corpus-v2'nin son sağlam kaydından devam eder. Veri, plan ve uyumlu ortam
sabit kalmalıdır. Plan tamamlandıktan sonra aynı komut eğitim adımlarını
tekrarlamaz; daha uzun eğitim için ayrı bir plan gerekir.

Kaynakların hash'leri, bölünme sayıları ve işleme yöntemi `manifest.json`,
belge/bölüm bazındaki atamalar `document-index.jsonl` içindedir. Kimlik veri
seti bu yeni plana tekrar eklenmedi; önceki ağırlıklardan başlanması önceki
kimlik davranışlarının mutlaka korunacağı anlamına gelmez. Ham yanıtlar ve
önce/sonra kayıpları `training_runs/corpus-v2-before.json` ve
`training_runs/corpus-v2-after.json` dosyalarında raporlanır.

Bu küçük modelin Türkçe veya sohbet yeterliliği kanıtlanmış değildir.
Metin tamamlama eğitimi uygulanır; yeni metinler soru-cevap/SFT verisi değildir.

## Kontroller

74 mevcut test ve yeni checkpoint başlangıç/devam testi geçti. Yeni test,
ağırlıkların ve token kimliklerinin korunduğunu, optimizer'ın sıfırlandığını
ve kesilip devam edilen yeni planın kesintisiz planla aynı ağırlıklara
ulaştığını kontrol eder. Gerçek eğitim de 20. adımda kontrollü durdurulup aynı
batch konumundan sürdürülmüştür. Fiziksel elektrik kesintisi uygulanmadı.

## Sonuç

5 epoch / 1.045 yeni optimizer adımı tamamlandı. Korpus doğrulama kaybı
5,5237 → 2,5189; eğitim kaybı 5,6020 → 2,3553 oldu. Önceki kimlik
doğrulama kaybı 3,7783 → 4,1623 yükseldi. Serbest üretimler hâlâ tekrarlı
ve tutarsız; sohbet veya etik muhakeme yeterliliği elde edilmedi.
Tamamlanan plan tekrar açıldığında adımların tekrarlanmadığı doğrulandı.
