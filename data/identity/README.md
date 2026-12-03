# MELA / NEXT LLM kimlik verisi — küçük CPU denemesi

Kullanıcının kimlik ve davranış şartnamesinden seçilen ve düzenlenen 60 eğitim,
8 doğrulama soru-cevabı. Şartnamenin tamamı, başlıkları, planlama tablosu ve
4.500 örneklik hedef dağılımı modele verilmedi. JSONL dosyaları okunabilir kayıt,
TXT dosyaları mevcut eğitim motorunun doğrudan girdisidir. Kimlik bilgileri
kullanıcının beyanıdır; geliştirici özgeçmişi bağımsız olarak doğrulanmadı.

## Düzeltilen bilgiler

- 1,012 milyar parametre sabit bir özellik olarak öğretilmedi. Bu çalışmada
  gerçekten kullanılan tiny model 1.004.672 parametre içeriyor.
- Debian 13 doğrulanmış geliştirme ortamı olarak öğretilmedi.
- Hedef yetenekler mevcut yeteneklerden ayrıldı.
- Kod deposunun MIT lisansı diğer MELA bileşenlerine genellenmedi.
- Orijinal dağılım tablosu toplamı 4.400 değil 4.500; bu tablo eğitim verisi değil.

## Çalıştırma ve kesinti sonrası devam

Depo kökünden, README'deki bağımlılık kurulumundan sonra:

```sh
bash scripts/train_identity.sh
```

Aynı komut, klasör boşsa başlar; kayıt varsa aynı planın son sağlam kaydından
sürdürür. 40 epoch tamamlanmışsa yeniden eğitim yapmaz. Daha uzun bir plan için
bu tamamlanmış çalışmanın `--epochs` değerini değiştirerek devam etmek mevcut
motor tarafından desteklenmez; yeni bir eğitim planı gerekir.

Kayıt aralığı: en çok 10 optimizer adımı veya 30 saniye; kontrol yalnız adım
sınırında yapılır. Ayrıca her epoch sonunda kayıt alınır. Son üç sağlam kayıt
korunur. SIGINT/SIGTERM kontrollü kayıt ister; SIGKILL/güç kesilmesi gibi ani
kesintilerde son sağlam kayıttan sonraki yazılmamış adımlar tekrar edilir.
Fiziksel güç kesintisi bu çalışmada uygulanmadı. Bulut ortamının silinmesine
karşı paketi ayrıca indirmek gerekir.

Her `.pt` dosyası `.pt.sha256` yan dosyasıyla birlikte tutulmalıdır. Config,
tokenizer, optimizer, scheduler, RNG ve batch konumu checkpoint'e dahildir.
Devam ederken eğitim/doğrulama verilerini, CPU cihaz türünü ve eğitim planını
aynı tutun. Taşınan pakette komut yolları açıkça verildiğinden veriler depo
köküne göre bulunur; uyumlu Python/PyTorch sürümü kullanılmalıdır.

## Gerçekleştirilen çalışma

CPU / Python 3.12.14 / PyTorch 2.15.0+cpu, 40 epoch, 120 optimizer adımı,
2.493 eğitim ve 415 doğrulama token'ı. Önce 20. adımda kontrollü durduruldu;
epoch 6 / next_batch 2 konumundan devam edildi ve plan tamamlandı.

- Başlangıç eğitim kaybı: 6,8042; son eğitim kaybı: 2,4647.
- Başlangıç doğrulama kaybı: 6,8016; son doğrulama kaybı: 3,7783.
- Soru-cevap denemeleri hâlâ anlamsız/tekrarlı çıktı üretiyor; güvenilir kimlik,
  Türkçe konuşma veya davranış uyumu elde edilmedi.

Bu çalışma pretrained bir modelin kişilik fine-tuning'i değildir. Sıfırdan
başlayan küçük modelde seçilmiş soru-cevap metinleriyle next-token eğitimi
uygulandı; yalnız asistan cevaplarına loss maskesi uygulanmıyor. Küçük kimlik
verisi genel dil ön eğitiminin yerini tutmaz. Loss azalması kişilik öğrenildiğini
kanıtlamaz. Ham çıktılar `training_runs/identity-v1-evaluation.json` içindedir.

Değerlendirmeyi tekrar üretmek için:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/evaluate_identity.py
```
