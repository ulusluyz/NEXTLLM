# Hugging Face özgün Türkçe kayıtları — temiz alt küme

## Kaynak ve seçim

İndirilen Hugging Face deposu:
https://huggingface.co/datasets/asparius/TurHistQuAD
Sabit revizyon: `2a2b8ddecf1189f530676244d0751e1d0a569e03`.
`train.json` ve `test.json` toplam 15.551 kayıt içeriyordu. Depo adına rağmen
bazı SQuAD kökenli/çeviri görünümlü kayıtlar da görüldü; tamamı doğrudan eğitime
verilmedi. TQuAD-2018 ve ENELPİ/THQuAD-2020'nin ayrı özgün kaynak dosyalarıyla
metin ve soru eşleşmesi arandı; cevap da bu özgün kaynakta bulunmak zorundaydı.

Özgün Türkçe kaynaklar:
- TQuAD / Teknofest 2018 Türk & İslam Bilim Tarihi soru-cevapları:
  https://github.com/TQuad/turkish-nlp-qa-dataset
- ENELPİ / THQuAD 2020 Osmanlı tarihi soru-cevapları:
  https://github.com/okanvk/Turkish-Reading-Comprehension-Question-Answering-Dataset
  Soygazi, Çiftçi, Kök, Cengiz, THQuAD, UBMK 2021, DOI:
  https://doi.org/10.1109/UBMK52708.2021.9559013

İkinci kaynak deposundaki MIT lisansı `LICENSE-THQuAD.txt` olarak korundu;
yayımlayanların özgün lisans ve atıf bilgileri değiştirilmedi. Bu belge üçüncü
kişilere ait alıntı kaynakları için yeni bir lisans verdiği iddiasında değildir.
Kaynak dosyalar Git blob hash'leriyle de kontrol edildi. Köken dosyalarının
listesi, URL/hash'ler ve HF indiriminin hash'leri `source-files.json` içindedir.

İncelenen diğer adaylardan SQuAD-TR ve instruction-turkish çeviri oldukları;
Marul-SFT-TR ve InstrucTurca sentetik oldukları için bu özgün kaynak seçiminde
kullanılmadı. Hugging Face'teki TQuADv1 ayrı aynası da incelendi; eğitim için
kaynak kontrolü yapılmış yukarıdaki aynadan gelen kayıtlar seçildi.
Bu deneyde Codex yeni soru, cevap, kimlik veya bilgi üretmedi.

## Temizleme ve kontrol

NFC, HTML entity ve boşluk temizliği uygulandı. Harf/sözcük veya tarihleri
tahminle düzeltmedik. Cevap kaynak bağlamında birebir bulunmalı; özgün kaynak
cevabıyla uyuşmalı. Boş/bozuk, olası iletişim bilgili, aşırı tekrarlı kayıtlar,
normalize edilmiş tekrarlar ve çelişen cevaplı çiftler elendi. Bütün tam
metin+soru+cevaplar gerçek tokenizer ile kontrol edildi; EOS dahil 256-token
bağlamına sığmayanlar elendi. Cevap çevresinden gold-bilgisiyle kesme yapılmadı.
Tam paragraflar korundu. Kayıp yalnız cevap/EOS token'larına uygulanır.

Son ayrım, normalize edilmiş makale başlığı grupları üzerinden sabit seed 42
ile yapıldı; aynı paragrafın farklı başlıkları birleştirildi. Başlık grubu,
normalize bağlam ve soru-bağlam anahtarı train/val/test arasında kesişmez.
Bölünme özgün yayımlanan benchmark bölünmesi değildir; bu deneyin türetilmiş
bölünmesidir. Test kayıpları eğitime veya hiperparametre seçimine verilmez.

- Eğitim: 939 kayıt (917 TQuAD-2018, 22 THQuAD-2020).
- Doğrulama: 88 kayıt (TQuAD-2018).
- Test: 131 kayıt (125 TQuAD-2018, 6 THQuAD-2020).

Ayrıntılı eleme sayıları `manifest.json`, elenen kaynak ID'leri/reason kodları
`exclusions.jsonl` içindedir. En büyük eleme nedeni mevcut modelin 256-token
sınırıdır; tüm kaynak veri setiyle eğitim yapıldığı iddia edilmez.
Örneklenen 12 kayıt metin-soru-cevap uyumu açısından ayrıca incelendi; bu
inceleme insan uzman doğrulaması değildir. Otomatik kontroller tarihsel iddiaların doğruluğunu veya her insan
sorusunun kusursuzluğunu garanti etmez; anlamca benzer tekrarlar kalabilir.
Türkçe soruların istediği yabancı özel ad veya Farsça yazım gibi özgün cevaplar
korundu; bu alanlar kaynak verinin parçasıdır.

## Eğitim planı

Başlangıç, kullanıcının akademik metinleriyle eğitilen drive-v3 kaydıdır.
Codex'in 32 soruluk sft-probe ağırlıkları veya verisi bu çalışmaya alınmaz.
Orijinal ağırlıklar korunur; çıktı `checkpoints/hf-native-sft` içine yazılır.
3 epoch, batch 4, LR 0.0003, CPU, aynı 1.004.672 parametreli model, aynı tokenizer.
Her 10 adım veya 30 saniye sınırında ve epoch sonunda checkpoint alınır; son
üç sağlam kayıt korunur. Aynı komut kesintiden son sağlam kayda devam eder:

```sh
bash scripts/train_hf_native.sh
```

Bu dar tarih/okuduğunu-anlama verisi genel asistanlık, araç kullanımı veya genel
zekâ veri seti değildir. Bu yetenekleri sağladığı iddia edilmez. Sonuçlar ayrı
sorularla, kaynak bağlamı verilerek ölçülür. Veri yedeği yalnız seçilmiş temiz
kayıtları ve raporları içerir; elenmiş/karışık ham korpusu eğitim klasörü gibi
sunmaz. Kaynak ham dosyalar yerel `raw/` altında değiştirilmeden tutulur.

## Tamamlanan çalışma ve sonuç

3 epoch / 705 optimizer adımı tamamlandı. Test grubu eğitime verilmedi.
131 test sorusunda başlangıç 0, eğitim sonrası 1 normalize tam eşleşme;
kelime F1 ortalaması %1,03 → %3,37. Cevap token'ları için öğretmen zorlamalı
test kaybı 2,9817 → 2,4034. 88 doğrulama sorusunda 6 tam eşleşme oldu.
Özel normalizasyonla hesaplanan bu skorlar resmî TQuAD/THQuAD benchmark
skoru değildir. Düşük test başarısı nedeniyle güvenilir soru-cevap veya
genel asistan yeteneği elde edildiği söylenemez. Ham çıktılar
training_runs/hf-native-before.json ve hf-native-after.json içindedir.
Eğitim 20. adımda durdurulup sürdürüldü; tamamlanmış plan tekrar çağrıldığında
ek adım üretmedi. Soru/padding loss maskesi ve tam devam testleri (2 test) geçti.
Yeni model yerelde paketlendi; Drive'a yüklenen dosya veri yedeğidir.
