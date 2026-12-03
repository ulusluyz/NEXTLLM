# Küçük asistan-cevabı SFT deneyi

Bu deneyden önce mevcut drive-v3 modelinin yalnız `model_state_dict` ağırlıkları
Google Drive'a yüklendi ve geri indirilerek SHA-256 eşitliği doğrulandı.
Drive dosyası optimizer/tokenizer/config içermez. Eski tam checkpoint ve bu
bilgiler yerelde korunur. Yükleme kaydı `training_runs/weights-only-backup.json`.

## Amaç ve veri

Küçük model verilen soru-cevap örneklerini öğrenebiliyor mu ve yeni sorulara
ne kadar aktarabiliyor? 32 elle hazırlanmış kısa eğitim sorusu, 12 ayrı soru
kullanıldı. Yeni soru listesi eğitim başlamadan sabitlendi; birebir soru
örtüşmesi yok. Aynı kavram/cevapları sorgulayan parafrazlar da var; bağımsız
veya geniş bir yetenek benchmark'ı değildir. 12 soruluk liste gelişim sırasında
loss için de ölçüldü; bu nedenle bütünüyle kör bir test seti olarak görülmemeli.
Genel yetenek için ayrıca görülmemiş, bağımsız bir sonraki değerlendirme gerekir.

Kaynak: son drive-v3 checkpoint'i (18.935 adım). Yeni model ayrı
`checkpoints/sft-probe` klasöründe tutuldu. Orijinal ağırlıklar değiştirilmedi.
32 örnek için CPU'da 200 epoch / 1.600 yeni adım planlandı ve tamamlandı.
Bu, genel korpus üzerinde 200 epoch eğitimi değil; yalnız küçük 32 örneğin
tekrarıdır. Her epoch 345 cevap/EOS hedefi, toplam 69.000 cevap hedefi görüldü.

## Öğrenme biçimi

Girdi: BOS + `Kullanıcı: soru Asistan:` + boşluk/cevap + EOS.
Yalnız cevap token'ları ve EOS için next-token cross entropy hesaplanır.
Soru ve padding token'larının hedefleri -100 ile maskelenir. İlk cevap
hedefi son soru token'ının çıktısından tahmin edilir. Örnekler birbirine
birleştirilmez; padding batch içindeki en uzun örneğe göre yapılır.
Tokenizasyon sınırı ve bağlam uzunluğu doğrulanır; sessiz truncation yoktur.
Tokenizer ve model boyutu korunur. CPU AdamW LR 0.001, weight decay 0.01,
cosine planı ve seed 42 kullanılır.

## Sonuç

Önce: eğitim soruları 0/32, ayrı sorular 0/12 referansla eşleşme.
Sonra: eğitim soruları 32/32, ayrı sorular 3/12 referansla eşleşme.
Asistan-cevabı loss'u eğitimde 3.7366 → 0.000142; ayrı sorularda
4.2854 → 1.0802 oldu.

Birebir ölçüm, yalnız baş/son boşluk, ASCII noktalama ve büyük/küçük harfi
normalize eder; doğru parafrazları kaçırabilir. Örneğin “Kullandığın dil
modelinin ismi nedir?” sorusuna “NEXT LLM dil modelinin adıdır.” cevabı
anlamca doğrudur ama referans `NEXT LLM.` olduğundan otomatik eşleşmeye girmez.
Bu ek doğru yanıt dahil basit manuel incelemede 4/12 doğru bulundu; diğer
sorularda belirgin hatalar var. Otomatik skor dosyası bu nedenle değiştirilmedi.

Model gördüğü cevapları ezberleyebiliyor. “Adın ne?” → “MELA.” öğrenilirken,
“İsmin nedir?” → “Hayır. Bunun için uygun araç ve yetki gerekir.” yanıtı verdi.
Bu, geniş bir sohbet veya genel zekâ başarısı değildir; yeni sorulara aktarım
henüz zayıftır. Yeni veri eklemeden önce bu sınırlılık açıkça kayda geçirildi.
Ham cevaplar `training_runs/sft-probe-before.json` ve `sft-probe-after.json`.

## Checkpoint ve devam

```sh
bash scripts/train_sft_probe.sh
```

Kayıt yoksa drive-v3 ağırlıklarından yeni plana başlar; kayıt varsa kendi
planını sürdürür. Kayıtların optimizer, scheduler, RNG, tokenizer, config,
veri hash'leri, epoch/batch konumu dahil tüm durumu vardır. Her 10 adımda,
30 saniye sınırında ve epoch sonunda kayıt alınır; son üç sağlam kayıt tutulur.
`.pt` ve `.pt.sha256` birlikte taşınmalıdır. Tamamlanan plan tekrar çalıştırılmaz.
Başka bir plan için yeni klasör kullanın. Resume veri/plan/ortam değişikliğini
reddeder; bu kontrolü kaldırarak yeni veriyle devam etmeyin.

İki anlamlı test geçti: cevap/soru/padding maskesi ile gradyanlar; dropout
kullanılan küçük modelde epoch ortasından devamın kesintisiz eğitimle bit
seviyesinde aynı olması. Gerçek deney de 20. adım / epoch 2 / batch 4'te
durdurulup sürdürüldü. Tamamlanmış planın yeniden çağrılması ek adım üretmedi.
Fiziksel güç kesintisi test edilmedi.

Değerlendirme cevapları modelin girdisine konmaz; greedy üretim yalnız soruyu
görür ve en çok 48 yeni token üretir. EOS mekanik olarak görünür cevap metninden
çıkarılır; ham metin de ayrıca saklanır.

```sh
.venv/bin/python scripts/evaluate_sft_probe.py \
  --checkpoint checkpoints/sft-probe/CHECKPOINT_ADI.pt \
  --output training_runs/sft-probe-evaluation.json
```

Yeni SFT ağırlıkları Google Drive'a ayrıca yüklenmedi. Önceki Drive yedeği
SFT öncesi sürümü içerir. GitHub'a bu deneyde gönderim yapılmadı.
