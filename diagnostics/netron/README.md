# NEXTLLM — Netron ve sayısal tanı

İncelenen kayıt: drive-v3, 18.935. adım; SHA-256:
`a8906d37773579c8d1269e948cecfbe8af0552f9fd81e94b30481af54241a6ac`.

## Sonuç

Netron'da ONNX grafiği açıldı; embedding/attention/MLP/normalizasyon düğümleri
ve son LM head → logits bağlantısı görüldü. Model özelliklerinde kaynak adımı,
hash'i, 1.004.672 parametre ve tiny yapılandırması doğrulandı.
Ekran görüntüleri bu klasörde bulunur. Netron yalnız grafiği görselleştirir;
konuşma veya doğruluk puanı vermez.

Bu incelemede ağırlık yükleme, dikkat hesabı veya cache kaynaklı belirgin bir
çıkarım hatası bulunmadı. Bu sınırlı kontroller bütün kodun hatasızlığını veya
tek bir kesin nedensel açıklamayı kanıtlamaz. Kullanılan kapasite ve eğitim
hedefi, güvenilir sohbet beklentisini desteklemiyor.

## Gerçek model

- 1.004.672 parametre; 4 Transformer bloğu, hidden size 128.
- 4 attention/KV head; SwiGLU intermediate 344.
- Bağlam 256 token; byte destekli 832 token'lık tokenizer.
- Bu, şartnamede anılan yaklaşık 1 milyar parametreli model değildir.
- Tokenizer metinleri kayıpsız kodlayabiliyor; 832 token bilinmeyen karakterlerin
  temsil edilemediği anlamına gelmez. Bu sözlük ilk küçük kimlik verisinden kaldı.

## Kontroller ve sınırlar

| Kontrol | Gözlem |
| --- | --- |
| Checkpoint strict load | Eksik/fazla anahtar yok; tüm ağırlıklar finite |
| Öğrenme oldu mu? | Önceki corpus-v2 kaydına göre 39 parametre tensörü değişmiş |
| Attention | Dört bloğun SDPA çıktısı açık QK/softmax/V referansıyla uyuşuyor; en yüksek fark < 4e-8 |
| Causal mask | Gelecek token'ları değiştirmek önceki çıktıların hiçbirini değiştirmedi |
| KV cache | Soru ve pencere taşması durumunda cache açık/kapalı aynı greedy token'ları üretiyor |
| Tokenizer | Türkçe, rol etiketleri, sayılar ve yabancı karakter örneklerinde tam round-trip |
| Eğitim verisi | Tam 19.389.213 train ve 1.017.799 validation token'ı tekrar kodlandı; iki hash de kayıttakiyle eşleşti |
| ONNX | Checker başarılı; 1/7/32/128/256 uzunluklarında PyTorch ile aynı argmax token'ları; en yüksek logit farkı yaklaşık 2,10e-5 |
| Öğretmen zorlamalı doğrulama örneği | Sabit seed ile seçilen 64 parçada 65.952 hedef token, loss 1,9674, perplexity 7,15, token top-1 doğruluğu %52,12 |

Son satırda model kendi önceki hatalarını değil **gerçek önceki token'ları**
görür. Bu sayı soru-cevap, sohbet veya muhakeme başarısı değildir. Serbest
üretimin tekrara sapması bu ölçümle çelişmez. Sekiz nitel soru denemesinin
ham cevapları ayrıca `drive-v3-final-questions.json` dosyasına kopyalandı.

## Eğitim beklentisi neden karşılanmadı?

1. CPU denemelerinde seçilen tiny mimari, hedeflenen yaklaşık 1 milyarlık
   sürümün yaklaşık binde biri ölçeğindedir. Parametre sayısı tek başına
   sonucu açıklamaz, fakat bu deney büyük model eğitimi olarak yorumlanamaz.
2. İlk kimlik verisi yalnız 60 soru-cevaptı; bu ilk denemede de güvenilir
   kimlik/konuşma başarısı elde edilmemişti. Sonraki iki korpusta
   `Kullanıcı:` / `Asistan:` çiftleri yok; eğitim hedefi düz metindeki bir
   sonraki token'ı tahmin etmekti. Asistan cevabına özel SFT loss maskesi yoktu.
3. Son büyük korpus akademik ve çok dilli, OCR kusurları da içeriyor. Bir
   kez geçilen bu korpus kaliteli sohbet yönergelerinin yerini tutmuyor.
4. Eğitimden önce akıcı Türkçe veya talimat takibi öğrenmiş hazır bir temel
   model kullanılmadı. Metin miktarı ve azalan loss tek başına konuşma
   yetkinliği garanti etmez.

## Sonraki adım önerisi

Yeni uzun eğitime geçmeden, ayrı bir deneyde küçük ve temiz soru-cevap
setini öğrenebildiği ve ayrı sorulara anlamlı yanıt verebildiği gösterilmeli.
Rol biçimi, BOS/EOS ve yalnız yanıt token'larına uygulanan kayıp için kontrollü
bir SFT akışı gerekir. Genel dil yeteneği henüz yoksa küçük kimlik SFT'si
tek başına bunu sağlayamaz; kapasite, dil verisi ve değerlendirme birlikte
planlanmalıdır. Bu tanı sırasında yeni eğitim yapılmadı ve ağırlıklar değişmedi.

## ONNX dosyası hakkında

`NEXTLLM-drive-v3.onnx`, kaynak checkpoint'in **eval / cache'siz ileri geçiş**
aktarımıdır. ONNX karmaşık sayılı RoPE işlemini taşımadığı için yalnız export
kopyasında aynı cos/sin hesabı kullanıldı. Orijinal model ve checkpoint
değiştirilmedi. Bu dönüşümün ve ONNX Runtime'ın eşdeğerliği ayrı ölçüldü;
boş/256'dan uzun girişler veya KV-cache grafiği bu export'un kapsamı değildir.

`export-checks.json` ve `runtime-checks.json` ayrıntılı sayısal sonuçlardır.
Yeniden üretim script'leri paketin `scripts/` klasöründedir ve NEXTLLM kaynak
kodunun yanında, aynı bağımlılık ortamında çalıştırılmalıdır.

Kullanılan araçlar: Netron 9.3.8, ONNX 1.23.2, ONNX Runtime 1.32.0,
PyTorch 2.15.0+cpu. Netron yerel makinede çalıştırıldı; model üçüncü taraf
bir web sitesine yüklenmedi.
