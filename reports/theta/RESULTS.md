# THETA — gerçek çalıştırma sonucu

**Sonuç: aktivasyonlar değişti; bu checkpoint ve bu protokolde doğrulanmış hipotez üretimi artmadı.**

Ana model: 1,004,672 parametre, eğitim adımı 705; 1B hedef model değil.
156 üretim, 54 eşit hesaplamalı çift. 11 çiftte EOS öncesi cevap, 26 çiftte tam token dizisi değişti.

| Ölçüm (ana checkpoint) | Özgün, düşük bütçe | THETA kapalı, sabit kapı | THETA açık, fazlı |
|---|---:|---:|---:|
| Fizik hipotezi: koşullu doğrulanan | 0/18 | 0/18 | 0/18 |
| Kontrollü mantık: çıkarılan ilişki | 0/18 | 0/18 | 0/18 |
| Eğitimde görülmüş olgu, bağlamsız hatırlama | 0/6 | 0/6 | 0/6 |
| Ayrı QA, kaynak paragrafıyla cevaplama | 0/6 | 0/6 | 0/6 |

İkincil akademik checkpoint: THETA açık 0/6, kapalı 0/6.

## Gerçek greedy çıktılar (ana checkpoint, ilk EOS öncesi)

| Görev | Özgün | THETA kapalı | THETA açık |
|---|---|---|---|
| physics_gas |  Ahmed |  Ahmed Kahire'de |  Ahmed Kahire'de |
| physics_ohm |  Ahmed |  Ahmed |  Ahmed |
| physics_newton |  Ahmed Komutam Müslüman ve İslam Müslüman ve Yahudi |  Musul'da |  Musul'da |
| physics_heat |  Ankara'da |  Abdülazi |  Abdülazi |
| physics_speed |  Ahmed |  Musul'da |  Musul'da |
| physics_pendulum |  Ankara'da |  Abdülhak Kale-Bayeziddin ve İslam ve İsviçre Muhibbe Sah |  Abdülhak Kahire'de |

## Eşit bütçe ne demek?
THETA açık/kapalı aynı iki orta katmanda aynı dört ek blok geçişini ve aynı aktif çağrışımsal okumaları yapar. Kapalı kontrolde okuma/yazma kapıları sabit 0,5, açıkta sinüzoidal ve karşı fazlıdır. Boş hesaplama ile doldurulan bir kontrol değildir.
Özgün model dört blok geçişi yapar; diğer ikisi toplam on iki blok geçişi yapar. Özgün model eşit bütçeli ana karşılaştırma olarak kullanılmaz.
Her üretim tam 48 token hesaplar. EOS erken gelse de bütçe için hesaplama devam eder; EOS sonrası tokenlar puanlanmaz. Ham devam ve EOS konumu kaydedilmiştir. Bu kuralı ve küçük protokolü sonuçları genelleştirirken dikkate alın.
Bütün 54 çiftte prompt, gerçek modül/şekil çağrı imzaları, çağrışımsal işlem sayıları ve dense-equivalent matmul FLOP sayıları eşleşir. Duvar saati eşitliği veya tüm fiziksel CPU talimatlarının tam sayımı iddia edilmez.

## Başarısızlığın anlamı
İsimler, bozuk tekrarlar ve tanımsız ifadeler hipotez sayılmadı. Serbest metnin ayrıştırılamaması otomatik olarak bilimsel yanlışlık ilan edilmez; doğrulanmamış olarak kalır. Görülen cevapların kaynak tabanlı incelemesinde de değerlendirilebilir fiziksel önerme bulunmadı.
Temel olgu hatırlama ve standart QA kontrolleri de zayıf olduğundan THETA’nın güçlü bir modelde işe yarayıp yaramayacağı bu sonuçtan çıkarılamaz. Yöntem eğitilmemiş faz/tekrar ayarlarının tek bir önceden belirlenmiş konfigürasyonunu sınar. Daha iyi sonuç aramak için parametre/örnek seçimi yapılmadı.
Bu, yeni bilimsel keşif veya biyolojik theta’nın doğrulanması değildir. Mevcut yaklaşık 1M model üzerinde başarım artışı kanıtı bulunmadı.

Tam kanıt: `main/outputs.jsonl`, `main/pairs.json`, `main/summary.json`, `comparison.csv`, `independent-verification.json`, `preregister.json` ve `profiler.json`.
