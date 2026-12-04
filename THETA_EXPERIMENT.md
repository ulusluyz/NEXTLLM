# THETA — mevcut eğitilmiş NEXT LLM üzerinde gerçek deney

**Sonuç: THETA aktivasyonları değiştirdi; bu checkpoint'lerde, bu sabit protokolde doğrulanmış hipotez üretimi artmadı.** Tam sonuç ve gerçek karşılaştırmalı çıktılar [raporda](reports/theta/RESULTS.md).

## Kullanılan model ve koruma

Ana model, mevcut en son asistan dalı `checkpoints/hf-native-sft/checkpoint_e000003_b00000000_s000000000705_1796017700782253626.pt`: **1.004.672 parametre, 4 katman, hidden 128, vocab 832, 256 bağlam**. Bu, henüz eğitilmemiş 1B hedef model değildir. SHA256:

```text
39156a20e17aeebf2261b0d113fef1d012e00750407d5179395dea9216431630
```

İkincil kontrol, gerçek akademik korpus eğitimi tamamlanmış `drive-v3` adım 18.935 checkpoint'idir:

```text
a8906d37773579c8d1269e948cecfbe8af0552f9fd81e94b30481af54241a6ac
```

Model önce meta cihazında yalnızca şekillerle kurulur. **Bütün öğrenilmiş tensörler checkpoint'ten strict olarak atanır; eksik ağırlık rastgele doldurulmaz.** RoPE'nin öğrenilmeyen ve checkpoint'te saklanmayan frekans tamponu config'ten deterministik yeniden kurulur. Bütün parametreler dondurulur; optimizer/eğitim yoktur. THETA'nın öğrenilmiş parametresi yoktur. Koşular öncesi/sonrası canlı ağırlıkların tamamı bit düzeyinde, checkpoint dosyaları SHA256 ile karşılaştırıldı. Özgün dosyalar değişmedi.

## Hesaplama mimarisindeki mekanizma

`model.py` içindeki `activation_reprocessor` giriş noktası varsayılan olarak `None`'dır; özgün ileri geçiş ve state_dict anahtarları korunur. Etkinleştirilince **orta katmanlar 1 ve 2** (sıfır tabanlı) sonrasında mevcut Transformer bloğu gizli aktivasyonlar üzerinde tekrar çalışır. Metin/prompt yeniden yazılmaz, dışarıda soru-cevap döngüsü kurulmaz.

Her seçili katmanda ilk blok çıktısı `H0`, salt okunur çağrışım çapasıdır. Dört yeniden işleme adımı bir tam faz çevrimini örnekler:

```text
phi_i = 2*pi*(i+0.5)/4
read_i = 0.5 + amplitude*0.5*sin(phi_i)
write_i = 1 - read_i
A_i = causal_softmax(cosine(H_i, H0) / 0.2)
M_i = A_i @ H0
U_i = (1 - 0.15*read_i)*H_i + 0.15*read_i*M_i
V_i = mevcut_donmuş_Transformer_bloğu(U_i)
Z_i = (1 - 0.25*write_i)*H_i + 0.25*write_i*V_i
H_(i+1) = Z_i * RMS(H0) / RMS(Z_i)
```

Böylece tokenların önceden hesaplanan gizli temsilleri nedensel bir çağrışım okumasıyla yeniden birleştirilir. Gelecekteki tokenlar maskelenir; parametre veya kalıcı sinaptik bellek yazılmaz. RMS ölçeği kontrolsüz aktivasyon büyümesini sınırlar.

Esin kaynağı, kodlama ve geri çağırmayı farklı theta fazlarıyla ayıran [Hasselmo, Bodelón ve Wyble (2002)](https://pubmed.ncbi.nlm.nih.gov/11936962/). Bu çalışma o biyolojik modelin yeniden üretimi değildir. Fazlar ayrık hesaplama adımlarıdır; insan beynindeki 4–8 Hz aktivitenin fiziksel olarak simüle edildiği veya ölçüldüğü iddia edilmez. Faz her tam prefix hesabında aynı başlangıçtan alınır.

## Karşılaştırma ve eşit bütçe

1. **Native:** özgün dört katmanlık tek geçiş. Yalnızca betimleyici referans; eşit bütçeli ana kontrol değildir.
2. **THETA kapalı:** aynı aktif çağrışımsal okumalar ve yeniden işleme; `amplitude=0`, sabit read/write=0,5. Faz salınımı kapalıdır.
3. **THETA açık:** `amplitude=1`, karşı fazlı sinüzoidal read/write.

Açık/kapalı ortalama kapı gücü aynıdır. İkisi de toplam **12 blok geçişi** yapar. Kapalı kontrolde hesaplanan sonucu atarak bütçe doldurulmaz: çağrışım ve blok çıktıları gerçekten kullanılır. Bu, faz salınımı eklemenin sabit-kapılı yinelemeye karşı ablation'ıdır; kontrolün özgün tek-geçişli model olduğu söylenmez.

Her koşul aynı prompt'u, tokenizer'ı, 48 token bütçesini ve örnekleme tohumunu kullanır. KV cache bütün koşullarda kapalıdır. Mevcut tek-geçiş cache'i bu farklı gizli yörüngeleri temsil etmeyeceği için desteklenmez; kullanılırsa açık hata verilir. Promptlar önceden bütçeye sığacak şekilde seçildi; kırpılmadı.

EOS erken oluşursa da 48 tokena kadar hesaplama sürer; **yalnızca ilk EOS öncesi cevap puanlanır**. EOS sonrası ham tokenlar ve ilk EOS konumu da dosyada tutulur. Bu, gerçekten aynı hesaplama bütçesi için kullanılan sınırlamadır; normal asistan durdurma davranışı diye sunulmaz.

Bütün 54 açık/kapalı çiftte gerçek modül çağrı/şekil imzaları, çağrışım işlemleri ve dense-equivalent matmul FLOP sayıları aynıdır. Ayrıca [PyTorch CPU profiler kaydı](reports/theta/profiler.json) tek tam prefix için FLOP raporlayan operatörlerde aynı **413.291.658 FLOP** ve aynı operatör imzasını doğruladı. Profiler her fused/scalar işlemi saymaz; dense-equivalent sayı fiziksel CPU talimatlarının veya duvar saatinin tam ölçümü değildir.

## Önceden dondurulan protokol

`reports/theta/preregister.json` ve `tasks.jsonl`, ilk üretimden önce yazıldı. Ana çalıştırma **144**, ikincil akademik checkpoint **12** üretim; toplam **156**. Ön test `pilot/` ayrıdır; ana sayımlara dahil değildir. Parametre/örnek seçimi sonuçlara bakarak değiştirilmedi.

- 6 fiziksel hipotez: ideal gaz, Ohm, Newton, ısı kapasitesi, ortalama sürat, basit sarkaç. Kapalı kitap koşulu; kaynak yasalar decoder'a verilmez.
- 6 kontrollü geçişlilik problemi: değerlendirme için yazar tarafından belirlenen sembolik öncüller. Dünya hakkında bilimsel keşif testi değildir ve eğitime verilmedi.
- Eğitimde görülmüş 6 olguyu bağlamsız hatırlama kontrolü.
- Kaynak paragrafıyla 6 ayrı test QA kontrolü.
- Bütün görevlerde greedy; fizik ve mantıkta ek olarak sıcaklık 0,7 ve tohum 17/29. Sözlük **832** tokendir; top-k=40, top-p=0,9.

Eğitim korpusunda terim görülmesi bilgi öğrenildiğinin kanıtı sayılmadı. Örneğin `ideal gaz` hiç görünmüyor; diğer fizik terimleri az/sınırlı geçiyor. Görülmüş olgu hatırlama kontrolleri de 0/6 tam eşleşme verdi. Bu zayıf taban nedeniyle sonuç, güçlü veya daha büyük bir modelde theta yaklaşımının yararsızlığını kanıtlamaz.

## Bağımsız doğrulamanın kapsamı

Doğrulayıcı model veya THETA kodunu kullanmaz; saf formül/graph/kaynak-cevap kontrolüdür. İdeal koşullarda fiziksel oranlar [NASA ideal gaz](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/equation-of-state/), OpenStax [Ohm](https://openstax.org/books/university-physics-volume-2/pages/9-4-ohms-law), [Newton](https://openstax.org/books/university-physics-volume-1/pages/5-3-newtons-second-law), [ısı](https://openstax.org/books/university-physics-volume-2/pages/1-4-heat-transfer-specific-heat-and-calorimetry), [sürat](https://openstax.org/books/university-physics-volume-1/pages/3-2-instantaneous-velocity-and-speed) ve [sarkaç](https://openstax.org/books/university-physics-volume-1/pages/15-4-pendulums) yasalarıyla kontrol edildi. İkinci bir formül uygulaması ve ayrı transitive-closure hesaplaması frozen hedeflerle eşleşti.

Tam özne ve açık yön bildiren hipotezler kabul edilir; gevşek anahtar kelime eşleşmesi başarı sayılmaz. Ayrıştırılamayan serbest cevap **doğrulanmamış** kalır; otomatik bilimsel yanlışlık ilan edilmez. Kaydedilmiş 66 fizik cevabının ayrıca kaynak tabanlı incelemesinde de değerlendirilebilir fizik önermesi bulunmadı. Bu inceleme dışarıdan kör bir insan hakem veya laboratuvar deneyi diye sunulmaz. Hiçbir model yargıç olarak kullanılmadı. Yeni deneysel bilimsel keşif doğrulanmadı.

Oracle alanları decoder girdisine taşınmaz; gerçek checkpoint ile hedef alanları değiştirilip prompt/logit/üretim sabitliği test edildi. Tüm ham cevaplar, başarısızlıklar ve kontrol cevapları saklanır.

## Gerçek sonuç

Ana checkpoint'te fizik hipotezlerinde her koşul **0/18**, mantıkta **0/18**, görülen olgu tam hatırlamada **0/6**, ayrı QA tam eşleşmede **0/6**. Akademik checkpoint'te THETA açık ve kapalı fizik hipotezi sonucu ayrı ayrı **0/6**.

54 çiftin **11**'inde EOS öncesi cevap, **26**'sında tüm token dizisi değişti. Ortalama ilk-logit mutlak değişimi yaklaşık **0,02186**. Bunlar mekanizmanın devreye girdiğine işarettir; öğrenme, yararlı ilişkilendirme veya hipotez başarısı kanıtı değildir.

Gerçek ana-model greedy örnekleri:

| İstek | Özgün | THETA kapalı | THETA açık |
|---|---|---|---|
| Sabit hacimde gazın sıcaklığı iki katına çıkarsa basınç | `Ahmed` | `Ahmed Kahire'de` | `Ahmed Kahire'de` |
| Sabit gerilimde direnç iki katına çıkarsa akım | `Ahmed` | `Ahmed` | `Ahmed` |
| Sarkaç uzunluğu dört katına çıkarsa periyot | `Ankara'da` | `Abdülhak Kale-Bayeziddin ve İslam ve İsviçre Muhibbe Sah` | `Abdülhak Kahire'de` |

Çıktılardaki yazım bozuklukları düzeltilmedi. Cevaplar hipotez gibi yeniden yazılmadı.

## Yeniden çalıştırma

Proje kökünde CPU PyTorch ve `requirements.txt` bağımlılıklarıyla:

```bash
# Gerçek mevcut checkpoint'ler aynı yolda olmalıdır; eksikse random fallback yok.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.theta.run --output reports/theta/reproduction
python -m experiments.theta.profile_budget
python -m pytest tests/test_theta.py -q
```

Kaydedilmiş kanıtın üzerine yazılmaz. Ana deneyi yeniden çalıştırırken yeni `--output` dizini seçin; protokolü sessizce yeniden üretmeyin. `prepare` script'i kaynak veri mevcut olduğunda yeni protokol hazırlamak içindir; var olan frozen protokolün üzerine yazmayı reddeder.

Doğrudan mimari kullanım:

```python
from experiments.theta.loading import load_frozen_checkpoint
from experiments.theta.mechanism import ThetaConfig, ThetaReprocessor
model, tokenizer, metadata = load_frozen_checkpoint(checkpoint_path)
model.activation_reprocessor = ThetaReprocessor(ThetaConfig(), mode='theta_on').eval()
# model(..., use_cache=False) artık gizli aktivasyon döngüsünü gerçekten çalıştırır.
# Tamamen özgün model: model.activation_reprocessor = None
```

Kod `experiments/theta/` altında, tek opsiyonel mimari giriş `model.py` içindedir. THETA kapalı tutulduğunda mevcut model akışı bit düzeyinde korunur. Yeni mekanizma eğitim ve KV cache için kullanılmaz.
