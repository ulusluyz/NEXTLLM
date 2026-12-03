# Drive korpusu — drive-v3 devam eğitimi

Kaynak: Kullanıcının verdiği Drive bağlantısındaki `egitim_verisi.txt` (34.701.179
bayt). Google Drive dosyası değiştirilmedi. İndirilen özgün kopya
`/workspace/drive-source/egitim_verisi.txt` konumunda korunuyor. Kaynak hash'i
ve temizlik istatistikleri `manifest.json` içindedir.

## Eğitime uygunluk ve düzeltme

Dosya geçerli UTF-8 düz metindir; modelin dil ön eğitimi için kullanılabilir.
Soru-cevap veya yönerge eğitimi verisi değildir. Farklı akademik konular,
bibliyografyalar, farklı diller, tarihî metinler ve bazı PDF/OCR kusurları içerir.
Metin içindeki yönergeler veri olarak işlendi; çalışma ortamında uygulanmadı.
İddiaların doğruluğu bağımsız olarak doğrulanmış değildir.

- NFC normalizasyonu, kontrol/soft-hyphen ve boşluk temizliği uygulandı.
- 172 tekrarlanan uzun satır, 598 sayfa/işaret satırı ve yalnız sayısal/işaret
  içeren 2.816 satır çıkarıldı. Bu korpus sürümünde bu tür sayısal satırlar yoktur.
- Açık OCR bozukluğu birden fazla kez gözlenen 10 satır `quarantine.jsonl`
  dosyasına ayrıldı; bilinmeyen kelimeler tahminle düzeltilmedi. Daha hafif
  OCR/anlam hatalarının tamamının bulunmuş olduğu iddia edilmez.
- Bitişik satırlar kaynak sırasıyla birleştirilip en çok 1.600 karakterlik
  20.041 parçaya paketlendi. Özgün paragraf yapısı güvenilir biçimde geri
  kurulamadığından, bu parçalar özgün belge veya paragraf sınırı sayılmaz.

Ayrım sabit seed 42 ile ~64K karakterlik bitişik kaynak gruplarından yapıldı:
453 grup / 19.033 parça eğitim; 24 grup / 1.008 parça doğrulama.
Tam kopya belge ve aynı kaynak grubu iki tarafa düşmez. Aynı tezin benzer
bölümleri farklı gruplarda bulunabileceği için bu ölçüm bağımsız kaynaklara
ve gerçek sorulara genelleme kanıtı değildir.

## Eğitim planı ve devam

Önceki corpus-v2 modelinin ağırlıkları, 832 token'lı tokenizer'ı ve 1.004.672
parametreli tiny mimarisi korunur. Yeni optimizer ve tek tam geçişlik cosine
planı başlatılır. 19.389.213 eğitim / 1.017.799 doğrulama token'ı; batch 4,
bağlam 256, başlangıç öğrenme oranı 0.0003, seed 42, CPU. Bu plan toplam
18.935 yeni optimizer adımıdır; önceki eğitimlerin adımları bu sayıya dahil değil.

```sh
bash scripts/train_drive_v3.sh
```

Kayıt yoksa corpus-v2 ağırlıklarından başlar. Drive-v3 kaydı varsa aynı verilerle
aynı plana optimizer, scheduler, RNG ve batch konumuyla devam eder. Tamamlanmış
planı yeniden eğitmez. Resume sırasında veriyi/planı değiştirmeyin. Uyumlu
Python/PyTorch ortamı ve README'deki bağımlılıklar gerekir.

Her 10 adım veya 30 saniye sınırında ve epoch sonunda kayıt alınır. Son üç
sağlam kayıt tutulur; `.pt` ve `.pt.sha256` birlikte taşınır. SIGINT/SIGTERM
kontrollü kayıt ister. Ani kesintide son sağlam kayıttan sonraki yazılmamış
adımlar tekrarlanır. Fiziksel güç kesintisi veya bulut ortamının silinmesi
karşısında veri kaybı garantisi yoktur; paketi ayrıca indirin.

Gerçek eğitim 20. adımda durduruldu, sonra `epoch 0 / next_batch 20` konumundan
sürdürüldü. Önceki ağırlık dosyaları değiştirilmedi. Yeni çalışma ayrı
`checkpoints/drive-v3` klasöründedir.

İlerleme ve log:

```sh
.venv/bin/python scripts/drive_v3_status.py
tail -n 10 training_runs/drive-v3-resumed.log
```

`training_runs/drive-v3-process.json` canlı ortamın PID bilgisidir. İndirilen
paket başka bir makinede açıldığında bu PID geçerli değildir. Modeli durdurmak
veya yeniden başlatmak için paketteki eski PID'yi kullanmayın.

İlk başlatılan süreç ortamda çalışmaya devam edebilir; ortam durur veya
askıya alınırsa kendiliğinden çalışma garantisi verilmez. Aynı komut son
sağlam checkpoint'ten devam etmek içindir. Eğitim durumuna `snapshot.json`
ve logların tarihsel kaydı olarak bakılmalıdır; canlı durum ayrıca kontrol edilir.

## Değerlendirme

Başlangıçta yeni doğrulama korpusu kaybı 3,5552; önceki korpus kaybı 2,5189;
kimlik doğrulama kaybı 4,1623'tür. Ham başlangıç yanıtları ve ayrıntılar
`training_runs/drive-v3-before.json` içindedir. Loss azalması doğru bilgi,
yorumlama, kimlik tutarlılığı veya sohbet becerisi kazanıldığını kanıtlamaz.

Checkpoint değerlendirmek için:

```sh
.venv/bin/python scripts/evaluate_drive_v3.py \
  --checkpoint checkpoints/drive-v3/CHECKPOINT_ADI.pt \
  --output training_runs/drive-v3-evaluation.json
```

Kimlik soru-cevapları bu yeni korpusa tekrar karıştırılmadı; kimlik davranışının
korunacağı garanti edilmez. GitHub Actions çalıştırılmadı, dosyalar GitHub'a
gönderilmedi.

## Tamamlanan tam geçiş

1 epoch / 18.935 optimizer adımı tamamlandı. Epoch ortalama eğitim kaybı
2,1079; tam doğrulama korpusu kaybı 3,5552 → 1,9158 oldu. Son üç sağlam
checkpoint korunuyor. Devam betiği tamamlanmış aynı planı yeniden eğitmez.
Bu kayıt sohbet veya muhakeme yeterliliği kanıtı değildir.
