# Hazırlanmış veri paketi — Git LFS

`NEXTLLM-v2-hazirlik.tar.gz` artık Git LFS ile yönetilir. Git'te dosyanın 133 baytlık işaretçisi, LFS sunucusunda ise 94.953.829 baytlık arşiv tutulur. İçerik SHA256'sı değişmedi:

```text
5f3483b4a0dc4730f3745b6c40973d1f78d85eb98dffaab0b87fe0a1450403e9
```

Git LFS kuruluysa:

```bash
git lfs install
git lfs pull --include='packages/NEXTLLM-v2-hazirlik.tar.gz'
cd packages
sha256sum -c NEXTLLM-v2-hazirlik.tar.gz.sha256
```

Sadece kodu küçük bir checkout ile indirmek için:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/ulusluyz/NEXTLLM.git
```

Arşiv ilk hazırlığın sabit kaynak/veri anlık görüntüsüdür. Güncel kodu `main` dalından alın; arşivi ayrı klasöre açarak `NEXTLLM/data/` altından gereken verileri kopyalayın. Güncel `data/v2/packed/manifest.json` loss politikası ve sınır sayımlarını da içerir; token dosyalarının SHA256'sı değişmemiştir. Arşivden eski manifesti veya kaynak kodunu güncel dosyaların üzerine yazmayın.

Önceki commit'lerdeki yaklaşık 95 MB Git blob'u korunmuştur. LFS'ye geçiş geçmişi yeniden yazmaz; tam geçmişi klonlayanlar eski blob'u da alır. Eski blob'u tüm geçmişten çıkarmak commit kimliklerini ve etiketleri değiştiren ayrı bir history migration/force-push işlemidir; burada yapılmadı. Yeni sürümler LFS işaretçisi kullanır.
