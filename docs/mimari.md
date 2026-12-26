# PhishLens: Proje mimarisi

PhishLens, bir URL'nin kimlik avı (phishing) mi meşru mu olduğunu **yalnızca URL karakterlerine bakarak**
sınıflandıran bir sistemdir. Büyük bir karakter tabanlı 1B-CNN (öğretmen) bilgisini küçük bir CNN'e (öğrenci)
aktarır (bilgi damıtma); öğrencinin kararı karakter bazında açıklanır.

## 1. Genel akış

```
 ham veri (PhiUSIIL)                       dış veri (PhreshPhish)
        │                                          │
        ▼                                          ▼
 temizleme + tekrar atma                  temizleme + çakışan alan adlarını atma
        │                                          │
        ▼                                          │
 alan adına göre bölme (70/15/15)                  │
 train │ val │ test                                │
        │                                          │
        ▼                                          │
 URL normalizasyonu (none/basic/host)              │
        ▼                                          │
 karakter sözlüğü (yalnız train) → kimlik dizisi (256)
        │
        ├──► Öğretmen CNN ──────┐
        │                       ├──► damıtma kaybı ──► Öğrenci CNN (damıtılmış)
        └──► Öğrenci CNN (damıtmasız)
                                 │
                                 ▼
              doğrulama (val): model/eşik seçimi
                                 ▼
              test + dış küme (tek seferlik) → metrikler
                                 ▼
              XAI (Integrated Gradients, Grad-CAM) + web demosu
```

## 2. Veri

| Küme | Rol | Not |
|---|---|---|
| PhiUSIIL | Ana eğitim, doğrulama, test | Alan adına göre bölünür; aynı alan adı iki bölmede bulunmaz (sızıntı önlenir) |
| PhreshPhish | İkinci, bağımsız dış test (E6) | 122.761 URL (46.431 phishing, 76.330 meşru); PhiUSIIL ile alan adı çakışması atıldı |
| PhreshPhish-train (karma) | E7 ek eğitim verisi | PhiUSIIL ile çakışan alan adları atıldı; 100 bin ve 166 bin ek satır sürümleri |

- **Bölme:** `make_splits.py`. Alan adına göre (varsayılan) ve rastgele (E3 karşılaştırması).
- **Biçim kısayolu bulgusu:** PhiUSIIL'de meşru URL'lerin neredeyse hiçbirinde yol (path) yok, PhreshPhish'te %90'ında
  var. Modeller "yol var mı" kısayolunu öğrendi. Bu yüzden normalizasyon seviyeleri ve karma eğitim eklendi.

## 3. Ön işleme

- **Normalizasyon:** `none` (ham), `basic` (şema, `www.` ve sondaki `/` silinir), `host` (yalnızca alan adı).
- **Karakter sözlüğü** (`vocab.py`): yalnızca **eğitim** kümesinden kurulur (sızıntı kuralı). `0 = PAD`, `1 = UNK`.
- **Kodlama:** URL en fazla 256 karaktere kesilir (uzunsa sondan kesilir, kısaysa sağdan 0 ile doldurulur).
  E4'te 128 ile karşılaştırılır.

## 4. Modeller

### Öğretmen (`TeacherCNN`, ~114 bin parametre)
```
kimlik dizisi (B, 256)
  → Embedding(V, 32)
  → 3 paralel Conv1d(32→128), çekirdek 3 / 5 / 7  [her biri BatchNorm + ReLU + global max pooling]
  → birleştir (384)
  → Linear(384→128) + ReLU + Dropout(0.3)
  → Linear(128→2)   [logit]
```

### Öğrenci (`StudentCNN`, ~12 bin parametre)
```
kimlik dizisi (B, 256)
  → Embedding(V, 16)
  → Conv1d(16→32, k=5) + ReLU
  → Conv1d(32→64, k=3) + ReLU
  → global max pooling
  → Linear(64→32) + ReLU
  → Linear(32→2)    [logit]
```
Öğrenci, öğretmenden yaklaşık 9,5 kat daha az parametreli ve CPU'da yaklaşık 5 kat hızlıdır (0,097 ms
ve 0,502 ms / URL).

### Baseline'lar
Çoğunluk sınıfı ve TF-IDF (karakter n-gram) + lojistik regresyon (`baseline.py`).

## 5. Eğitim ve damıtma

- **Eğitim:** AdamW (lr 1e-3, weight decay 1e-4), batch 256, en çok 25 epoch, doğrulama makro-F1'ine göre
  erken durdurma (sabır 5). Üç tohum: 42, 123, 2026.
- **Damıtma kaybı** (`distill.py`, Hinton vd. 2015):
  `L = (1 − α)·CE(y, z_s) + α·T²·KL( softmax(z_t/T) ‖ softmax(z_s/T) )`.
  Öğretmen donuktur. T ve α doğrulama kümesinde seçildi (T = 1, α = 0,5; T = 2 ve 4 teste girmedi).

## 6. Değerlendirme

- **Metrik:** makro-F1 (ana), phishing precision/recall/F1, FPR, PR-AUC, ROC-AUC, karışıklık matrisi.
- **Protokol:** model ve eşik seçimi yalnızca doğrulama kümesinde; test kümesi tek seferlik.
- **Deneyler:** E1 (model karşılaştırması), E2 (damıtma, T ve α), E3 (rastgele ve alan adı bölmesi),
  E4 (128 ve 256 uzunluk), E5 (verimlilik), E6 (PhreshPhish dış küme), E7 (karma eğitim, ek analiz),
  E7 gerçekçi işletme noktaları (hedef FPR ve gerçek oranda precision).

## 7. Açıklanabilirlik (XAI) ve demo

- **XAI** (`xai.py`): Integrated Gradients (embedding katmanında, PAD tabanlı) ve 1B Grad-CAM; karakter başına
  önem, HTML ile renklendirilir. Alan adı maskelenerek yola ve sorguya odaklanma kontrol edilir.
- **Web demosu** (`demo/`): öğrenci ve öğretmen ağırlıkları tarayıcıya aktarılır (BatchNorm katmanı birleştirilir),
  çıkarım saf JavaScript ile çalışır, ağ isteği yoktur. Karakter etkisi, karakteri maskeleyip olasılık değişimine
  bakarak (occlusion) hesaplanır. PyTorch çıktısıyla fark yaklaşık 2e-4.

## 8. Depo yapısı

| Yol | İçerik |
|---|---|
| `src/phishlens/` | `data.py`, `vocab.py`, `models.py`, `train.py`, `distill.py`, `metrics.py`, `xai.py`, `baseline.py`, `efficiency.py`, `utils.py` |
| `scripts/` | Bölme, eğitim (`train.py`), test (`evaluate_test.py`), baseline, şekil, eşik, E6/E7 veri hazırlığı, web dışa aktarma |
| `configs/default.yaml` | Tüm hiper-parametreler |
| `runs/` | Koşu klasörleri (`best.pt`, `vocab.json`, `result.json`); gitignore'da |
| `results/tables/` | Sonuç tabloları (CSV, JSON) |
| `docs/` | Plan, rapor bölümleri, test günü komutları |
| `demo/` | Tarayıcıda çalışan çıkarım ve açıklama arayüzü |
| `tests/` | Birim testleri (`pytest`) |

## 9. Sınırlılıklar

- Yalnızca URL'ye bakılır; alan adı yaşı, sertifika, sayfa içeriği kullanılmaz.
- Dış kümede yanlış alarm hâlâ yaklaşık %7,5–13; gerçek trafik oranlarında precision düşüktür (rapor §4.8).
- E6 ve E7 sonuçlarında PhreshPhish testi karar sürecinde görülmüştür; E7 ek analizdir.
