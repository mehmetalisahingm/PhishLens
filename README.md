# PhishLens

**Karakter tabanlı 1B CNN ve bilgi damıtma ile kimlik avı (phishing) URL tespiti**
YZM393 Yapay Sinir Ağları dönem projesi · Samsun Üniversitesi · 2026–2027 Güz

Ekip: Mehmet ([@mehmetalisahingm](https://github.com/mehmetalisahingm)) · Utku ([@Utkuuzun14](https://github.com/Utkuuzun14))

---

## Ne yapıyoruz?

Yalnızca URL metnine bakarak (sayfaya bağlanmadan) kimlik avı tespiti. Büyük bir **öğretmen CNN**'in bilgisini
**bilgi damıtma** ile küçük bir **öğrenci CNN**'e aktarıp başarım–boyut–hız dengesini ölçüyoruz. Asıl soru:
*damıtılmış öğrenci, aynı mimariyle doğrudan eğitilen öğrenciden daha iyi mi?*

| Model | Ne | Parametre (vocab ≈ 100) |
|---|---|---|
| Çoğunluk / TF-IDF + LR | baseline (yalnızca karşılaştırma) | – |
| Öğretmen CNN | Embedding(32) → Conv1d k∈{3,5,7} ×128 → Dense(128) | ≈ 115 bin |
| Öğrenci CNN | Embedding(16) → Conv1d(32) → Conv1d(64) → Dense(32) | ≈ 12 bin |
| Damıtılmış öğrenci | aynı öğrenci, kayıp: (1−α)·CE + α·T²·KL | ≈ 12 bin |

**Sızıntı önlemi:** veri kayıtlı alan adına (eTLD+1) göre bölünür, aynı sitenin URL'leri tek kümede kalır.
Karakter sözlüğü yalnızca eğitimden öğrenilir. Test kümesi projede bir kez açılır (O-04).

## Deneyler

| Kod | Deney |
|---|---|
| E1 | Ana karşılaştırma: çoğunluk / TF-IDF+LR / öğretmen / damıtmasız öğrenci / damıtılmış öğrenci |
| E2 | Damıtma ablasyonu: T ∈ {1, 2, 4}, α ∈ {0, 0.5} |
| E3 | Bölme protokolü: rastgele vs alan adına göre (ezberleme skoru ne kadar şişiriyor?) |
| E4 | URL uzunluğu: 128 vs 256 karakter |
| E5 | Verimlilik: parametre, MB, CPU ms/URL |
| E6 | Veri setleri arası genelleme (tavan etkisine karşı) |

## Kurulum

```bash
git clone https://github.com/mehmetalisahingm/PhishLens.git && cd PhishLens
pip install -r requirements.txt
pytest -q -rs                       # yazılmamış görevler SKIPPED görünür
```

Colab: [`notebooks/colab_baslangic.ipynb`](notebooks/colab_baslangic.ipynb) (T4 GPU).

## Çalıştırma

```bash
python scripts/download_data.py                       # PhiUSIIL → data/raw/
python scripts/make_splits.py                         # temizlik + bölmeler → data/processed/
python scripts/run_baseline.py                        # baseline + tavan pilotu (val)
python scripts/train.py --model teacher --seed 42
python scripts/train.py --model student --seed 42
python scripts/train.py --model student --distill runs/teacher_domain_L256_s42/best.pt --T 1 --alpha 0.5 --seed 42
python scripts/train.py --model student --distill runs/<öğretmen1>/best.pt runs/<öğretmen2>/best.pt --T 1 --alpha 0.5 --seed 42   # çok öğretmenli
python scripts/train.py --model teacher_gru --seed 42                  # farklı yapıda öğretmen (veya teacher_transformer)
python scripts/train.py --model student --normalize host --seed 42   # E6 ek analizi: URL → alan adı
python scripts/measure_efficiency.py --runs runs/<...>
python scripts/prepare_cross_dataset.py               # E6: PhreshPhish (yalnızca url+etiket, ~6 MB)
python scripts/summarize_teacher.py --runs runs/teacher_domain_L256_s{42,123,2026}   # val özeti + eğri
python scripts/format_stats.py                        # URL biçim istatistikleri (E6 kısa yol kanıtı)
python scripts/make_e3_e4_tables.py                   # E3 / E4 tabloları (val)
python scripts/make_figures.py eval --runs runs/<...> --split val --out-prefix results/figures/val_x
python scripts/evaluate_test.py --runs $(cat docs/final_runs.txt) --i-understand-test-is-final   # yalnızca config dondurulduktan sonra, bir kez
```

## Repo yapısı

```
src/phishlens/   utils · metrics · efficiency  [hazır altyapı]
                 data · baseline · vocab · models · train · distill · xai  [görevler]
scripts/         indirme, bölme, eğitim, test, verimlilik, plan
tests/           her görevin kabul testi (görev bitince SKIPPED → PASSED)
configs/         default.yaml (tüm hiperparametreler)
docs/            PLAN.md (tarihsiz plan), tasks.yaml (planın kaynağı)
results/         rapora girecek tablolar ve şekiller (git'te)
```

## Plan ve çalışma düzeni

- Görevler: [`docs/PLAN.md`](docs/PLAN.md) ve GitHub **Issues** (milestone = hafta, etiket = kişi)
- Çalışma kuralları (dal, PR, inceleme): [`CONTRIBUTING.md`](CONTRIBUTING.md)

## Sonuçlar

Test kümesi O-04'te (18 Aralık) tek seferde açıldı. Önce **test** tablosu, sonra doğrulama (val) sayıları
verilir; hepsi `results/tables/` altındaki CSV/JSON dosyalarından yeniden üretilir.

**Test, PhiUSIIL, alan adına göre bölme, 3 tohum (ortalama ± std; eşik 0.5).**

| Model | Parametre | Makro-F1 | Kimlik avı recall | FPR | PR-AUC |
|---|---|---|---|---|---|
| Çoğunluk sınıfı | – | 0.3569 | 0.0000 | 0.0000 | 0.4451 |
| TF-IDF + LR (baseline) | – | 0.9987 | 0.9972 | 0.0000 | 0.9997 |
| Öğretmen CNN | 114.306 | 0.99928 ± 0.00003 | 0.99848 ± 0.00004 | 0.00007 ± 0.00003 | 0.99962 ± 0.00004 |
| Öğrenci, damıtmasız | 12.034 | 0.99924 ± 0.00004 | 0.99850 ± 0.00004 | 0.00015 ± 0.00009 | 0.99961 ± 0.00004 |
| Öğrenci, damıtılmış (T=1, α=0.5) | 12.034 | 0.99925 ± 0.00008 | 0.99848 ± 0.00007 | 0.00012 ± 0.00016 | 0.99961 ± 0.00001 |

Kaynak: `test_final.csv`, `baseline_split_domain_test.json`. Üç model türü arasındaki fark tohum gürültüsü
düzeyinde; damıtma testte de fark yaratmadı. Dış küme (PhreshPhish) sonuçları için aşağıdaki E6 bölümüne bakın.
Aşağıdaki sayılar **doğrulama (val)** kümesindendir.

**Doğrulama, alan adına göre bölme, 3 tohum (ortalama ± std).**

| Model | Parametre | Makro-F1 | PR-AUC |
|---|---|---|---|
| TF-IDF + LR (baseline) | – | 0.9963 | 0.9984 |
| Öğretmen CNN | 114.306 | 0.9976 ± 0.0000 | 0.9985 |
| Öğrenci, damıtmasız | 12.034 | 0.9975 ± 0.0001 | 0.9984 |
| Öğrenci, damıtılmış (T=1, α=0.5) | 12.034 | 0.9975 ± 0.0001 | 0.9986 |

Kaynak: `teacher_domain_L256_val.csv`, `u10_distilled_vs_nodistill_val.csv`, `baseline_split_domain_val.json`.
Damıtma makro-F1'i değiştirmiyor (fark 0.0000 ± 0.0001); tutarlı tek fark PR-AUC'de (+0.00013). Öğrenci,
öğretmenden ~9.5 kat az parametreyle aynı doğrulama başarımına ulaşıyor ve CPU'da ~5 kat hızlı
(`efficiency.csv`: 0.50 → 0.097 ms/URL).

**E3 / E4 (val, tek tohum).** Rastgele bölme makro-F1'i çok az yükseltiyor (öğretmen 0.9983 vs 0.9976):
sızıntı etkisi bu veri setinde küçük. `max_len` 128'e inince makro-F1 0.0001 azalıyor, eğitim süresi yarıya
iniyor, kesilen URL oranı %0.36 → %1.29 (`e3_split_protocol.csv`, `e4_maxlen.csv`).

**E6: PhreshPhish (122.761 URL) üzerinde dış değerlendirme.**

| Model | PhiUSIIL val makro-F1 | PhreshPhish makro-F1 |
|---|---|---|
| Öğretmen (3 tohum) | 0.9976 | 0.254 ± 0.000 |
| Öğrenci, damıtmasız (3 tohum) | 0.9975 | 0.255 ± 0.001 |
| Öğrenci, damıtılmış (3 tohum) | 0.9975 | 0.255 ± 0.000 |
| Öğrenci, alan adı normalizasyonlu (3 tohum) (ek analiz) | 0.829 ± 0.001 | 0.756 ± 0.017 |
| TF-IDF + LR, alan adı normalizasyonlu (ek analiz) | 0.829 | 0.776 |

Ham URL ile eğitilen modeller PhreshPhish'te çöküyor (meşru URL'lerin neredeyse hepsini kimlik avı sayıyor):
PhiUSIIL'de meşru URL'lerin hiçbirinde yol yokken PhreshPhish'te ~%90'ında var, yani 0.998 val skoru büyük
ölçüde bir **biçim kısa yoluna** dayanıyor (`format_stats.csv`). Normalizasyonlu modellerle (ek analiz: PhreshPhish'e bakıldıktan sonra tasarlandı)
genelleme artıyor (0.756) ama TF-IDF + LR de 0.776 alıyor; bu ayarda CNN'in üstünlüğü yok.
Ayrıntı ve protokol notu (PhreshPhish test kümesinden önce açıldı): `docs/rapor/u15_sonuclar.md` §4.6.

**E7: karma eğitim (ek analiz).** PhiUSIIL + PhreshPhish train ile eğitilen öğrenci PhreshPhish test'te
0.878 ± 0.006 makro-F1 (FPR 0.13), öğretmen 0.895 (FPR 0.08) alıyor; E6'daki 0.756'ya göre belirgin
iyileşme, ama PhreshPhish test E6'da açılmıştı ve bu koşular `final_runs.txt`'e girmiyor.
Ayrıntı: `docs/rapor/u15_sonuclar.md` §4.7.

**Bilinen sınırlılık.** Karma eğitimde bile PhreshPhish'te yanlış alarm %7,5–13; demoda elle denenen bazı
meşru sitelerde (küçük/bilinmeyen alan adı, marka kelimeli alan adı, uygulama paneli URL'si) model yüksek
kimlik avı olasılığı veriyor (nedenin bir kısmı `www.`/`http://` gibi biçim işaretleri). FineWeb, Tranco ve `www.`/şema rastgeleleştirmesiyle veriyi değiştiren dört deneme bunu tam gidermedi; demo bunun için ayrı bir beyaz liste katmanı içeriyor (model sayılarına girmez)
(`docs/rapor/u15_sonuclar.md` §4.8). Model tek başına güvenlik kararı için değil, ikinci sinyal olarak anlamlı.

**Şekiller.** `results/figures/`: eğitim eğrileri (`teacher_training_curves.png`, `val_curves_teacher.png`),
karmaşıklık matrisi ve PR eğrisi (`make_figures.py`, şimdilik val). Rapor/sunum ayrımı O-04 sonrası, test
şekilleriyle birlikte yapılacak.

## Veri ve kaynaklar

- PhiUSIIL Phishing URL Dataset, UCI ML Repository (ID 967), CC BY 4.0. Prasad & Chandra, *Computers & Security*, 2024.
- PhreshPhish (Hugging Face, E6 için dış değerlendirme kümesi); sürüm sabitliği: `results/tables/cross_dataset_manifest.json`.
- Hinton, Vinyals, Dean (2015). Distilling the Knowledge in a Neural Network.
- Le vd. (2018). URLNet. · Sundararajan vd. (2017). Integrated Gradients. · Selvaraju vd. (2017). Grad-CAM.

Gerçek kimlik avı bağlantılarına hiçbir ağ isteği gönderilmez; rapor ve sunumda alan adları maskelenir.

## Yapay zekâ kullanımı

Repo iskeleti (klasör yapısı, test altyapısı, CI, plan) yapay zekâ desteğiyle hazırlandı. Model, eğitim ve
deney kodu ekip tarafından yazılır; her PR'daki "Yapay zekâ kullanımı" notları final raporundaki beyanda toplanır.
