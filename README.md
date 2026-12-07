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
| Öğrenci CNN | Embedding(16) → Conv1d(32) → Conv1d(64) → Dense(32) | ≈ 12.5 bin |
| Damıtılmış öğrenci | aynı öğrenci, kayıp: (1−α)·CE + α·T²·KL | ≈ 12.5 bin |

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
python scripts/train.py --model student --distill runs/teacher_domain_L256_s42/best.pt --T 4 --alpha 0.5 --seed 42
python scripts/measure_efficiency.py --runs runs/<...>
python scripts/evaluate_test.py --runs $(cat docs/final_runs.txt) --i-understand-test-is-final   # yalnızca config dondurulduktan sonra, bir kez
```

## Repo yapısı

```
src/phishlens/   utils · metrics · efficiency  [hazır altyapı]
                 data · baseline · vocab · models · train · distill · xai  [görevler]
scripts/         indirme, bölme, eğitim, test, verimlilik, plan
tests/           her görevin kabul testi (görev bitince SKIPPED → PASSED)
configs/         default.yaml (tüm hiperparametreler)
docs/            PLAN.md (günlük plan), tasks.yaml (planın kaynağı)
results/         rapora girecek tablolar ve şekiller (git'te)
```

## Plan ve çalışma düzeni

- Günlük görevler: [`docs/PLAN.md`](docs/PLAN.md) ve GitHub **Issues** (milestone = hafta, etiket = kişi)
- Çalışma kuralları (dal, PR, inceleme): [`CONTRIBUTING.md`](CONTRIBUTING.md)

## Sonuçlar

*Test değerlendirmesinden (O-04) sonra doldurulacak (O-05).*

## Veri ve kaynaklar

- PhiUSIIL Phishing URL Dataset, UCI ML Repository (ID 967), CC BY 4.0. Prasad & Chandra, *Computers & Security*, 2024.
- Hinton, Vinyals, Dean (2015). Distilling the Knowledge in a Neural Network.
- Le vd. (2018). URLNet. · Sundararajan vd. (2017). Integrated Gradients. · Selvaraju vd. (2017). Grad-CAM.

Gerçek kimlik avı bağlantılarına hiçbir ağ isteği gönderilmez; rapor ve sunumda alan adları maskelenir.

## Yapay zekâ kullanımı

Repo iskeleti (klasör yapısı, test altyapısı, CI, plan) yapay zekâ desteğiyle hazırlandı. Model, eğitim ve
deney kodu ekip tarafından yazılır; her PR'daki "Yapay zekâ kullanımı" notları final raporundaki beyanda toplanır.
