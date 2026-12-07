# O-04: Test günü (17 Aralık) komutları

> Bu belge O-03'te (16 Aralık) ikimiz onaylayınca donar. Test sonuçlarına bakıldıktan sonra
> hiçbir koşu, ayar ya da eşik değiştirilmez; sonuçlar olduğu gibi raporlanır.

## Teste giren koşular (`docs/final_runs.txt`)

| Satır | Koşu | Deney | Durum (7 Aralık) |
|---|---|---|---|
| 1–3 | `teacher_domain_L256_s{42,123,2026}` | E1 öğretmen | hazır (M-07, M-08) |
| 4–6 | `student_domain_L256_s{42,123,2026}` | E1/E2 damıtmasız öğrenci | hazır (U-07) |
| 7–9 | `distilled_domain_L256_s{42,123,2026}_T1_a0.5` | E1/E2 damıtılmış öğrenci | hazır (U-10) |
| 10 | `teacher_random_L256_s42` | E3 rastgele bölme | **eksik** (M-09) |
| 11 | `teacher_domain_L128_s42` | E4 max_len 128 | **eksik** (M-10) |

- İlk 9 satır E1, E2 ve E6'nın koşularıdır; E3/E4 koşuları E6'ya girmez.
- E2 ızgarasındaki T = 2 ve T = 4 koşuları teste **girmez**: seçim doğrulama kümesinde yapıldı (T = 1).
- `evaluate_test.py` her koşuyu kendi `result.json`'undaki bölme dosyasının test kümesinde değerlendirir
  (E3 koşusu rastgele bölmenin testinde, E4 koşusu alan adı bölmesinin testinde).

## Ön kontrol (O-03'te, test kümesine dokunmadan)

```bash
for r in $(tr -d '\r' < docs/final_runs.txt); do test -f $r/best.pt -a -f $r/vocab.json -a -f $r/result.json && echo "var  $r" || echo "YOK  $r"; done
```

```bash
pytest -q
```

## Komutlar (17 Aralık, birlikte, bu sırayla)

1. Ana test (E1–E4):

```bash
python scripts/evaluate_test.py --runs $(tr -d '\r' < docs/final_runs.txt) --i-understand-test-is-final
```

2. Baseline'ların testi (alan adı bölmesi; gerekirse E3 için rastgele bölme):

```bash
python scripts/run_baseline.py --split test
```

```bash
python scripts/run_baseline.py --split-file data/processed/split_random.parquet --split test
```

3. E6, ikinci veri seti (yalnızca ilk 9 koşu):

```bash
python scripts/evaluate_test.py --runs $(tr -d '\r' < docs/final_runs.txt | head -n 9) --split-file data/processed/cross_test.parquet --i-understand-test-is-final
```

Çıktılar: `results/tables/test_final.csv`, `results/tables/test_cross.csv`,
`results/tables/baseline_split_*_test.json`. Hepsi aynı gün tek PR ile repoya girer.

## Açık konular (O-03'te karar)

- **E6 baseline'ı:** `run_baseline.py` eğitimi ve değerlendirmeyi aynı bölme dosyasından yapıyor;
  `cross_test.parquet`'te eğitim satırı olmadığı için TF-IDF + LR'yi PhiUSIIL'de eğitip PhreshPhish'te
  değerlendirmek için betikte küçük bir ekleme gerekiyor (ya da E6 tablosunda baseline olmaz).
- **E3/E4 koşuları:** 10. ve 11. satırlar O-03'e kadar `runs/` altında ve Drive'da olmalı; olmazsa
  listeden çıkarılır ve raporda belirtilir.

> Not: Komutlardaki `tr -d '\r'`, dosya Windows'ta CRLF satır sonlarıyla açıldığında yolların sonuna
> görünmez `\r` eklenmesini önler; Linux/Colab'da etkisizdir.
