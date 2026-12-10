# O-04: Test günü komutları

> Bu belge O-03'te ikimiz onaylayınca donar. Test sonuçlarına bakıldıktan sonra
> hiçbir koşu, ayar ya da eşik değiştirilmez; sonuçlar olduğu gibi raporlanır.

## Teste giren koşular (`docs/final_runs.txt`)

| Satır | Koşu | Deney | Durum |
|---|---|---|---|
| 1–3 | `teacher_domain_L256_s{42,123,2026}` | E1 öğretmen | hazır (M-07, M-08) |
| 4–6 | `student_domain_L256_s{42,123,2026}` | E1/E2 damıtmasız öğrenci | hazır (U-07) |
| 7–9 | `distilled_domain_L256_s{42,123,2026}_T1_a0.5` | E1/E2 damıtılmış öğrenci | hazır (U-10) |
| 10 | `teacher_random_L256_s42` | E3 rastgele bölme | hazır (M-09; Drive'dan, val yeniden hesaplandı: 0.99829) |
| 11 | `teacher_domain_L128_s42` | E4 max_len 128 | hazır (M-10; Drive'dan, val yeniden hesaplandı: 0.99755) |

- İlk 9 satır E1, E2 ve E6'nın koşularıdır; E3/E4 koşuları E6'ya girmez.
- E2 ızgarasındaki T = 2 ve T = 4 koşuları teste **girmez**: seçim doğrulama kümesinde yapıldı (T = 1).
- `evaluate_test.py` her koşuyu kendi `result.json`'undaki bölme dosyasının test kümesinde değerlendirir
  (E3 koşusu rastgele bölmenin testinde, E4 koşusu alan adı bölmesinin testinde).

## Ön kontrol (O-03'te, test kümesine dokunmadan)

```bash
for r in $(tr -d '\r' < docs/final_runs.txt); do test -f $r/best.pt -a -f $r/vocab.json -a -f $r/result.json && echo "var  $r" || echo "YOK  $r"; done
```

Her koşunun bölme dosyası bu bilgisayarda bulunabiliyor mu (başka bilgisayarda mutlak yolla eğitilen
koşular için `resolve_split_file` aynı adlı dosyayı `data/processed/` altında arar):

```bash
python -c "import sys,json;sys.path.insert(0,'src');from phishlens.utils import resolve_split_file;[print(r,'->',resolve_split_file(json.load(open(r+'/result.json',encoding='utf-8'))['config']['data']['split_file'])) for r in open('docs/final_runs.txt').read().split()]"
```

```bash
pytest -q
```

PhreshPhish dosyasının ikimizde aynı olduğunu doğrula (parquet'in bayt hash'i pyarrow sürümüne göre
değiştiği için içerik hash'i kullanılır; beklenen `122761 3fee96da3c0895c1`):

```bash
python -c "import hashlib,pandas as pd;c=pd.read_parquet('data/processed/cross_test.parquet');print(len(c),hashlib.sha256('\n'.join(sorted(c.url+'\t'+c.label.astype(str))).encode()).hexdigest()[:16])"
```

## Komutlar (birlikte, bu sırayla)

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

3. E6, ikinci veri seti: yalnızca öğrenciler (4–9. satırlar). Öğretmenlerin ve baseline'ın E6 sonucu
   PhreshPhish erken açıldığı için zaten alındı (`test_cross.csv`, PR 80; `baseline_split_domain_val.json`
   içindeki `cross`, PR 81); onların üzerine yazmamak için ayrı dosyaya yazılır:

```bash
python scripts/evaluate_test.py --runs $(tr -d '\r' < docs/final_runs.txt | sed -n 4,9p) --split-file data/processed/cross_test.parquet --out results/tables/test_cross_students.csv --i-understand-test-is-final
```

Çıktılar: `results/tables/test_final.csv`, `results/tables/test_cross_students.csv`,
`results/tables/baseline_split_*_test.json`. Hepsi aynı gün tek PR ile repoya girer.

## Açık konular (O-03'te karar)

- **E6 baseline'ı:** çözüldü. `run_baseline.py --cross-file` (PR 81) TF-IDF + LR'yi PhiUSIIL'de eğitip
  PhreshPhish'te değerlendiriyor; normalizasyonsuz sonuç makro-F1 0.346. Test günü yeniden koşulmaz.
- **E3/E4 koşuları:** çözüldü; 10. ve 11. satırlar Drive'da ve Utku'nun `runs/` klasöründe. Bu iki
  koşunun `result.json`'unda bölme dosyası Mehmet'in bilgisayarındaki mutlak yol olduğundan
  `evaluate_test.py` ve `make_figures.py` artık `resolve_split_file` kullanıyor.
- **PhreshPhish:** iki bilgisayarda içerik hash'i aynı (`122761 3fee96da3c0895c1`).

> Not: Komutlardaki `tr -d '\r'`, dosya Windows'ta CRLF satır sonlarıyla açıldığında yolların sonuna
> görünmez `\r` eklenmesini önler; Linux/Colab'da etkisizdir.
