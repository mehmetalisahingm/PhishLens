# data/

Bu klasör **git'e girmez** (yalnızca bu dosya girer). Veriyi herkes kendi ortamında indirir:

```bash
python scripts/download_data.py          # PhiUSIIL → data/raw/
python scripts/make_splits.py            # temizlik + bölmeler → data/processed/
```

Beklenen yapı:

```
data/
├── raw/PhiUSIIL_Phishing_URL_Dataset.csv
└── processed/
    ├── clean.parquet            # temizlenmiş tam veri (url, label, domain)
    ├── split_domain.parquet     # ana bölme: eTLD+1 gruplu (split sütunu: train/val/test)
    └── split_random.parquet     # yalnızca E3 karşılaştırması için
```

Etiket kuralı (kodun her yerinde): **1 = kimlik avı (phishing), 0 = meşru.**
Kaynak veride tersidir (0 = phishing, 1 = legitimate); `clean_dataframe` bunu çevirir.
