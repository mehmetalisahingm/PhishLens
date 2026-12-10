# PhishLens web demosu

Bağlantıyı yapıştırınca modelin kararını ve her karakterin kararı nasıl etkilediğini gösteren statik sayfa.
Sunucu kodu yok; çıkarım tarayıcıda çalışır, URL hiçbir yere gönderilmez.

## Dosyalar
- `index.html`: arayüz
- `lens.js`: CNN çıkarımı (bağımlılıksız; PyTorch ile logit farkı ≈ 2·10⁻⁴)
- `models/small.js`, `models/large.js`: dışa aktarılmış ağırlıklar (`scripts/export_web_model.py`)

## Yayınlama (ör. mehmetalisahin.com.tr/phishlens/)
`demo/` klasörünü olduğu gibi sitenin bir alt klasörüne yükle. Başka ayar gerekmez; `file://` ile açınca da çalışır.
Yerelde denemek için: `python -m http.server 8791 --directory demo` → http://localhost:8791

## Modeli yenilemek
```
python scripts/export_web_model.py --run runs/<koşu> --key small --out demo/models/small.js --label "Küçük model" \
  --meta '{"phresh_f1":0.89,"phresh_fpr":0.12,"phresh_recall":0.91,"thr_careful":0.89}'
```
`thr_careful`, `scripts/select_threshold.py` ile karma val'den seçilir (recall ≥ 0,90 koşulunda en düşük FPR).
Sayfadaki "PhreshPhish testi" rakamları `results/tables/test_cross_mixed*.csv` dosyalarından gelir.
