# PhishLens günlük planı (3–31 Aralık 2026)

> Bu dosya `docs/tasks.yaml`'dan üretilir: `python scripts/plan.py md`. Elle düzenlemeyin.

Her görev bir GitHub issue'su. Görev kodu = dal adı = commit öneki (ör. `M-03`).
Varsayım: kişi başı günde ~2 saat. **Test kümesi config dondurulduktan sonra (O-04) tek seferlik açılır.**

## Hafta 1: Veri ve altyapı (bitiş: 9 Ara Çar)

| Tarih | Kod | Sorumlu | Görev | Bağımlılık |
|---|---|---|---|---|
| 3 Ara Per | **O-01** | Ortak | Kurulum ve repo turu |  |
| 3 Ara Per | **M-01** | Mehmet | Veriyi indir ve keşifsel analiz (EDA) |  |
| 3 Ara Per | **U-01** | Utku | Karakter sözlüğü (CharVocab) |  |
| 4 Ara Cum | **M-02** | Mehmet | Veri temizliği (clean_dataframe) | M-01 |
| 4 Ara Cum | **U-02** | Utku | Öğrenci CNN (StudentCNN) |  |
| 5 Ara Cmt | **M-03** | Mehmet | eTLD+1 ve sızıntısız gruplu bölme | M-02 |
| 5 Ara Cmt | **U-03** | Utku | URLDataset ve DataLoader | U-01 |
| 6 Ara Paz | **M-04** | Mehmet | Rastgele bölme ve bölme dosyalarını üret | M-03 |
| 6 Ara Paz | **U-04** | Utku | Eğitim döngüsü (train_model) – 1. gün | U-02, U-03 |
| 7 Ara Pzt | **M-05** | Mehmet | Baseline'lar ve TAVAN PİLOTU | M-04 |
| 7 Ara Pzt | **U-05** | Utku | Erken durdurma, checkpoint, predict_proba | U-04 |
| 8 Ara Sal | **M-06** | Mehmet | Öğretmen CNN (TeacherCNN) |  |
| 8 Ara Sal | **U-06** | Utku | Damıtma kaybı (distillation_loss) |  |
| 9 Ara Çar | **O-02** | Ortak | Toplantı: tavan kararı + hafta 1 PR'ları | M-05, U-05 |

## Hafta 2: Modeller ve damıtma (bitiş: 16 Ara Çar)

| Tarih | Kod | Sorumlu | Görev | Bağımlılık |
|---|---|---|---|---|
| 10 Ara Per | **M-07** | Mehmet | Öğretmen eğitimi (tohum 42, domain bölmesi) |  |
| 10 Ara Per | **U-07** | Utku | Damıtmasız öğrenci, 3 tohum |  |
| 11 Ara Cum | **M-08** | Mehmet | Öğretmen, kalan 2 tohum | M-07 |
| 11 Ara Cum | **U-08** | Utku | E2 damıtma ızgarası – 1. gün (T = 1, 2) | M-07 |
| 12 Ara Cmt | **M-09** | Mehmet | E3: rastgele bölme vs domain bölmesi | M-07 |
| 12 Ara Cmt | **U-09** | Utku | E2 – 2. gün (T = 4) ve config seçimi | U-08 |
| 13 Ara Paz | **M-10** | Mehmet | E4: URL uzunluğu 128 vs 256 | M-07 |
| 13 Ara Paz | **U-10** | Utku | Damıtılmış öğrenci, 3 tohum (seçilen config) | U-09 |
| 14 Ara Pzt | **M-11** | Mehmet | E6 hazırlık: ikinci veri seti (PhreshPhish) |  |
| 14 Ara Pzt | **U-11** | Utku | E5: verimlilik tablosu | U-10 |
| 15 Ara Sal | **M-12** | Mehmet | Şekil scripti |  |
| 15 Ara Sal | **U-12** | Utku | Layer Integrated Gradients |  |
| 16 Ara Çar | **O-03** | Ortak | Toplantı: CONFIG DONDURMA |  |

## Hafta 3: Test, XAI, analiz (bitiş: 23 Ara Çar)

| Tarih | Kod | Sorumlu | Görev | Bağımlılık |
|---|---|---|---|---|
| Tarih yok | **O-04** | Ortak | TEST KÜMESİ – tek seferlik final değerlendirme | O-03 |
| 18 Ara Cum | **U-13** | Utku | 1B Grad-CAM |  |
| 18 Ara Cum | **M-13** | Mehmet | Ana sonuç tabloları (E1, E3, E4, E6) | O-04 |
| 19 Ara Cmt | **U-14** | Utku | XAI vaka çalışmaları ve kısa yol kontrolü | U-13 |
| 19 Ara Cmt | **M-14** | Mehmet | Hata analizi | O-04 |
| 20 Ara Paz | **O-05** | Ortak | Sonuçları topla, README güncelle |  |
| 21 Ara Pzt | **M-15** | Mehmet | Rapor 1: giriş, veri, yöntem, deney düzeni |  |
| 21 Ara Pzt | **U-15** | Utku | Rapor 2: sonuçlar, damıtma, XAI, verimlilik |  |
| 22 Ara Sal | **O-06** | Ortak | Rapor 3: sınırlılıklar, sonuç, YZ beyanı |  |
| 23 Ara Çar | **O-07** | Ortak | Raporu birleştir ve çapraz oku |  |

## Hafta 4: Rapor ve sunum (bitiş: 31 Ara Per)

| Tarih | Kod | Sorumlu | Görev | Bağımlılık |
|---|---|---|---|---|
| 24 Ara Per | **O-08** | Ortak | Sunum slaytları (10 dk) |  |
| 26 Ara Cmt | **O-09** | Ortak | Kod dondurma ve v1.0 |  |
| 27 Ara Paz | **O-10** | Ortak | Sunum provası |  |
| 28 Ara Pzt | **O-11** | Ortak | Teslim |  |

## Görev ayrıntıları

### O-01: Kurulum ve repo turu
*3 Ara Per · Ortak* · dosyalar: `README.md, CONTRIBUTING.md, notebooks/colab_baslangic.ipynb`

Repoyu klonla, `pip install -r requirements.txt`, `pytest -q -rs` çalıştır (4 passed, 27 skipped görmelisin). Colab defterini T4'te aç, Drive bağlantısını kur. CONTRIBUTING.md'yi oku. Ortak Drive klasörünü (PhishLens/runs) aç ve paylaş.

**Bitti sayılır:** İkimizde de pytest çalışıyor · Colab'da repo klonlandı · Drive klasörü paylaşıldı

### M-01: Veriyi indir ve keşifsel analiz (EDA)
*3 Ara Per · Mehmet* · dosyalar: `scripts/download_data.py, notebooks/01_eda.ipynb`

`python scripts/download_data.py`. Defterde: satır sayısı, sınıf dağılımı, URL uzunluk histogramı (sınıf bazında), 128/256 karakteri aşan URL oranı, en sık 20 eTLD+1, tekrar eden URL sayısı. Her sınıftan 10 örnek URL'ye bak; meşru URL'ler çoğunlukla yalnızca ana sayfa mı? (tavan riski için ilk ipucu).

**Bitti sayılır:** 01_eda.ipynb repoda · Bulgular issue'ya 5 madde olarak yazıldı

### U-01: Karakter sözlüğü (CharVocab)
*3 Ara Per · Utku* · dosyalar: `src/phishlens/vocab.py`

fit, encode, truncation_rate. Sözlük yalnızca eğitimden; 0 = PAD, 1 = UNK, karakterler 2'den başlar.

**Bitti sayılır:** pytest tests/test_vocab.py → 5 passed

### M-02: Veri temizliği (clean_dataframe)
*4 Ara Cum · Mehmet* · dosyalar: `src/phishlens/data.py`

Etiketi çevir (1 = kimlik avı), boşlukları sil, şema/alan adını küçült, tekrarları ve çelişkili etiketleri at. Her adımda atılan satır sayısını yazdır.

**Bitti sayılır:** test_clean_* testleri geçiyor · Atılan satır sayıları issue'da

### U-02: Öğrenci CNN (StudentCNN)
*4 Ara Cum · Utku* · dosyalar: `src/phishlens/models.py`

Embedding(16) → Conv1d(32, k5) → Conv1d(64, k3) → global max pool → Dense(32) → 2 logit. padding_idx=0. last_conv_layers() da yazılsın.

**Bitti sayılır:** test_student_* geçiyor (≈12.5 bin parametre)

### M-03: eTLD+1 ve sızıntısız gruplu bölme
*5 Ara Cmt · Mehmet* · dosyalar: `src/phishlens/data.py`

registered_domain (tldextract, internetsiz) ve group_split (StratifiedGroupKFold, 20 katlama → 14/3/3). Projenin en kritik görevi.

**Bitti sayılır:** test_registered_domain ve test_group_split_* geçiyor · domain_overlap hepsi 0

### U-03: URLDataset ve DataLoader
*5 Ara Cmt · Utku* · dosyalar: `src/phishlens/train.py`

URLDataset (__len__, __getitem__ → LongTensor). make_loader hazır.

**Bitti sayılır:** test_dataset_items geçiyor

### M-04: Rastgele bölme ve bölme dosyalarını üret
*6 Ara Paz · Mehmet* · dosyalar: `src/phishlens/data.py, scripts/make_splits.py`

random_split (yalnızca E3 için). Sonra `python scripts/make_splits.py` gerçek veride; split_domain_summary.csv ve split_random_summary.csv'yi repoya ekle. Parquet dosyalarını Drive'a koy.

**Bitti sayılır:** test_random_split_leaks_domains geçiyor · results/tables/split_*_summary.csv repoda

### U-04: Eğitim döngüsü (train_model) – 1. gün
*6 Ara Paz · Utku* · dosyalar: `src/phishlens/train.py`

AdamW, epoch döngüsü, CrossEntropy, her epoch sonunda doğrulama makro-F1. (Erken durdurma ve checkpoint ertesi gün.)

**Bitti sayılır:** Döngü sentetik veride çalışıyor, kayıp düşüyor

### M-05: Baseline'lar ve TAVAN PİLOTU
*7 Ara Pzt · Mehmet* · dosyalar: `src/phishlens/baseline.py, scripts/run_baseline.py`

Çoğunluk + TF-IDF karakter n-gram + LR (C ∈ {0.1, 1, 10}, doğrulamada seçim). `python scripts/run_baseline.py` (domain) ve `--split-file data/processed/split_random.parquet` (random). Domain bölmesinde makro-F1 ≥ 0.98 ise script uyarı verir → E6 zorunlu.

**Bitti sayılır:** results/tables/baseline_*_val.json repoda · Tavan kararı için skor issue'da

### U-05: Erken durdurma, checkpoint, predict_proba
*7 Ara Pzt · Utku* · dosyalar: `src/phishlens/train.py`

patience=5, en iyi val makro-F1 ağırlıkları kaydedilip sonda geri yüklenir; damıtma için teacher argümanı (no_grad). predict_proba yaz.

**Bitti sayılır:** pytest tests/test_train.py → 2 passed

### M-06: Öğretmen CNN (TeacherCNN)
*8 Ara Sal · Mehmet* · dosyalar: `src/phishlens/models.py`

Embedding(32) → paralel Conv1d k∈{3,5,7} ×128 + BN + ReLU + global max → 384 → Dense(128) + Dropout → 2. last_conv_layers() da yazılsın.

**Bitti sayılır:** pytest tests/test_models.py → 5 passed (≈115 bin parametre)

### U-06: Damıtma kaybı (distillation_loss)
*8 Ara Sal · Utku* · dosyalar: `src/phishlens/distill.py`

(1-α)·CE + α·T²·KL. T² çarpanının nedenini PR açıklamasına bir cümleyle yaz (rapora girecek).

**Bitti sayılır:** pytest tests/test_distill.py → 4 passed · Tüm testler yeşil: 31 passed

### O-02: Toplantı: tavan kararı + hafta 1 PR'ları
*9 Ara Çar · Ortak*

M-05 sonucuna bak. Domain bölmesinde TF-IDF+LR ≥ 0.98 ise E6 ZORUNLU, M-11 öne çekilir. Açık PR'ları birlikte incele ve birleştir. `python scripts/train.py --model student --seed 42` ile gerçek veride ilk kısa koşu (duman testi).

**Bitti sayılır:** Karar issue'ya yazıldı (E6 zorunlu / isteğe bağlı) · main'de 31 test yeşil

### M-07: Öğretmen eğitimi (tohum 42, domain bölmesi)
*10 Ara Per · Mehmet* · dosyalar: `scripts/train.py`

`python scripts/train.py --model teacher --seed 42`. Eğitim süresini ve öğrenme eğrisini (history) not et. runs/ klasörünü Drive'a kopyala.

**Bitti sayılır:** runs/teacher_domain_L256_s42/result.json Drive'da · val makro-F1 issue'da

### U-07: Damıtmasız öğrenci, 3 tohum
*10 Ara Per · Utku* · dosyalar: `scripts/train.py`

`--model student --seed {42,123,2026}`. Bu, damıtmanın karşılaştırılacağı asıl baseline.

**Bitti sayılır:** 3 result.json Drive'da · val ortalama ± std issue'da

### M-08: Öğretmen, kalan 2 tohum
*11 Ara Cum · Mehmet*

Tohum 123 ve 2026. Öğrenciler hangi öğretmenden damıtılacak? Karar - tohum 42 öğretmeni (raporda belirt).

**Bitti sayılır:** 3 öğretmen koşusu Drive'da

### U-08: E2 damıtma ızgarası – 1. gün (T = 1, 2)
*11 Ara Cum · Utku*

`--model student --distill runs/teacher_domain_L256_s42/best.pt --T {1,2} --alpha 0.5 --seed 42`. Yalnızca DOĞRULAMA skorlarıyla karşılaştır.

**Bitti sayılır:** 2 koşu Drive'da

### M-09: E3: rastgele bölme vs domain bölmesi
*12 Ara Cmt · Mehmet*

Öğretmeni `--split-file data/processed/split_random.parquet` ile eğit (tohum 42). Rastgele bölmenin val skorunun domain bölmesine göre ne kadar şiştiğini tabloya yaz.

**Bitti sayılır:** results/tables/e3_split_protocol.csv repoda

### U-09: E2 – 2. gün (T = 4) ve config seçimi
*12 Ara Cmt · Utku*

T=4 koşusu; T ∈ {1,2,4} arasından en iyiyi VAL makro-F1'e göre seç, configs/best_distill.yaml olarak kaydet.

**Bitti sayılır:** results/tables/e2_distill_grid_val.csv repoda · configs/best_distill.yaml repoda

### M-10: E4: URL uzunluğu 128 vs 256
*13 Ara Paz · Mehmet*

Öğretmeni `--max-len 128` ile eğit; kesilme oranı (CharVocab.truncation_rate) ve val farkı.

**Bitti sayılır:** results/tables/e4_maxlen.csv repoda

### U-10: Damıtılmış öğrenci, 3 tohum (seçilen config)
*13 Ara Paz · Utku*

best_distill ayarıyla tohum 42, 123, 2026.

**Bitti sayılır:** 3 koşu Drive'da · Damıtılmış vs damıtmasız val tablosu issue'da

### M-11: E6 hazırlık: ikinci veri seti (PhreshPhish)
*14 Ara Pzt · Mehmet*

Hugging Face veri kartından LİSANSI kontrol et. URL + etiket sütunlarını çıkar, aynı clean_dataframe ile temizle, PhiUSIIL eğitimiyle çakışan domain'leri at (sızıntı!), tek bir test.parquet olarak kaydet (etiket 1 = kimlik avı). Lisans uygun değilse alternatif öner.

**Bitti sayılır:** data/processed/cross_test.parquet Drive'da · Lisans ve satır sayısı issue'da

### U-11: E5: verimlilik tablosu
*14 Ara Pzt · Utku*

`python scripts/measure_efficiency.py --runs <öğretmen> <damıtmasız> <damıtılmış>` AYNI makinede (Colab CPU). Parametre, MB, ms/URL.

**Bitti sayılır:** results/tables/efficiency.csv repoda

### M-12: Şekil scripti
*15 Ara Sal · Mehmet* · dosyalar: `scripts/make_figures.py`

result.json'lardan öğrenme eğrileri; test sonrası kullanılacak karmaşıklık matrisi ve PR eğrisi fonksiyonları (önce val üzerinde dene).

**Bitti sayılır:** results/figures/ altında val şekilleri

### U-12: Layer Integrated Gradients
*15 Ara Sal · Utku* · dosyalar: `src/phishlens/xai.py`

Captum LayerIntegratedGradients, embedding katmanı, PAD baseline. 5 val örneğinde dene.

**Bitti sayılır:** char_attributions_ig çalışıyor, örnek çıktı issue'da

### O-03: Toplantı: CONFIG DONDURMA
*16 Ara Çar · Ortak*

Hangi koşular teste girecek? (5 model × 3 tohum + E3/E4 tek tohum). runs/ listesini docs/final_runs.txt'ye yaz. Bu tarihten sonra hiperparametre değişmez.

**Bitti sayılır:** docs/final_runs.txt repoda · İkimiz de onayladık

### O-04: TEST KÜMESİ – tek seferlik final değerlendirme
*Tarih yok · Ortak*

Birlikte, aynı anda: `python scripts/evaluate_test.py --runs $(cat docs/final_runs.txt) --i-understand-test-is-final`. Baseline'lar için `run_baseline.py --split test`. E6 için `--split-file cross_test.parquet`. Sonuçlara bakıp HİÇBİR ayar değiştirilmez.

**Bitti sayılır:** results/tables/test_final.csv ve test_cross.csv repoda

### U-13: 1B Grad-CAM
*18 Ara Cum · Utku* · dosyalar: `src/phishlens/xai.py`

last_conv_layers üzerinde hook'larla 1B Grad-CAM; IG ile aynı örneklerde karşılaştır.

**Bitti sayılır:** grad_cam_1d çalışıyor

### M-13: Ana sonuç tabloları (E1, E3, E4, E6)
*18 Ara Cum · Mehmet*

test_final.csv'den ortalama ± std tablolar (metrics.mean_std_table), karmaşıklık matrisleri ve PR eğrileri.

**Bitti sayılır:** results/tables/e1_main.csv · results/figures/ test şekilleri

### U-14: XAI vaka çalışmaları ve kısa yol kontrolü
*19 Ara Cmt · Utku*

render_html (alan adı maskeli). Doğru/yanlış, kısa/uzun URL'lerden 8 örnek; öğretmen ve öğrenci aynı yere mi bakıyor? "https", "www", uzunluk gibi kısa yollara dayanıyor mu?

**Bitti sayılır:** results/figures/xai_*.html|png · 5 maddelik bulgu issue'da

### M-14: Hata analizi
*19 Ara Cmt · Mehmet*

Damıtılmış öğrencinin FN ve FP'lerinden 20'şer örnek (maskeli). Ortak örüntüler (URL kısaltıcılar, barındırma servisleri, uzun sorgular).

**Bitti sayılır:** results/tables/error_analysis.csv · Örüntüler issue'da

### O-05: Sonuçları topla, README güncelle
*20 Ara Paz · Ortak*

README'ye sonuç tablosu ve tekrar üretim komutları. Hangi şekil rapora, hangisi sunuma?

**Bitti sayılır:** README Sonuçlar bölümü dolu

### M-15: Rapor 1: giriş, veri, yöntem, deney düzeni
*21 Ara Pzt · Mehmet* · dosyalar: `docs/rapor/`

Problem, literatür, veri ve temizlik sayıları, eTLD+1 bölme gerekçesi, mimariler, eğitim ayarları, deney listesi.

**Bitti sayılır:** Taslak ortak belgede

### U-15: Rapor 2: sonuçlar, damıtma, XAI, verimlilik
*21 Ara Pzt · Utku* · dosyalar: `docs/rapor/`

E1–E6 sonuçları ve yorumları, T² açıklaması, XAI bulguları, verimlilik dengesi.

**Bitti sayılır:** Taslak ortak belgede

### O-06: Rapor 3: sınırlılıklar, sonuç, YZ beyanı
*22 Ara Sal · Ortak*

Dürüst raporlama (%15) - tutmayan hedefler, tavan etkisi, zamansal genelleme yok, toplama yanlılığı. PR'lardaki YZ notlarından beyan bölümü.

**Bitti sayılır:** Bölümler yazıldı

### O-07: Raporu birleştir ve çapraz oku
*23 Ara Çar · Ortak*

Her biri diğerinin bölümünü okur, düzeltir. Kaynaklar, şekil numaraları, tablo formatı.

**Bitti sayılır:** Rapor v1 hazır

### O-08: Sunum slaytları (10 dk)
*24 Ara Per · Ortak*

Mehmet 1–5 (problem, veri, sızıntısız bölme, baseline, öğretmen), Utku 6–10 (damıtma, verimlilik, XAI, sınırlılıklar, sonuç).

**Bitti sayılır:** Slaytlar hazır

### O-09: Kod dondurma ve v1.0
*26 Ara Cmt · Ortak*

Temiz klondan README'deki komutlarla tekrar üretim denemesi, gereksiz dosyaları sil, `git tag v1.0`.

**Bitti sayılır:** v1.0 etiketi · Temiz klonda testler yeşil

### O-10: Sunum provası
*27 Ara Paz · Ortak*

Süre tut (10 dk), olası soruları birbirinize sorun - neden eTLD+1? T² neden? Damıtma neden işe yaradı/yaramadı? Her biri diğerinin kısmını da anlatabilmeli.

**Bitti sayılır:** İki prova yapıldı

### O-11: Teslim
*28 Ara Pzt · Ortak*

Rapor PDF + GitHub bağlantısı + slaytlar LMS'e. 29–31 Aralık tampon.

**Bitti sayılır:** LMS'e yüklendi
