# Rapor 1: Giriş, veri, yöntem, deney düzeni (M-15 taslağı)

> **Durum:** Taslak. Sayılar `results/tables/` altındaki dosyalardan alınmıştır. Bölüm 4 (sonuçlar) için
> `u15_sonuclar.md`, bölüm 5–7 (sınırlılıklar, sonuç, yapay zekâ beyanı) için `o06_sinirliliklar.md`.
> Mimari ayrıntıları `docs/mimari.md` dosyasındadır.

## 1. Giriş

Kimlik avı (phishing) saldırıları kullanıcıyı sahte bir adrese yönlendirir. Bir URL'nin sayfaya bağlanmadan,
yalnızca metnine bakılarak sınıflandırılması hızlıdır ve kullanıcının tarayıcısında çalışabilir; ancak URL'nin
kendisi sınırlı bilgi taşır. Karakter düzeyindeki derin modeller (Le vd., 2018, URLNet) bu iş için kullanılmıştır.

Bu projede iki soru sorduk:

1. **Küçük bir model büyüğünün başarısına ulaşabilir mi?** Büyük bir karakter tabanlı 1B-CNN'in (öğretmen,
   114.306 parametre) bilgisini bilgi damıtma (Hinton vd., 2015) ile 12.034 parametreli bir CNN'e (öğrenci)
   aktarıp, aynı öğrencinin damıtmasız eğitilmiş hâliyle karşılaştırdık.
2. **Bu başarı gerçek mi?** Yüksek bir skorun veri setinin biçiminden mi yoksa kimlik avı sinyalinden mi
   geldiğini, alan adına göre sızıntısız bölme, bir TF-IDF + lojistik regresyon baseline'ı, açıklanabilirlik
   yöntemleri ve ikinci, bağımsız bir veri seti ile sınadık.

Katkılarımız: (i) alan adı (eTLD+1) bazlı sızıntısız bölme ve tek seferlik test protokolü; (ii) damıtmanın bu
veri setinde fayda sağlamadığının üç tohumla gösterilmesi ve nedeninin (tavan etkisi) belirlenmesi;
(iii) yüksek skorun bir biçim kısa yoluna dayandığının gösterilmesi (yol/şema farkı) ve ikinci veri setinde
çöküşün ölçülmesi; (iv) dağılım kaymasına karşı karma eğitim ve gerçekçi işletme noktası analizi (ek analiz);
(v) URL üzerinde karakter bazında açıklama gösteren bir tarayıcı demosu.

## 2. Veri

**PhiUSIIL** (Prasad ve Chandra, 2024; UCI ID 967, CC BY 4.0) ana veri setidir. Temizlikten sonra 235.358 URL
kalır (`split_domain_summary.csv`). Etiket: 1 = kimlik avı, 0 = meşru.

**Bölme.** URL'ler kayıtlı alan adına (eTLD+1) göre bölünür; aynı sitenin bütün URL'leri tek kümede kalır, böylece
test kümesinde eğitimde görülmüş bir site bulunmaz. Rastgele bölme yalnızca E3'te karşılaştırma için kullanıldı.

| Bölme | URL | Kimlik avı oranı | Alan adı |
|---|---|---|---|
| Eğitim | 163.818 | 0.424 | 125.822 |
| Doğrulama | 35.100 | 0.424 | 27.362 |
| Test | 36.440 | 0.445 | 22.325 |

Test kümesi proje boyunca bir kez, 18 Aralık'ta, ayarlar dondurulduktan sonra açıldı. Model, eşik ve
sıcaklık seçimi yalnızca doğrulamada yapıldı.

**PhreshPhish** (Dalton vd., 2025; Hugging Face) ikinci, bağımsız dış kümedir (E6). PhiUSIIL eğitim ve doğrulama alan adlarıyla
çakışan 45.295 satır çıkarıldıktan sonra 122.761 URL kaldı (76.330 meşru, 46.431 kimlik avı; 60.197 alan adı;
`cross_dataset_manifest.json`). Bu küme üzerinde eğitim, eşik ayarı ya da model seçimi yapılmadı; ek analizlerde
(E7, E8) eğitim kısmı kullanıldı ve bu açıkça belirtildi. PhreshPhish, PhiUSIIL testinden önce açıldı;
normalizasyonlu modeller ona bakılarak tasarlandı (Bölüm 5.4).

![Şekil 1. PhiUSIIL'de URL uzunluğu dağılımı (kırmızı: kimlik avı, yeşil: meşru).](../../results/figures/url_length_distribution.png)

**Biçim kısa yolu.** PhiUSIIL'de meşru URL'lerin hiçbirinde yol (path) yok; PhreshPhish'te meşru URL'lerin yaklaşık
%90'ında var (`format_stats.csv`). Bu fark Bölüm 4.5–4.6'da modelin davranışını açıklıyor.

**Etik.** Gerçek kimlik avı bağlantılarına ağ isteği gönderilmez; rapor ve sunumda alan adları maskelenir.

## 3. Yöntem

**Ön işleme.** URL karakter dizisi olarak ele alınır. Sözlük yalnızca eğitim kümesinden kurulur (0 = PAD,
1 = UNK); URL 256 karaktere kesilir veya sağdan sıfırlarla doldurulur (E4'te 128 ile karşılaştırılır). Üç
normalizasyon düzeyi denendi: `none` (ham, ana), `basic` ve `host` (yalnızca alan adı; ek analiz).

**Öğretmen.** `Embedding(V, 32)` → paralel `Conv1d(32→128)`, çekirdek 3, 5, 7, her biri BatchNorm + ReLU + global
max-pooling → birleştirme (384) → `Linear(384→128)` + ReLU + Dropout(0.3) → `Linear(128→2)`. 114.306 parametre.

**Öğrenci.** `Embedding(V, 16)` → `Conv1d(16→32, k=5)` → `Conv1d(32→64, k=3)` → global max → `Linear(64→32)` →
`Linear(32→2)`. 12.034 parametre (öğretmenden 9,5 kat küçük).

**Baseline.** Karakter n-gram (1–5) TF-IDF + lojistik regresyon (C ∈ {0.1, 1, 10}, doğrulamada seçildi) ve çoğunluk
sınıfı.

**Eğitim.** AdamW (öğrenme oranı 1e-3, ağırlık azaltma 1e-4), batch 256, en çok 25 epoch, doğrulama
makro-F1'ine göre erken durdurma (sabır 5), üç tohum: 42, 123, 2026. Sonuçlar tohumlar arası ortalama ± standart
sapma (ddof = 1) olarak verilir.

![Şekil 2. Öğretmenin eğitim kaybı ve doğrulama makro-F1'i (üç tohum).](../../results/figures/teacher_training_curves.png)

**Damıtma.** Öğrenci kaybı L = (1 − α)·CE(y, z_s) + α·T²·KL(softmax(z_t/T) ‖ softmax(z_s/T)); öğretmen donuktur.
T ∈ {1, 2, 4} ve α ∈ {0, 0.5} doğrulamada denendi; T = 1, α = 0.5 seçildi. Damıtmada tohum 42 öğretmeni kullanıldı.
Ek analizde öğrenci üç farklı öğretmenin (CNN; çift yönlü GRU, Cho vd., 2014; Transformer, Vaswani
vd., 2017) yumuşatılmış olasılıklarının ortalamasından da eğitildi; kayıp aynıdır (Bölüm 4.7).

**Metrikler.** Ana metrik makro-F1; ayrıca kimlik avı precision / recall / F1, FPR, PR-AUC, ROC-AUC ve karışıklık
matrisi. Eşik 0.5; E7'de eşik doğrulamada seçildi.

**Açıklanabilirlik.** Integrated Gradients (Sundararajan vd., 2017) ve Grad-CAM (Selvaraju vd., 2017) ile karakter
düzeyinde atıf; açıklamalar URL biçiminin (şema, yol) kararı nasıl belirlediğini göstermek için kullanıldı (Bölüm 4.5).

**Deney listesi.**

| Kod | Deney | Bölüm |
|---|---|---|
| E1 | Ana karşılaştırma: çoğunluk, TF-IDF + LR, öğretmen, damıtmasız ve damıtılmış öğrenci | 4.1 |
| E2 | Damıtma ablasyonu: T ∈ {1, 2, 4}, α ∈ {0, 0.5} | 4.2 |
| E3 | Bölme protokolü: rastgele ve alan adına göre | 4.3 |
| E4 | URL uzunluğu: 128 ve 256 | 4.3 |
| E5 | Verimlilik: parametre, boyut, CPU ms/URL | 4.4 |
| XAI | Integrated Gradients, Grad-CAM, kısa yol testleri | 4.5 |
| E6 | Veri setleri arası genelleme (PhreshPhish) | 4.6 |
| E7 | Karma eğitim, eşik seçimi, daha fazla veri, çok öğretmenli damıtma (ek analiz) | 4.7 |
| E8 | Gerçekçi işletme noktası ve gerçek-site denemesi (ek analiz) | 4.8 |

**Demo.** `demo/` altında tarayıcıda çalışan, sunucuya URL göndermeyen bir arayüz: öğrenci ve öğretmen ağırlıkları
JavaScript'e aktarıldı, karakter bazında açıklama gösterilir. Popüler siteler için modelden
önce çalışan, kapatılabilen bir beyaz liste vardır; modelin ham olasılığı ayrıca gösterilir (Bölüm 4.8).

## Kaynaklar (bu bölüm için)
- Prasad, A., Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL detection framework. Computers & Security.
- Le, H., Pham, Q., Sahoo, D., Hoi, S. C. H. (2018). URLNet: Learning a URL Representation with Deep Learning for Malicious URL Detection. arXiv:1802.03162.
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Cho, K. vd. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. EMNLP.
- Vaswani, A. vd. (2017). Attention Is All You Need. NeurIPS.
- Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.
- Selvaraju, R. R. vd. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV.
- Dalton, T. vd. (2025). PhreshPhish: A Real-World, High-Quality, Large-Scale Phishing Website Dataset and Benchmark. arXiv:2507.10854. (Veri: Hugging Face; sürüm bilgisi `results/tables/cross_dataset_manifest.json`.)
