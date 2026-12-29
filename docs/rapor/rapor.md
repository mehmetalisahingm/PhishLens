<!-- Bu dosya scripts/build_report.py ile üretilir; elle düzenlemeyin. -->

# Karakter tabanlı 1B CNN ve bilgi damıtma ile kimlik avı URL tespiti

**PhishLens** · YZM393 Yapay Sinir Ağları dönem projesi · Samsun Üniversitesi · 2026–2027 Güz

Hazırlayanlar: Mehmet Ali Şahin, Utku `[soyadı]` · Kod: <https://github.com/mehmetalisahingm/PhishLens>

## Özet

Bu projede bir URL'nin kimlik avı olup olmadığını, sayfaya bağlanmadan yalnızca karakterlerine bakarak
tahmin ettik. 114 306 parametreli bir öğretmen CNN'in bilgisini 12 034 parametreli bir öğrenciye bilgi damıtma
ile aktardık ve sonuçları, aynı sitenin URL'lerinin eğitim ve teste birlikte düşmediği alan adı bazlı bölmede
ölçtük. PhiUSIIL test kümesinde öğretmen 0.99928, damıtmasız öğrenci 0.99924, damıtılmış öğrenci 0.99925 makro-F1
aldı; TF-IDF + lojistik regresyon 0.9987'de kaldı. Öğrenci 9.5 kat daha küçük ve yaklaşık 5 kat daha hızlı, ama
damıtma bu veri setinde ölçülebilir bir kazanç sağlamadı.

Açıklanabilirlik analizi bu yüksek skorların büyük ölçüde URL'nin biçiminden (`https://www.` ve yolun olmaması)
geldiğini gösterdi. İkinci bir veri setinde (PhreshPhish) aynı modellerin makro-F1'i yaklaşık 0.25'e düştü ve meşru
URL'lerin neredeyse tamamı kimlik avı sayıldı. Ek analizlerde karma eğitim bu çöküşü büyük ölçüde giderdi
(yaklaşık 0.90) ve üç farklı öğretmenden damıtılan öğrenci damıtmasızı üç tohumda da geçti (0.9081 ve 0.9032), ancak
yanlış alarm oranı tek başına kullanım için yüksek kaldı.

## 1. Giriş

Kimlik avı (phishing) saldırıları kullanıcıyı sahte bir adrese yönlendirir. Bir URL'nin sayfaya bağlanmadan,
yalnızca metnine bakılarak sınıflandırılması hızlıdır ve kullanıcının tarayıcısında çalışabilir; ancak URL'nin
kendisi sınırlı bilgi taşır. Karakter düzeyindeki derin modeller (Le vd., 2018, URLNet) bu iş için kullanılmıştır.

Bu projede iki soru sorduk:

1. **Küçük bir model büyüğünün başarısına ulaşabilir mi?** Büyük bir karakter tabanlı 1B-CNN'in (öğretmen,
   114 306 parametre) bilgisini bilgi damıtma (Hinton vd., 2015) ile 12 034 parametreli bir CNN'e (öğrenci)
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

**PhiUSIIL** (Prasad ve Chandra, 2024; UCI ID 967, CC BY 4.0) ana veri setidir. Temizlikten sonra 235 358 URL
kalır (`split_domain_summary.csv`). Etiket: 1 = kimlik avı, 0 = meşru.

**Bölme.** URL'ler kayıtlı alan adına (eTLD+1) göre bölünür; aynı sitenin bütün URL'leri tek kümede kalır, böylece
test kümesinde eğitimde görülmüş bir site bulunmaz. Rastgele bölme yalnızca E3'te karşılaştırma için kullanıldı.

**Tablo 1.** Alan adı bazlı bölmenin özeti

| Bölme | URL | Kimlik avı oranı | Alan adı |
|---|---|---|---|
| Eğitim | 163 818 | 0.424 | 125 822 |
| Doğrulama | 35 100 | 0.424 | 27 362 |
| Test | 36 440 | 0.445 | 22 325 |

Test kümesi proje boyunca bir kez, 18 Aralık'ta, ayarlar dondurulduktan sonra açıldı. Model, eşik ve
sıcaklık seçimi yalnızca doğrulamada yapıldı.

**PhreshPhish** (Dalton vd., 2025; Hugging Face) ikinci, bağımsız dış kümedir (E6). PhiUSIIL eğitim ve doğrulama alan adlarıyla
çakışan 45 295 satır çıkarıldıktan sonra 122 761 URL kaldı (76 330 meşru, 46 431 kimlik avı; 60 197 alan adı;
`cross_dataset_manifest.json`). Bu küme üzerinde eğitim, eşik ayarı ya da model seçimi yapılmadı; ek analizlerde
(E7, E8) eğitim kısmı kullanıldı ve bu açıkça belirtildi. PhreshPhish, PhiUSIIL testinden önce açıldı;
normalizasyonlu modeller ona bakılarak tasarlandı (Bölüm 5.4).

![Şekil 1](../../results/figures/url_length_distribution.png)

**Şekil 1.** PhiUSIIL'de sınıflara göre URL uzunluğu dağılımı (kırmızı: kimlik avı, yeşil: meşru)

**Biçim kısa yolu.** PhiUSIIL'de meşru URL'lerin hiçbirinde yol (path) yok; PhreshPhish'te meşru URL'lerin yaklaşık
%90'ında var (`format_stats.csv`). Bu fark Bölüm 4.5–4.6'da modelin davranışını açıklıyor.

**Etik.** Gerçek kimlik avı bağlantılarına ağ isteği gönderilmez; rapor ve sunumda alan adları maskelenir.

## 3. Yöntem

**Ön işleme.** URL karakter dizisi olarak ele alınır. Sözlük yalnızca eğitim kümesinden kurulur (0 = PAD,
1 = UNK); URL 256 karaktere kesilir veya sağdan sıfırlarla doldurulur (E4'te 128 ile karşılaştırılır). Üç
normalizasyon düzeyi denendi: `none` (ham, ana), `basic` ve `host` (yalnızca alan adı; ek analiz).

**Öğretmen.** `Embedding(V, 32)` → paralel `Conv1d(32→128)`, çekirdek 3, 5, 7, her biri BatchNorm + ReLU + global
max-pooling → birleştirme (384) → `Linear(384→128)` + ReLU + Dropout(0.3) → `Linear(128→2)`. 114 306 parametre.

**Öğrenci.** `Embedding(V, 16)` → `Conv1d(16→32, k=5)` → `Conv1d(32→64, k=3)` → global max → `Linear(64→32)` →
`Linear(32→2)`. 12 034 parametre (öğretmenden 9.5 kat küçük).

**Baseline.** Karakter n-gram (1–5) TF-IDF + lojistik regresyon (C ∈ {0.1, 1, 10}, doğrulamada seçildi) ve çoğunluk
sınıfı.

**Eğitim.** AdamW (öğrenme oranı 1e-3, ağırlık azaltma 1e-4), batch 256, en çok 25 epoch, doğrulama
makro-F1'ine göre erken durdurma (sabır 5), üç tohum: 42, 123, 2026. Sonuçlar tohumlar arası ortalama ± standart
sapma (ddof = 1) olarak verilir.

**Damıtma.** Öğrenci kaybı L = (1 − α)·CE(y, z_s) + α·T²·KL(softmax(z_t/T) ‖ softmax(z_s/T)); öğretmen donuktur.
T ∈ {1, 2, 4} ve α ∈ {0, 0.5} doğrulamada denendi; T = 1, α = 0.5 seçildi. Damıtmada tohum 42 öğretmeni kullanıldı.
Ek analizde öğrenci üç farklı öğretmenin (CNN; çift yönlü GRU, Cho vd., 2014; Transformer, Vaswani vd., 2017)
yumuşatılmış olasılıklarının ortalamasından da eğitildi; kayıp aynıdır (Bölüm 4.7).

**Metrikler.** Ana metrik makro-F1; ayrıca kimlik avı precision / recall / F1, FPR, PR-AUC, ROC-AUC ve karışıklık
matrisi. Eşik 0.5; E7'de eşik doğrulamada seçildi.

**Açıklanabilirlik.** Integrated Gradients (Sundararajan vd., 2017) ve Grad-CAM (Selvaraju vd., 2017) ile karakter
düzeyinde atıf; açıklamalar URL biçiminin (şema, yol) kararı nasıl belirlediğini göstermek için kullanıldı (Bölüm 4.5).

**Deney listesi.**

**Tablo 2.** Deney listesi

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
JavaScript'e aktarıldı, karakter bazında açıklama gösterilir. Modelden önce, açılıp
kapatılabilen bir beyaz liste katmanı vardır; modelin kendi olasılığını değiştirmez ve raporlanan sayılara girmez (Bölüm 4.8).

## 4. Sonuçlar

Aksi belirtilmedikçe tablolardaki sayılar **doğrulama** kümesindendir; test sayıları ayrıca "Test" diye belirtilir. Teste giren 11 koşu (`docs/final_runs.txt`) test sonuçlarına bakıldıktan sonra değiştirilmedi. §4.7 ve §4.8 ek analizdir.

Ortak düzen: alan adı (eTLD+1) bazlı sızıntısız bölme, `max_len` = 256, tohumlar 42, 123, 2026,
ortalama ± standart sapma (ddof = 1). Etiket: 1 = kimlik avı, 0 = meşru.

### 4.1 E1: Ana karşılaştırma

**Tablo 3.** Ana karşılaştırma, doğrulama (PhiUSIIL, alan adı bölmesi)

| Model | Parametre | Makro-F1 | Kimlik avı recall | FPR | PR-AUC |
|---|---|---|---|---|---|
| Çoğunluk sınıfı | – | 0.3656 | 0.0000 | 0.0000 | 0.4237 |
| TF-IDF + lojistik regresyon (C = 10) | – | 0.9963 | 0.9915 | 0.0000 | 0.9984 |
| Öğretmen CNN | 114 306 | 0.99757 ± 0.00004 | 0.99444 ± 0.00014 | 0.00003 ± 0.00006 | 0.99849 ± 0.00004 |
| Öğrenci CNN, damıtmasız | 12 034 | 0.99748 ± 0.00009 | 0.99431 ± 0.00014 | 0.00008 ± 0.00008 | 0.99844 ± 0.00006 |
| Öğrenci CNN, damıtılmış (T = 1, α = 0.5) | 12 034 | 0.99748 ± 0.00006 | 0.99428 ± 0.00020 | 0.00007 ± 0.00006 | 0.99858 ± 0.00001 |

Öğretmen makro-F1'i tohum başına 0.99761 / 0.99758 / 0.99752 (42 / 123 / 2026); FN 82 / 81 / 85.
Damıtmada yalnızca tohum 42 öğretmeni kullanıldı. Öğretmen ile öğrenciler arasındaki makro-F1 farkı
~0.0001'dir; damıtılmış öğrencinin PR-AUC'si (0.99858) öğretmeninkinden (0.99849) bile biraz yüksektir.

**Test (PhiUSIIL, alan adına göre bölme, eşik 0.5; `results/tables/test_final.csv`, `baseline_split_domain_test.json`).**

**Tablo 4.** Ana karşılaştırma, test (PhiUSIIL, alan adı bölmesi, eşik 0.5)

| Model | Makro-F1 | Kimlik avı recall | FPR | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|
| Çoğunluk sınıfı | 0.3569 | 0.0000 | 0.0000 | 0.4451 | 0 | 16 221 |
| TF-IDF + lojistik regresyon (C = 10) | 0.9987 | 0.9972 | 0.0000 | 0.9997 | 0 | 45 |
| Öğretmen CNN (3 tohum) | 0.99928 ± 0.00003 | 0.99848 ± 0.00004 | 0.00007 ± 0.00003 | 0.99962 ± 0.00004 | 1 / 2 / 1 | 24 / 25 / 25 |
| Öğrenci CNN, damıtmasız (3 tohum) | 0.99924 ± 0.00004 | 0.99850 ± 0.00004 | 0.00015 ± 0.00009 | 0.99961 ± 0.00004 | 2 / 2 / 5 | 24 / 25 / 24 |
| Öğrenci CNN, damıtılmış (3 tohum) | 0.99925 ± 0.00008 | 0.99848 ± 0.00007 | 0.00012 ± 0.00016 | 0.99961 ± 0.00001 | 6 / 1 / 0 | 24 / 26 / 24 |

(Test kümesi 36 440 URL: 20 219 meşru, 16 221 kimlik avı. Tohum sırası 42 / 123 / 2026, std ddof = 1.)

Test sonuçları doğrulamayla aynı tabloyu veriyor ve hatalar birkaç URL düzeyinde: üç model türü de 24–26
kimlik avı URL'sini kaçırıyor ve 0–6 meşru URL'ye yanlış alarm veriyor. Modeller arasındaki fark (≤ 0.0001)
tohumlar arası oynamayla aynı büyüklükte. Doğrulamadan farklı olarak CNN'lerin TF-IDF + LR'ye üstünlüğü
~0.0005 (doğrulamada ~0.001); fark tek bir veri setinde bu büyüklükte olduğundan CNN'in kesin üstünlüğü olarak
okunmamalı. Kaçırılan kimlik avı sayısı (24–26) üç model türünde ve tüm tohumlarda neredeyse aynı; bu, kalan hataların
mimariden çok URL'lerin kendisinden kaynaklandığına işaret ediyor olabilir, ama bu bir hipotezdir.

**Yorum.** Bütün öğrenilen modeller doğrulama makro-F1'inde 0.996–0.998 aralığında; aralarındaki
farklar tohumlar arası oynamayla (~0.0001) aynı büyüklükte. Karakter tabanlı CNN'ler TF-IDF + LR'yi
yalnızca ~0.001 geçiyor.
Bu tavan etkisinin nedeni Bölüm 4.5'te gösterilmektedir: veri setinde meşru
URL'lerin tamamı aynı biçimde (`https://www.<alan adı>`, yol yok).

![Şekil 2](../../results/figures/val_curves_teacher.png)

**Şekil 2.** Öğretmenin eğitim kaybı ve doğrulama makro-F1'i (3 tohum; nokta seçilen epoch)

![Şekil 3](../../results/figures/val_teacher_s42_confusion.png)

**Şekil 3.** Öğretmenin karışıklık matrisi (doğrulama, tohum 42)

### 4.2 E2: Bilgi damıtma

**Kayıp.** Öğrenci, `L = (1 − α)·CE(y, z_s) + α·T²·KL(softmax(z_t / T) ‖ softmax(z_s / T))` ile
eğitildi; öğretmen donuk tutuldu (gradyan almaz, `eval` modunda).

**T² neden var.** Logitler T'ye bölündüğünde yumuşak hedef teriminin gradyanı yaklaşık 1/T² oranında
küçülür. T² ile çarpmak bu terimi sıcaklıktan bağımsız olarak CE ile aynı ölçekte tutar; böylece α'nın
anlamı T değiştikçe kaymaz (Hinton vd., 2015). Sentetik bir partide KL teriminin öğrenci logitlerine göre
gradyan normu:

**Tablo 5.** Yumuşak hedef teriminin gradyan normu

| T | T² ile | T² olmadan |
|---|---|---|
| 1 | 0.0600 | 0.0600 |
| 2 | 0.0707 | 0.0177 |
| 4 | 0.0751 | 0.0047 |
| 8 | 0.0764 | 0.0012 |

**Sıcaklık ızgarası** (α = 0.5, tohum 42, yalnızca doğrulama; `results/tables/e2_distill_grid_val.csv`):

**Tablo 6.** Sıcaklık ızgarası, doğrulama (tohum 42)

| Koşu | Makro-F1 | Recall | FPR | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|
| Damıtmasız (α = 0) | 0.99740 | 0.99415 | 0.00010 | 0.99837 | 2 | 87 |
| T = 1 | **0.99755** | 0.99449 | 0.00010 | **0.99856** | 2 | 82 |
| T = 2 | 0.99746 | 0.99469 | 0.00040 | 0.99847 | 8 | 79 |
| T = 4 | 0.99746 | 0.99435 | 0.00015 | 0.99840 | 3 | 84 |

Önceden belirlenen kurala göre en yüksek doğrulama makro-F1'i veren T = 1 seçildi
(`configs/best_distill.yaml`). Üç sıcaklık arasındaki fark en fazla 0.00009'dur; bu, tohumlar arası
standart sapmanın altındadır. Dolayısıyla seçim pratikte gürültü düzeyindedir ve sıcaklığın anlamlı bir
etkisi gözlenmemiştir.

**Üç tohum** (`results/tables/u10_distilled_vs_nodistill_val.csv`):

**Tablo 7.** Damıtılmış ve damıtmasız öğrenci, doğrulama (3 tohum)

| | Makro-F1 | Recall | FPR | PR-AUC | FN |
|---|---|---|---|---|---|
| Damıtmasız | 0.99748 ± 0.00009 | 0.99431 ± 0.00014 | 0.00008 ± 0.00008 | 0.99844 ± 0.00006 | 84.7 ± 2.1 |
| Damıtılmış | 0.99748 ± 0.00006 | 0.99428 ± 0.00020 | 0.00007 ± 0.00006 | 0.99858 ± 0.00001 | 85.0 ± 3.0 |
| Fark (aynı tohum) | 0.00000 ± 0.00015 | −0.00002 ± 0.00034 | −0.00002 ± 0.00003 | +0.00013 ± 0.00005 | +0.3 ± 5.0 |

**Yorum.** Damıtma doğrulama makro-F1'ini iyileştirmedi: tohum başına farklar +0.00015, −0.00015 ve
0.00000. Tek tohumluk ızgarada görülen +0.00015 kazanç tohum gürültüsüydü; bu, tek tohumla karar
vermenin riskini de gösteriyor. Tutarlı tek fark PR-AUC'dedir: üç tohumun üçünde de damıtılmış öğrenci
önde (+0.00010 ile +0.00019) ve tohumlar arası sapması daha düşük. Yumuşak hedefler olasılık sıralamasını
hafifçe düzeltiyor ama 0.5 eşiğindeki kararları değiştirmiyor. Bunun nedeni öğretmen ile öğrenci
arasındaki açığın zaten ~0.0002 olmasıdır: öğrenci, damıtma olmadan da öğretmenin seviyesine ulaşıyor ve
damıtmanın kapatabileceği bir boşluk kalmıyor.

**Test karşılaştırması** (`results/tables/test_final.csv`): damıtılmış öğrenci makro-F1 0.99925 ± 0.00008,
damıtmasız öğrenci 0.99924 ± 0.00004; fark +0.00001, tohum gürültüsünün çok altında. PR-AUC aynı
(0.99961 / 0.99961; doğrulamadaki tutarlı +0.00013 PR-AUC avantajı testte görülmedi). Yani damıtmanın
doğrulamada makro-F1'e etkisi olmadığı sonucu testte de aynen geçerli ve PR-AUC avantajı da test kümesinde
tekrarlanmadı. Öğretmen ile öğrenciler arasındaki test farkı yalnızca 0.00003–0.00004.

### 4.3 E3 ve E4

**E3: rastgele bölme ve alan adı bölmesi** (`results/tables/e3_split_protocol.csv`, yalnızca doğrulama, tek tohum 42).

**Tablo 8.** E3, bölme protokolü, doğrulama (tohum 42)

| Bölme | Model | Makro-F1 | Kimlik avı recall | PR-AUC |
|---|---|---|---|---|
| Alan adı | TeacherCNN | 0.99761 | 0.99449 | 0.99847 |
| Alan adı | TF-IDF + LR | 0.99629 | 0.99146 | 0.99844 |
| Rastgele | TeacherCNN | 0.99829 | 0.99615 | 0.99924 |
| Rastgele | TF-IDF + LR | 0.99751 | 0.99430 | 0.99946 |

Rastgele bölme makro-F1'i her iki modelde de yükseltiyor (öğretmen +0.00068, TF-IDF + LR +0.00122),
yani alan adı bölmesi biraz daha zor ve yön, alan adı sızıntısı beklentisiyle uyumlu. Büyüklük ise çok
küçük: iki bölmede de makro-F1 ≥ 0.996 ve TF-IDF + LR alan adı bölmesinde bile bu seviyede kalıyor.
Alan adı bölmesinin öğretmen sapması (3 tohum, ≈0.0000) farktan küçük, ancak rastgele bölme tek tohumla
koşuldu; fark bu nedenle yön göstergesi olarak okunmalı, kesin etki büyüklüğü olarak değil.

**E4: URL uzunluğu 128 ve 256** (`results/tables/e4_maxlen.csv`, alan adı bölmesi, tohum 42).

**Tablo 9.** E4, URL uzunluğu, doğrulama (tohum 42)

| max_len | Kesilen URL oranı (PhiUSIIL train+val) | Makro-F1 | Kimlik avı recall | Eğitim süresi (dk) |
|---|---|---|---|---|
| 256 | %0.36 | 0.99761 | 0.99449 | 43.5 |
| 128 | %1.29 | 0.99755 | 0.99442 | 22.2 |

128'e düşürmek makro-F1'i yalnızca 0.00006 azaltıyor (tek tohum, önemsiz fark), kesilen URL oranı
%1.29'a çıkıyor ve eğitim süresi yaklaşık yarıya iniyor. Süre karşılaştırması indikatiftir: iki koşu
aynı makinede ama arka arkaya çalıştı. Doğrulamada 256 korunuyor; 128 de kabul edilebilir bir ucuz alternatif.

**Test (tek tohum 42).** E3: rastgele bölmenin öğretmeni kendi test kümesinde 0.99809 (recall 0.99629), alan
adı bölmesinin öğretmeni kendi test kümesinde 0.99931 alıyor; TF-IDF + LR için 0.99739 ve 0.99875
(`test_final.csv`, `baseline_split_random_test.json`). Doğrulamada rastgele bölme önde çıkmıştı, testte
yön tersine döndü. İki test kümesi farklı URL kümeleridir (rastgele bölmede aynı alan adı hem eğitimde hem
testte olabilir), ve her fark tek tohuma dayanıyor; bu nedenle E3'ten bölme protokolünün etkisi hakkında
kesin bir sonuç çıkarmıyoruz. E4: `max_len` = 128 ve 256 testte aynı makro-F1'i veriyor (0.99931, tek tohum).

### 4.4 E5: Verimlilik

Ölçüm: aynı makine (Intel Core i7-13700H, Windows 11, PyTorch 2.9.1 CPU), batch = 1, tek iş parçacığı,
50 ısınma + 500 tekrar, medyan (`results/tables/efficiency.csv`).

**Tablo 10.** E5, verimlilik

| Model | Parametre | Boyut (MB) | CPU ms/URL | Doğrulama makro-F1 |
|---|---|---|---|---|
| Öğretmen | 114 306 | 0.447 | 0.502 | 0.9976 |
| Öğrenci (damıtmasız) | 12 034 | 0.049 | 0.097 | 0.99748 ± 0.00009 |
| Öğrenci (damıtılmış) | 12 034 | 0.049 | 0.097 | 0.99748 ± 0.00006 |

Öğrenci, öğretmene göre 9.5 kat daha az parametreye sahip, 9.1 kat daha küçük ve yaklaşık 5 kat daha
hızlıdır; doğrulama makro-F1 kaybı ~0.0001'dir. Mutlak süreler makinenin anlık durumuna bağlıdır
(dört ölçümden ilki güç tasarrufu nedeniyle ~7 kat yavaştı), ancak öğretmen/öğrenci oranı her ölçümde
4.5–5.2 arasında kalmıştır. Bu nedenle oran raporlanmalıdır. Damıtma çıkarım maliyetini değiştirmez;
iki öğrenci aynı mimaridedir.

### 4.5 Açıklanabilirlik (XAI)

**Yöntemler.** (i) Layer Integrated Gradients: embedding katmanında, tamamen PAD (0) baseline,
50 adım; katkılar kimlik avı logit'ine göre işaretli (+ kimlik avı, − meşru). (ii) 1B Grad-CAM: son
evrişim katman(lar)ında, tahmin edilen sınıfa göre, [0, 1]'e normalize. Görselleştirmede alan adları
maskelendi (`render_html`). Bütün analizler doğrulama kümesinde yapıldı; hiçbir URL'ye ağ isteği
gönderilmedi.

**Vaka çalışmaları.** 8 vaka (doğru/yanlış, kısa/uzun, iki sınıf): `results/figures/xai_cases_val.html`.
Meşru kararlarda en güçlü kanıt `www.` ön ekidir; kimlik avı kararlarında şema (`http://`, `//`) ve yol
karakterleri (özellikle `/`) öne çıkar. Alan adının kendisi, Grad-CAM'de filtreleri aktive etse de
IG'ye göre karara az katkı verir.

![Şekil 4](../../results/figures/xai_cases_val.png)

**Şekil 4.** Karakter düzeyinde açıklama örnekleri (doğrulama; alan adları maskeli). IG: kırmızı kimlik avı, mavi meşru yönünde; Grad-CAM: tahmin edilen sınıf yönünde (yalnızca kırmızı)

**Kısa yol testi** (URL metni değiştirilip tahminin değişme oranı; `results/tables/xai_shortcut_val.csv`):

**Tablo 11.** Kısa yol testi: tahmini değişen URL oranı (doğrulama)

| Değişiklik | n | Öğretmen | Öğrenci |
|---|---|---|---|
| Meşru: `www.` kaldır | 20 229 | %99.7 | %99.8 |
| Meşru: `https` → `http` | 20 229 | %100 | %100 |
| Meşru: sona `/` ekle | 20 229 | %100 | %100 |
| Kimlik avı (http): `http` → `https` | 9 316 | %63.0 | %61.4 |
| Kimlik avı (www'siz): `www.` ekle | 7 806 | %1.2 | %1.2 |

**Bulgular.**
1. İki model de URL'nin **biçimini** öğrenmiştir: meşru bir URL'nin alan adına dokunmadan `www.`
   silmek, `https`'i `http` yapmak ya da sona tek bir `/` eklemek kararı neredeyse her zaman kimlik
   avına çevirir.
2. Öğrenilen kural birleşiktir ("`https://www.` + yol yok" = meşru): kimlik avına yalnızca `www.`
   eklemek modeli %1 oranında kandırır.
3. Doğrulamada kaçırılan kimlik avlarının tamamı bu kuraldan kaynaklanır (öğretmen, tohum 42): kaçırılan 82 kimlik avının 82'si `https://www.<alan adı>`
   biçiminde ve yolsuzdur. Doğrulama kümesinde bu biçimdeki kimlik avlarının %73'ü kaçırılmaktadır.
4. Öğretmen ve öğrenci kimlik avında büyük ölçüde aynı bölgelere bakar (en etkili bölge %90.5 aynı),
   meşruda daha az (%16): öğrenci `www.`'ye (pay 0.40 ve 0.25), öğretmen şemaya daha çok dayanır.
   Damıtma, öğrencinin açıklamalarını öğretmeninkilere benzetmemiştir.
5. Sonuç olarak yüksek skorlar büyük ölçüde veri setinin toplama biçimini yansıtır; model gerçek
   dünyada `http`'li ya da yollu meşru URL'leri büyük olasılıkla kimlik avı sayacaktır. Bu, Bölüm
   5'teki sınırlılıklara ve E6'nın gerekçesine bağlanır.

### 4.6 E6: Veri setleri arası genelleme

**Kurulum.** PhiUSIIL'de eğitilmiş modeller, hiç eğitim yapılmadan PhreshPhish'in resmî test bölmesinde
değerlendirildi. PhiUSIIL'in eğitim/doğrulama alan adlarıyla çakışan satırlar çıkarıldıktan sonra
122 761 URL kaldı (76 330 meşru, 46 431 kimlik avı; `results/tables/cross_dataset_manifest.json`). Bu küme
üzerinde eğitim, eşik ayarı ya da model seçimi yapılmadı; eşik 0.5.

**Hipotez (önceden yazıldı).** Bölüm 4.5'in ilk sürümü (7 Aralık 16:36) ve Bölüm 5'in taslağı (17:34),
PhreshPhish sonuçlarından (21:28) önce commit'lendi. O sürümde sayısal bir tahmin yoktu; hipotez şuydu:
"biçim kısa yoluna dayanan modellerin performansı belirgin biçimde düşecektir". E6 bu hipotezi doğruladı.

**Ana sonuç** (3 tohum; `results/tables/test_cross.csv`, `test_cross_students.csv`)

**Tablo 12.** E6, PhreshPhish sonuçları

| Model | Makro-F1 | ROC-AUC | PR-AUC | FPR | Kimlik avı recall |
|---|---|---|---|---|---|
| Öğretmen | 0.254 ± 0.000 | 0.546 ± 0.058 | 0.419 ± 0.045 | 1.000 ± 0.000 | 0.901 ± 0.001 |
| Öğrenci, damıtmasız (3 tohum) | 0.255 ± 0.001 | 0.531 ± 0.053 | 0.424 ± 0.060 | 0.999 ± 0.001 | 0.899 ± 0.001 |
| Öğrenci, damıtılmış (T = 1, 3 tohum) | 0.255 ± 0.000 | 0.544 ± 0.059 | 0.440 ± 0.073 | 0.999 ± 0.000 | 0.900 ± 0.001 |
| TF-IDF + LR (normalizasyonsuz) | 0.346 | 0.695 | – | 0.903 | 0.886 |

Öğrenciler de öğretmenlerle aynı biçimde çöküyor: damıtma bu çöküşü düzeltmiyor (makro-F1 0.255, FPR ≈ 0.999,
ROC-AUC 0.53–0.54; `results/tables/test_cross_students.csv`). Öğretmenler PhreshPhish'teki meşru URL'lerin neredeyse tamamını (76 330'un 76 300'den fazlasını) kimlik avı
sayıyor: FPR ≈ 1.0, ROC-AUC şans düzeyine yakın (0.48–0.59). Doğrulamadaki 0.9976 makro-F1 bu veri
setinde 0.254'e düşüyor. Bunun nedeni Bölüm 4.5'teki kısa yolla örtüşüyor: PhiUSIIL'de meşru URL'lerin
hiçbirinde yol yokken PhreshPhish'te meşru URL'lerin yaklaşık %90'ında yol var (`results/tables/format_stats.csv`, `scripts/format_stats.py`; PhiUSIIL için yalnızca train+val kullanıldı);
model yolu gördüğü her URL'ye kimlik avı diyor. Normalizasyonsuz TF-IDF + LR de aynı biçimde çöküyor
(0.346), yani sorun mimariye değil veri setine özgü.

**Ek analiz: girdiyi normalize etmek** (test sonucunu gördükten sonra yapıldı; ana sonuç değildir)

PhreshPhish sonucunu gördükten sonra, kısa yolu ortadan kaldırmak için URL'yi eğitimden önce normalize eden
modeller de denendi (`data.normalize_url`). Bu modeller PhreshPhish'e bakılarak tasarlandığından
PhreshPhish burada artık bağımsız bir test kümesi değil, doğrulama işlevi görüyor; sonuçlar bu ihtiyatla
okunmalıdır.

**Tablo 13.** Ek analiz: normalizasyonun etkisi

| Normalizasyon | Model | PhiUSIIL val makro-F1 | PhreshPhish makro-F1 | PhreshPhish ROC-AUC |
|---|---|---|---|---|
| `basic` (şema ve `www.` atılır, sondaki `/` silinir) | öğrenci, tohum 42 | 0.876 | 0.332 | 0.413 |
| `basic` | TF-IDF + LR | 0.871 | 0.337 | 0.550 |
| `host` (yalnızca alan adı kalır) | öğrenci, 3 tohum | 0.829 ± 0.001 | 0.756 ± 0.017 | 0.815 ± 0.005 |
| `host` | TF-IDF + LR | 0.829 | 0.776 | 0.846 |

(Kaynaklar: `test_cross_norm_basic.csv`, `test_cross_norm_host.csv`, `baseline_split_domain_norm-*_val.json`.)

Yorum:
1. Yalnızca şema, `www.` ve sondaki eğik çizgiyi atmak (`basic`) yetmiyor, çünkü yol hâlâ duruyor ve
   PhiUSIIL'de yol yalnızca kimlik avında var. Model kısa yolu yoldan öğrenmeye devam ediyor.
2. URL alan adına indirgenince (`host`) PhiUSIIL doğrulama skoru 0.83'e düşüyor ama PhreshPhish'e
   genelleme belirgin biçimde artıyor (0.25 → 0.76). Model alan adından gerçek bir sinyal öğrenebiliyor.
3. Ancak bu sinyali basit bir TF-IDF + LR de aynı düzeyde (0.776) yakalıyor. Karakter CNN'inin bu
   projedeki katkısı doğrulukta değil; küçük öğrencinin verimliliğinde (Bölüm 4.4) ve açıklanabilirlik
   analizinin kısa yolu ortaya çıkarmasında (Bölüm 4.5).

**Protokol notu.** PhreshPhish, PhiUSIIL test kümesinden önce açıldı ve öğretmenler bu
kümede erken değerlendirildi. Bu nedenle: (i) teste giren 11 koşu (`docs/final_runs.txt`) PhreshPhish
sonucundan sonra değiştirilmedi; E6'nın ana sonucu bu listenin ilk 9 koşusudur. (ii) Normalizasyon
modelleri yukarıda yalnızca ek analiz olarak raporlandı. (iii) Öğrencilerin E6 sonuçları PhiUSIIL testiyle
birlikte, test gününde (18 Aralık) alındı. (iv) PhiUSIIL test kümesine o güne kadar dokunulmadı.

### 4.7 E7: Karma eğitim (ek analiz)

**Amaç ve protokol.** E6, ham URL ile eğitilen modellerin PhreshPhish'te çöktüğünü gösterdi (kısa yol:
yolun varlığı). Kök neden eğitim verisinin tek biçimli olduğundan, E7 modeli PhiUSIIL'e ek olarak
PhreshPhish'in **resmî train bölmesiyle** eğitiyor (`scripts/prepare_mixed_split.py`). PhreshPhish test
bölmesi eğitimde veya model/ayar seçiminde kullanılmadı; ayarlar karma doğrulama kümesinden alındı.
Ancak PhreshPhish test, E6'da zaten açılmıştı, bu nedenle E7 bağımsız bir test değil, ek analizdir ve
`docs/final_runs.txt`'teki 11 koşuya girmez. PhiUSIIL test kümesi hiçbir yerde kullanılmadı;
yalnızca PhreshPhish-train'den çakışan alan adlarını atmak için alan adları okundu (`mixed_split_manifest.json`).

**Veri.** PhreshPhish train'den yalnızca url+etiket (19 MB, HTTP aralık okuması). PhiUSIIL'in tüm
bölmelerinde ve PhreshPhish test'te geçen alan adları atıldı (320 126 satır), kalandan sınıf dengeli
100 000 satır (alan adı başına en çok 20 URL) alındı: 90 140 train, 9 860 val (alan adına göre bölündü).

**Sonuçlar.** Eşik 0.5; PhreshPhish test, 122 761 URL.

**Tablo 14.** E7, karma eğitim (ek analiz)

| Model | Tohum | Parametre | Karma val makro-F1 | PhreshPhish makro-F1 | FPR | Recall | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Öğretmen | 42 | 116 898 | 0.9749 | 0.8947 | 0.084 | 0.875 | 0.956 |
| Öğrenci (damıtmasız) | 42, 123, 2026 | 13 330 | 0.9719 ± 0.0006 | 0.878 ± 0.006 | 0.131 ± 0.020 | 0.907 | 0.953 |
| Öğrenci (damıtılmış, T=1, α=0.5) | 42 | 13 330 | 0.9719 | 0.8896 | 0.118 | 0.914 | 0.956 |
| *E6: öğrenci, `host` (ek analiz)* | 42, 123, 2026 | 11 618 | 0.829 ± 0.001 | 0.756 ± 0.017 | 0.210 | 0.731 | 0.815 |

(Kaynaklar: `test_cross_mixed.csv`, `test_cross_mixed_teacher.csv`, `test_cross_mixed_distilled.csv`, `mixed_split_manifest.json`.)

Yorum:
1. Karma eğitim, URL'yi budamadan PhreshPhish makro-F1'ini 0.756'dan 0.878'e (öğrenci) ve 0.895'e
   (öğretmen) çıkardı; yanlış alarm oranı 0.21'den 0.13 ve 0.08'e indi. Çöküşün kök nedeni modelin
   kapasitesi değil eğitim verisinin dağılımıydı. Bu, aynı dağılımdan (PhreshPhish train) öğrenmenin
   sonucudur; yalnızca PhiUSIIL ile eğitilen modellerle adil bir "dağılım dışı" karşılaştırma değildir.
2. Öğretmen ile damıtmasız öğrenci arasındaki açık 0.017. Damıtılmış öğrenci (tek tohum) 0.8896 verdi;
   aynı tohumun damıtmasızına göre +0.007, tohumlar arası sapmayla (0.006) aynı büyüklükte. Damıtma
   burada olumlu görünüyor ama tek tohumla kanıtlanmış sayılmaz; E2'deki bulguyla (damıtma val'de fayda
   sağlamadı) çelişmez, çünkü sorulan soru farklı (dağılım kayması).
3. **Eşik.** Karma val'de recall ≥ 0.90 koşuluyla seçilen eşik (`select_threshold.py`; öğrenci 0.874,
   öğretmen 0.915) dış kümede FPR'yi 0.110 → 0.042 ve 0.084 → 0.020'ye indirdi, ancak recall 0.885 → 0.792 ve
   0.875 → 0.784'e düştü; makro-F1 değişmedi (0.886 / 0.896). Eşik yanlış alarm ile kaçırma
   arasında bir takas sağlıyor, F1'i artırmıyor (`threshold_mixed_val.csv`). Host normalizasyonlu
   modellerde aynı koşul val'de FPR ≈ %41 gerektirdi ve denenmedi.
4. **Daha fazla veri.** Ek PhreshPhish satırı 100 binden 166 bine çıkarılınca (`mixed300k`, tek tohum)
   PhreshPhish testinde öğretmen 0.895 → 0.908, öğrenci 0.878 → 0.903 makro-F1 oldu; fark 0.005'e indi
   (`test_cross_mixed300k_*.csv`, `mixed300k_split_manifest.json`). Tek tohum olduğu için eğilim olarak okunmalı.
   Protokol notu: 166 binlik sürüm, 100 binlik sürümün PhreshPhish sonucu görüldükten sonra denendi; yani
   PhreshPhish testi bu karara da etki etti. Bölme şu komutla üretilir (çıktı gitignore'dadır):
   `python scripts/prepare_mixed_split.py --max-extra 300000 --output data/processed/split_mixed300k.parquet
   --audit results/tables/mixed300k_split_manifest.json` (süzmeden sonra 166 278 ek satır kalır).
5. **Çok öğretmenli damıtma** (`mixed300k`, T = 1, α = 0.5). Öğrenci, farklı yapıda üç
   öğretmenin (CNN, çift yönlü GRU, 2 katmanlı Transformer; hepsi tohum 42, 102–117 bin parametre) olasılık
   ortalamasından öğrendi. Öğretmenlerin val makro-F1'i 0.9682, 0.9659 ve 0.9498; ortalamalarınınki 0.9709.
   Öğrenciler 13 490 parametreli; 3 tohum:

   **Tablo 15.** Çok öğretmenli damıtma, karma doğrulama kümesi (3 tohum)

   | Öğrenci | Val makro-F1 | PR-AUC | FPR | FNR | Damıtmasıza göre makro-F1 farkı (42 / 123 / 2026) |
   |---|---|---|---|---|---|
   | Damıtmasız | 0.9655 ± 0.0007 | 0.9929 ± 0.0001 | 0.025 ± 0.002 | 0.045 ± 0.002 | – |
   | Tek öğretmenli (CNN) | 0.9667 ± 0.0009 | 0.9935 ± 0.0003 | 0.024 ± 0.002 | 0.044 ± 0.004 | +0.0001 / +0.0009 / +0.0026 |
   | Üç öğretmenli (CNN + GRU + Transformer) | 0.9674 ± 0.0003 | 0.9935 ± 0.0002 | 0.026 ± 0.004 | 0.040 ± 0.004 | +0.0013 / +0.0025 / +0.0020 |

   Üç öğretmenli öğrenci damıtmasızı üç tohumda da geçti; kazanç küçük (ortalama +0.002) ve yanlış alarmdan değil
   kaçırılan kimlik avlarının azalmasından geliyor. Üç öğretmenin tek öğretmenden iyi olduğu söylenemez: ortalama fark
   0.0008 ve tohum 2026'da tek öğretmenli önde. PhiUSIIL'de damıtma makro-F1'i değiştirmemişti (§4.2); burada küçük
   bir kazanç görülmesi, verinin daha zor olmasıyla açıklanabilir, ama bu bir hipotezdir. Aynı doğrulama kümesi erken
   durdurmada da kullanıldığından skorlar biraz iyimser olabilir (`multi_teacher_mixed300k_val.csv`).

   Aynı modeller PhreshPhish testinde de ölçüldü (122 761 URL, eşik 0.5; `test_cross_multi_teacher.csv`):

   **Tablo 16.** Çok öğretmenli damıtma, PhreshPhish testi (öğrenciler 3 tohum, öğretmenler tohum 42)

   | Model | Makro-F1 | PR-AUC | FPR | FNR | Damıtmasıza göre makro-F1 farkı (42 / 123 / 2026) |
   |---|---|---|---|---|---|
   | Öğrenci, damıtmasız | 0.9032 ± 0.0039 | 0.9545 ± 0.0019 | 0.084 ± 0.012 | 0.103 ± 0.010 | – |
   | Öğrenci, tek öğretmenli (CNN) | 0.9069 ± 0.0021 | 0.9584 ± 0.0018 | 0.083 ± 0.007 | 0.096 ± 0.006 | −0.0008 / +0.0019 / +0.0098 |
   | Öğrenci, üç öğretmenli | 0.9081 ± 0.0036 | 0.9585 ± 0.0018 | 0.083 ± 0.011 | 0.095 ± 0.008 | +0.0027 / +0.0059 / +0.0059 |
   | Öğretmen CNN | 0.9081 | 0.9589 | 0.075 | 0.106 | – |
   | Öğretmen GRU | **0.9252** | 0.9714 | 0.065 | 0.080 | – |
   | Öğretmen Transformer | 0.8885 | 0.9386 | 0.079 | 0.146 | – |

   Tablo doğrulamayla aynı yönde: üç öğretmenli öğrenci damıtmasızı üç tohumda da geçti (ortalama +0.005) ve CNN
   öğretmenin makro-F1'ine onun yaklaşık dokuzda biri büyüklüğünde bir modelle ulaştı. Tek öğretmenliye karşı net bir
   üstünlük yok: tohum 42 ve 123'te önde, 2026'da geride (ortalama fark 0.001). En yüksek sonucu GRU öğretmen verdi;
   doğrulamada CNN'in biraz gerisindeydi ve tek tohumla eğitildi, bu yüzden üstünlüğü farklı tohumlarla
   doğrulanmalıdır. CNN öğretmen 4. maddedeki modeldir; damıtmasız öğrenciler ise başka bir bilgisayarda yeniden
   eğitildiğinden 4. madde ve Bölüm 4.8'deki değerlerden biraz farklıdır (ör. tohum 42: 0.9030 ve 0.9052).
   PhreshPhish testi daha önce açıldığı için bu sonuçlar da ek analizdir.
6. Sınırlılıklar: öğretmenler tek tohum, 100 binlik karma veride damıtılmış öğrenci de tek tohum; PhreshPhish
   test E6'da açılmıştı; yanlış alarm hâlâ %6.5–13, tek başına kullanıma yeterli değil.

### 4.8 E7 ve E8: gerçekçi işletme noktası ve gerçek-site denemesi (ek analiz)

Bu bölümdeki bütün sonuçlar **ek analizdir**: PhreshPhish test kümesi E6'da açıldığından ve aşağıdaki kararların
çoğu o kümenin sonuçları görüldükten sonra alındığından, buradaki sayılar bağımsız test sonucu sayılmaz.

**Gerçekçi işletme noktası** (`scripts/realistic_eval.py`; `results/tables/realistic_operating_points_300k_*.csv`).
Eşik, karma doğrulama kümesinde (PhreshPhish train kaynaklı satırlar) hedef FPR'ye göre seçilip PhreshPhish
test'e uygulandı. Kimlik avı oranı π olan bir trafikte kesinlik = recall·π / (recall·π + FPR·(1−π)). Üç
tohumlu öğrenci topluluğu (olasılık ortalaması, `mixed300k`) tek öğrencilerden daha iyi: makro-F1 0.9135 (tek
öğrenciler 0.897–0.907, ortalama ≈ 0.902), FPR 0.072, recall 0.903.

**Tablo 17.** Gerçekçi işletme noktaları (üç tohumlu öğrenci topluluğu, PhreshPhish)

| Hedef FPR (val) | Dış kümede FPR | Dış kümede recall | Kesinlik (π = 0.5) | (π = 0.1) | (π = 0.01) | (π = 0.001) |
|---|---|---|---|---|---|---|
| %5 | %5.9 | %89.4 | 0.938 | 0.628 | 0.133 | 0.015 |
| %1 | %1.5 | %78.9 | 0.981 | 0.852 | 0.344 | 0.049 |
| %0.1 | %0.09 | %57.8 | 0.999 | 0.987 | 0.871 | 0.401 |

Yorum: yanlış alarmı %0.1 düzeyine indirmek recall'u %58'e düşürüyor; çok seyrek kimlik avı oranlarında
(π = 0.001) kesinlik en iyi noktada bile ≈ 0.40. Yani sistem tek başına bir engelleme kararı için değil, ikinci
bir sinyal ya da inceleme kuyruğu için uygun. Negatif sınıfa 3 kat kayıp ağırlığı vermek (`--neg-weight 3`)
öğrenciyi kötüleştirdi (PhreshPhish makro-F1 0.888), bu yöntem bırakıldı (`test_cross_mixed300k_seeds_negw3.csv`).

**Gerçek-site duman testi** (`scripts/check_sites.py`; 20 elle seçilmiş meşru ve 7 kimlik avı benzeri URL;
istatistiksel kanıt değil, küçük bir örnek). Demoda kullanıcının denediği meşru sitelerde yüksek yanlış alarm
görüldü: küçük bir kişisel site (bilinmeyen alan adı), marka adlı bir kök URL, bir uygulama paneli URL'si ve
bir arama sonucu sayfası. Alan adları burada tür olarak yazıldı. Nedeni eğitim verisinin dar olması:
meşru URL'ler ağırlıkla kök sayfa ve haber/içerik sitelerinden geliyor. Veriyi genişleten ya da değiştiren üç bölme (`wide`, `wide2`, `wide3`) ile dört eğitim yapıldı (hepsi PhreshPhish
test kümesi etkisi altında):

**Tablo 18.** Gerçek-site denemeleri (ek analiz)

| Deneme | Eklenen meşru veri | PhreshPhish makro-F1 | Gözlem |
|---|---|---|---|
| `mixed300k` (öğrenci) | – | 0.903 | küçük kişisel site 1.00, uygulama paneli 1.00, arama sayfası 0.99 |
| `wide` (öğrenci) | FineWeb yollu URL'ler (~144 bin) + taze kimlik avı (Phishing.Database, ~144 bin) | 0.906 | arama sayfası 0.02, uygulama paneli 0.48, video sayfası 0.43; kök URL'ler (küçük kişisel site, `example.org`) hâlâ ≈ 1.00 |
| `wide2` (öğrenci) | + Tranco 3 bin–1 milyon arası kök URL'ler (~81 bin) | 0.872 | `example.org` 0.20, video sayfası 0.03; kod barındırma, blog, web posta ve marka adlı kök URL'ler hâlâ yüksek, recall %92 → %82 |
| `wide2` (öğretmen, 4 epoch'ta kesildi) | aynı | 0.867 | bazı siteler düzeldi, video sayfası 0.61 ve hesap giriş sayfası 0.92 kötüleşti |
| `wide3` (öğrenci) | `wide2` + eğitim satırlarının %80'inde `www.` ve `http/https` etiketten bağımsız rastgeleleştirildi (`prepare_aug_split.py`) | 0.856 | `www.` etkisi daraldı, genel tablo düzelmedi (aşağıya bak) |

Her denemede 7 kimlik avı benzeri URL'nin tamamı yakalandı (0.99–1.00). Hiçbir deneme meşru örneklerin
tamamını düzeltmedi; her biri bir sınıfı iyileştirirken başkasını bozdu. Örnek sayısı küçük olduğundan tek
tek siteler arasındaki dalgalanma anlamlı bir fark olarak okunmamalı. Sonuç: bu veri ve bu modelle bilinen büyük
sitelerde (marka, uygulama paneli) ve küçük/bilinmeyen alan adlarında yanlış alarm sorunu çözülmedi.

**Neden: `www.` ve şema kısa yolu.** `wide2` modelini sorgulayarak hatanın bir kısmının URL başındaki `www.` ve
`http://` işaretlerinden geldiğini ölçtük. Eğitim verisinde `www.` olan URL'lerin %19'u, olmayanların %57'si
kimlik avı (PhiUSIIL'de meşru URL'lerin %100'ünde `www.` var). Meşru doğrulama URL'lerinde yanlış alarm
`www.` yokken %8.8, varken %0.9; aynı site `www.`'li ve `www.`'siz sorulunca olasılık çok değişiyor
(küçük kişisel site 0.77 → 0.07, `example.org` 0.20 → 0.006, video sayfası 0.87 → 0.03).
`wide3` bu farkı daralttı (küçük kişisel site 0.62 → 0.31) ama meşru yanlış alarmı düzeltmedi (`www.` yokken
%8.4, varken %2.9; kimlik avı yakalama %88.9 → %85.8) ve PhreshPhish makro-F1'ini 0.856'ya düşürdü
(FPR %10.3, recall %81; `test_cross_wide3_student.csv`). Sonuç: `www.`/şema kısa yolu hatanın yalnızca bir parçası.

**Beyaz liste katmanı (demo).** Bu denemelerden sonra model değiştirilmedi; bunun yerine demoya, gerçek
sistemlerdeki gibi, modelden önce bir beyaz liste eklendi: URL'nin alan adı (`www.` atıldıktan sonra, tam
eşleşme) Tranco'nun en popüler 5 000 alan adı arasındaysa karar "Bilinen site (beyaz liste)" olur; modelin ham
olasılığı yanında gösterilir ve "Beyaz liste: kapalı" düğmesiyle ham model görülebilir. Kullanıcı bilgisi içeren
URL'ler (`site@evil`), alt alan adları ve içerik barındıran ya da yönlendirme yapan adresler (ör. `docs.google.com`,
`sites.google.com`, `github.io`, `bit.ly`) beyaz listeye alınmaz. Bu katman modelin başarımını değiştirmez ve
raporlanan makro-F1/FPR sayılarına dahil değildir. Listede olmayan meşru siteler (ör. küçük kişisel site,
uygulama paneli, web posta) yine modelin ham çıktısıyla değerlendirilir ve yanlış alarm verir.

## 5. Sınırlılıklar

### 5.1 Tutmayan hedefler

- **Damıtma beklenen iyileşmeyi sağlamadı.** Proje önerisinde damıtılmış öğrencinin damıtmasız öğrenciyi
  geçmesi bekleniyordu. Üç tohumda iki öğrencinin doğrulama makro-F1'i aynıdır (0.99748); tohum başına
  farklar +0.00015, −0.00015 ve 0.00000'dır. Doğrulamada yalnızca PR-AUC'de küçük ama
  tutarlı bir fark vardı (+0.00013 ± 0.00005). Test kümesinde makro-F1 yine aynı çıktı (damıtılmış 0.99925,
  damıtmasız 0.99924) ve PR-AUC farkı tekrarlanmadı (0.99961 / 0.99961).
- **Sıcaklık seçimi anlamlı değildir.** T ∈ {1, 2, 4} arasındaki fark (en fazla 0.00009) tohum gürültüsünün
  altındadır. T = 1, önceden belirlenen "en yüksek doğrulama makro-F1'i" kuralıyla seçildi; bu seçimin
  farklı bir tohumda değişmesi muhtemeldir.
- **Tek tohumlu sonuçlar yanıltabilir.** Izgaradaki tek tohumlu +0.00015 kazanç, üç tohumla bakıldığında
  ortadan kalktı. E3 ve E4 tek tohumla koşulduğundan bu deneylerin sonuçları aynı ihtiyatla okunmalıdır.

### 5.2 Tavan etkisi ve biçim kısa yolu

PhiUSIIL'in alan adı bölmesinde problem neredeyse çözülmüş durumdadır: tek satırlık bir biçim kuralı
(meşru = `https://www.` ile başlar, yolu yoktur) tüm veride %99.74 doğruluk verir; TF-IDF + lojistik
regresyon doğrulamada 0.9963 makro-F1'e ulaşır. Bu nedenle modeller arasındaki farklar (≤ 0.0015)
istatistiksel olarak ayırt edilmesi güç bir aralıkta kalır.

Açıklanabilirlik analizi (Bölüm 4.5), öğrenilen modellerin de bu kurala dayandığını doğrudan gösterir:
meşru bir URL'nin alan adına dokunmadan `www.` silmek, `https`'i `http` yapmak ya da sona `/` eklemek
öğretmen ve öğrencinin kararını %99.7–100 oranında kimlik avına çevirir. Kaçırılan 82 kimlik avının
82'si meşru URL'lerle aynı biçimdedir. Dolayısıyla raporlanan yüksek skorlar "kimlik avı tespiti"nden
çok "veri setindeki iki sınıfın biçim farkını tespit" başarısıdır. Gerçek dünyada `http` kullanan,
`www` içermeyen ya da yollu meşru URL'lerin yüksek oranda yanlış alarm üretmesi beklenir.

### 5.3 Toplama yanlılığı

Meşru URL'lerin tamamının ana sayfa biçiminde olması, meşru örneklerin popüler alan adlarının ana
sayfalarından, kimlik avı örneklerinin ise kimlik avı akışlarından (tam URL olarak) toplandığını
düşündürmektedir. İki sınıfın farklı kaynaklardan ve farklı biçimlerde toplanması, modelin sınıfı değil
kaynağı öğrenmesine yol açar. Bu yanlılık eğitim, doğrulama ve test kümelerinin hepsinde aynı olduğundan
alan adı bölmesi onu gideremez; yalnızca farklı bir veri setiyle (E6) ölçülebilir.

E6 bu yanlılığın etkisini doğrudan gösterdi (Bölüm 4.6). PhiUSIIL'de eğitilmiş öğretmenler PhreshPhish'te
meşru URL'lerin neredeyse tamamını kimlik avı saydı: makro-F1 0.254 (doğrulamada 0.9976), FPR ≈ 1.0,
ROC-AUC 0.48–0.59. PhreshPhish'te meşru URL'lerin çoğunun yolu olduğundan, PhiUSIIL'de öğrenilen "yol varsa
kimlik avı" kuralı orada çöküyor. Bu hipotezi PhreshPhish sonuçlarını görmeden önce yazmıştık (Bölüm 4.5
ve bu bölümün ilk sürümü); test hipotezi doğruladı. Öğrenciler de aynı biçimde çöktü (test: makro-F1 0.255, FPR ≈ 0.999); damıtma bu çöküşü düzeltmedi.

### 5.4 Ek analizler ve protokol

PhreshPhish, PhiUSIIL test kümesinden önce açıldı ve öğretmenler bu kümede erken değerlendirildi. Teste
giren 11 koşu (`docs/final_runs.txt`) bu sonuçtan sonra değiştirilmedi. Sonucu gördükten sonra, kısa yolu
kaldırmak için girdiyi normalize eden modeller denendi. Bunlar PhreshPhish'e bakılarak tasarlandığından
ek analiz olarak raporlanıyor; PhreshPhish bu modeller için bağımsız bir test kümesi değildir.

- Şema, `www.` ve sondaki `/` atılınca (`basic`) genelleme düzelmiyor (makro-F1 0.332), çünkü yol duruyor.
- URL alan adına indirgenince (`host`) PhiUSIIL doğrulama skoru düşüyor, PhreshPhish'te öğrenci 0.756 ±
  0.017'ye çıkıyor. Ancak aynı girdiyle TF-IDF + LR de 0.776 alıyor; karakter CNN'inin bu ayarda
  doğruluk katkısı yok.

### 5.5 Zamansal genelleme

Veri setinde toplama zamanı bilgisi kullanılmadı ve bölme zamana göre yapılmadı. Kimlik avı alan adları
ve URL kalıpları hızla değiştiği için, modelin gelecekte toplanan URL'lerdeki başarısı bilinmemektedir.
Alan adı bölmesi görülmemiş sitelere genellemeyi ölçer, görülmemiş zaman dilimlerine genellemeyi ölçmez.

### 5.6 Deney tasarımı

- Ana deneylerde bütün öğrenciler tek bir öğretmenden (tohum 42) damıtıldı; çok öğretmenli damıtma yalnızca
  ek analizde denendi (Bölüm 4.7). Öğretmen tohumunun damıtmaya etkisi incelenmedi; ek analizdeki GRU ve
  Transformer öğretmenler de tek tohumludur.
- α yalnızca {0, 0.5} için denendi; α'nın tam bir taraması yapılmadı.
- Karar eşiği 0.5'te sabit tutuldu; eşik ayarı (ör. FPR hedefine göre) yapılmadı (ana sonuçlarda; E7/E8 ek
  analizinde eşik doğrulamada seçildi).
- Verimlilik tek bir dizüstü bilgisayarda (Intel Core i7-13700H) ölçüldü. Mutlak süreler makinenin anlık
  durumuna bağlıdır (ilk ölçüm ~7 kat yavaştı); yalnızca öğretmen/öğrenci oranı (~5 kat) güvenilirdir.
  Mobil ya da tarayıcı içi gerçek dağıtım ölçülmedi.

### 5.7 Açıklanabilirlik yöntemlerinin sınırlılıkları

- Integrated Gradients sonuçları baseline seçimine bağlıdır; tamamen PAD dizisi kullanıldı, başka
  baseline'lar denenmedi.
- Grad-CAM, global max pooling nedeniyle çok seyrek haritalar üretir (kimlik avında karakterlerin
  ~%8'i); IG ile Spearman uyumu orta düzeydedir (0.35–0.38).
- Kısa yol testindeki değiştirilmiş URL'ler gerçekte var olmayabilir; test, modelin biçime duyarlılığını
  ölçer, değiştirilmiş URL'lerin gerçek etiketini değil.

### 5.8 Etik

Hiçbir kimlik avı URL'sine ağ isteği gönderilmedi; bütün analizler dize üzerinde yapıldı. Rapordaki ve
sunumdaki örneklerde alan adları, yoldaki e-postalar ve gömülü adresler maskelendi. Model bir araştırma
prototipidir; Bölüm 5.2'deki kısa yol nedeniyle tek başına bir güvenlik kararında kullanılmamalıdır.

### 5.9 Gerçek sitelerde yanlış alarm

PhreshPhish'e göre karma eğitimde yanlış alarm %6.5–13 aralığında kalıyor (Bölüm 4.7). Demoda elle denenen
meşru sitelerin bir kısmında (küçük/bilinmeyen alan adı, marka kelimesi içeren alan adı, uygulama paneli URL'si)
model yüksek kimlik avı olasılığı verdi (Bölüm 4.8). Eğitim verisini genişleten denemeler (FineWeb yollu URL'ler,
Tranco kök URL'leri, daha büyük model, `www.`/şema rastgeleleştirme) bunu tam gidermedi. PhreshPhish tabanlı sayılar da iyimser olabilir:
PhreshPhish'in meşru kısmı da toplama yanlılığı taşır. Bu nedenle model tek başına bir güvenlik kararında
kullanılmamalıdır; en fazla ikinci bir sinyal olarak anlamlıdır. Gerçek sistemler popüler alan adlarını modelden
önce ayrı bir beyaz listeyle süzer; demoda Tranco ilk 5 000 için böyle bir katman var (açılıp kapatılabilir),
ama değerlendirme sayılarına girmez ve listede olmayan meşru siteler (küçük, bilinmeyen alan adları, alt alan
adları) yine yanlış alarm verir. Ek olarak hatanın bir kısmı `www.` ve `http://` gibi biçim işaretlerinden
geliyor (Bölüm 4.8); bunu kırmayı deneyen eğitim PhreshPhish başarımını düşürdü.

## 6. Sonuç

- Alan adı bazlı sızıntısız bölmede karakter tabanlı CNN'ler doğrulama makro-F1'inde ~0.9975'e ulaştı;
  TF-IDF + LR'yi yalnızca ~0.001 geçtiler. Test kümesinde (PhiUSIIL) makro-F1 ≈ 0.9992–0.9993; TF-IDF + LR 0.9987.
- 12 bin parametreli öğrenci, 114 bin parametreli öğretmenle neredeyse aynı başarıyı (fark ~0.0001)
  9.5 kat daha küçük ve ~5 kat daha hızlı bir modelle sağlıyor. Pratik açıdan küçük model yeterlidir.
- Bilgi damıtma bu veri setinde makro-F1'i iyileştirmedi; nedeni tavan etkisidir: öğrencinin kapatacağı
  bir açık yoktur.
- Açıklanabilirlik analizi, iki modelin de URL biçimine dayandığını ve doğrulamada kaçırılan bütün
  kimlik avlarının bu kısa yoldan geldiğini gösterdi. Bu bulgu, yüksek skorların veri toplama biçimini yansıttığını ortaya koyuyor.
- İkinci veri setinde (PhreshPhish, E6) öğretmenlerin makro-F1'i 0.9976'dan 0.254'e düştü; meşru URL'lerin
  neredeyse tamamı kimlik avı sayıldı. Kısa yol gerçek genellemeyi bozuyor. Girdi alan adına indirgenince
  genelleme artıyor (0.756), ama basit bir TF-IDF + LR de aynı düzeye ulaşıyor (ek analiz). Öğrenciler de PhreshPhish'te öğretmenler gibi çöktü (makro-F1 0.255).
- **Ek analiz:** PhreshPhish'in eğitim bölmesi de eklenince çöküş büyük ölçüde gideriliyor (öğretmen 0.908, öğrenci 0.903;
  tek tohum), ama 0.5 eşiğinde yanlış alarm %6.5–8 düzeyinde kalıyor. Bu daha zor veride çok öğretmenli damıtma hem doğrulamada
  (0.9655 → 0.9674) hem PhreshPhish testinde (0.9032 → 0.9081) küçük bir kazanç verdi (3 tohum); tek öğretmenliden
  iyi olduğu söylenemez.
- **Gelecek çalışma:** biçim dengelenmiş bir veri seti (meşru URL'lerde yol ve `http` örnekleri), zamana
  göre bölme, ek analizde en yüksek sonucu veren GRU'nun (0.9252, tek tohum) farklı tohumlarla ve tek başına öğretmen
  olarak denenmesi, damıtma kazancının bağımsız bir test kümesinde ve daha büyük bir öğretmen–öğrenci açığında sınanması.

## 7. Yapay zekâ kullanım beyanı

Bu projede iki üye de üretken yapay zekâ araçları kullandı. Kullanım her PR'ın "Yapay zekâ kullanımı"
bölümünde kayıt altına alındı; aşağıdaki tablo bu kayıtların özetidir.

**Tablo 19.** Yapay zekâ kullanımı

| Üye | Araç | Kullanıldığı işler (PR) |
|---|---|---|
| Utku | Claude Code (Anthropic) | Görev planı ve issue'lar (PR 58); kod ve testler: `CharVocab`, `StudentCNN`, `URLDataset`, eğitim döngüsü, damıtma kaybı, Integrated Gradients, Grad-CAM, `render_html` (PR 59–61, 63, 64, 68–70); deney koşuları, özet betikleri ve tablolar (PR 67, 71–74); XAI vaka çalışması betiği (PR 74); test günü belgesi ve ön kontrol (PR 77, 84, 92); çok öğretmenli damıtma eğitimlerinin çalıştırılması (PR 95); rapor bölümleri 4–6'nın taslakları (PR 75, 78, 83), slayt metinleri (PR 79, 86), raporun birleştirilmesi ve PR açıklamaları |
| Mehmet | ChatGPT (OpenAI) | EDA notebook'u (PR 62); veri temizliği, sızıntısız bölme, baseline ve TeacherCNN için kod önerileri ve hata düzeltmeleri (PR 65); eğitim döngüsünün tamamlanması (PR 66); ikinci veri setinin hazırlanması ve sentetik testler (PR 76). PR 80–82 commit'lerinde Claude (Anthropic) ortak yazar olarak görünüyor `[Mehmet: aracı ve kapsamı doğrula]` |

**Sorumluluk.** Kod PR'larla eklendi ve `tests/` altındaki testler her PR'da çalıştırıldı. Utku'nun PR'larını
Mehmet birleştirdi; Mehmet'in PR'larının bir kısmını (PR 62, 66, 89, 91, 93, 94) Utku inceledi, hepsi yazılı
incelemeden geçmedi. Bütün sayılar gerçek koşulardan (`runs/*/result.json`)
ve `results/tables/` altındaki tablolardan alındı; yapay zekâ sayı üretmedi, yalnızca koşuları çalıştırdı
ve özetledi. Deney tasarımı (bölme yöntemi, tohumlar, test kümesinin tek kullanımı) proje önerisinde
önceden belirlendi. Her üye kendi bölümündeki kodu ve sonuçları sunumda açıklayabilecek düzeyde
inceledi. `[Utku ve Mehmet bu son cümleyi okuyup onaylamalı.]`

## Kaynaklar

- Cho, K. vd. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. EMNLP.
- Dalton, T. vd. (2025). PhreshPhish: A Real-World, High-Quality, Large-Scale Phishing Website Dataset and Benchmark. arXiv:2507.10854. (Veri: Hugging Face; sürüm bilgisi `results/tables/cross_dataset_manifest.json`.)
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Le, H., Pham, Q., Sahoo, D., Hoi, S. C. H. (2018). URLNet: Learning a URL Representation with Deep Learning for Malicious URL Detection. arXiv:1802.03162.
- Prasad, A., Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL detection framework. Computers & Security.
- Selvaraju, R. R. vd. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV.
- Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.
- Vaswani, A. vd. (2017). Attention Is All You Need. NeurIPS.
