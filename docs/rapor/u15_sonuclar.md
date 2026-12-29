# Rapor 2: Sonuçlar, damıtma, XAI, verimlilik (U-15 taslağı)

> **Durum:** Test kümesi sonuçları girildi (O-04, 18 Aralık). Aksi belirtilmedikçe tablolardaki sayılar
> **doğrulama** kümesindendir ("model seçimi"); test sayıları "Test" etiketiyle ayrıca verilir. Test
> sonuçlarına bakıldıktan sonra `docs/final_runs.txt`'teki 11 koşunun hiçbir ayarı değiştirilmedi.
> Test kümesi dışındaki ek analizler (§4.7, §4.8) ayrıca belirtilmiştir.

Ortak düzen: alan adı (eTLD+1) bazlı sızıntısız bölme, `max_len` = 256, tohumlar 42, 123, 2026,
ortalama ± standart sapma (ddof = 1). Etiket: 1 = kimlik avı, 0 = meşru.

## 4.1 E1: Ana karşılaştırma

<!-- tablo: Ana karşılaştırma, doğrulama (PhiUSIIL, alan adı bölmesi) -->
| Model | Parametre | Makro-F1 | Kimlik avı recall | FPR | PR-AUC |
|---|---|---|---|---|---|
| Çoğunluk sınıfı | – | 0.3656 | 0.0000 | 0.0000 | 0.4237 |
| TF-IDF + lojistik regresyon (C = 10) | – | 0.9963 | 0.9915 | 0.0000 | 0.9984 |
| Öğretmen CNN | 114.306 | 0.99757 ± 0.00004 | 0.99444 ± 0.00014 | 0.00003 ± 0.00006 | 0.99849 ± 0.00004 |
| Öğrenci CNN, damıtmasız | 12.034 | 0.99748 ± 0.00009 | 0.99431 ± 0.00014 | 0.00008 ± 0.00008 | 0.99844 ± 0.00006 |
| Öğrenci CNN, damıtılmış (T = 1, α = 0.5) | 12.034 | 0.99748 ± 0.00006 | 0.99428 ± 0.00020 | 0.00007 ± 0.00006 | 0.99858 ± 0.00001 |

Öğretmen makro-F1'i tohum başına 0.99761 / 0.99758 / 0.99752 (42 / 123 / 2026); FN 82 / 81 / 85.
Damıtmada yalnızca tohum 42 öğretmeni kullanıldı. Öğretmen ile öğrenciler arasındaki makro-F1 farkı
~0.0001'dir; damıtılmış öğrencinin PR-AUC'si (0.99858) öğretmeninkinden (0.99849) bile biraz yüksektir.

**Test (PhiUSIIL, alan adına göre bölme, eşik 0.5; `results/tables/test_final.csv`, `baseline_split_domain_test.json`).**

<!-- tablo: Ana karşılaştırma, test (PhiUSIIL, alan adı bölmesi, eşik 0.5) -->
| Model | Makro-F1 | Kimlik avı recall | FPR | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|
| Çoğunluk sınıfı | 0.3569 | 0.0000 | 0.0000 | 0.4451 | 0 | 16.221 |
| TF-IDF + lojistik regresyon (C = 10) | 0.9987 | 0.9972 | 0.0000 | 0.9997 | 0 | 45 |
| Öğretmen CNN (3 tohum) | 0.99928 ± 0.00003 | 0.99848 ± 0.00004 | 0.00007 ± 0.00003 | 0.99962 ± 0.00004 | 1 / 2 / 1 | 24 / 25 / 25 |
| Öğrenci CNN, damıtmasız (3 tohum) | 0.99924 ± 0.00004 | 0.99850 ± 0.00004 | 0.00015 ± 0.00009 | 0.99961 ± 0.00004 | 2 / 2 / 5 | 24 / 25 / 24 |
| Öğrenci CNN, damıtılmış (3 tohum) | 0.99925 ± 0.00008 | 0.99848 ± 0.00007 | 0.00012 ± 0.00016 | 0.99961 ± 0.00001 | 6 / 1 / 0 | 24 / 26 / 24 |

(Test kümesi 36.440 URL: 20.219 meşru, 16.221 kimlik avı. Tohum sırası 42 / 123 / 2026, std ddof = 1.)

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

<!-- sekil: ../../results/figures/val_curves_teacher.png | Öğretmenin eğitim kaybı ve doğrulama makro-F1'i (3 tohum; nokta seçilen epoch) -->

<!-- sekil: ../../results/figures/val_teacher_s42_confusion.png | Öğretmenin karışıklık matrisi (doğrulama, tohum 42) -->

## 4.2 E2: Bilgi damıtma

**Kayıp.** Öğrenci, `L = (1 − α)·CE(y, z_s) + α·T²·KL(softmax(z_t / T) ‖ softmax(z_s / T))` ile
eğitildi; öğretmen donuk tutuldu (gradyan almaz, `eval` modunda).

**T² neden var.** Logitler T'ye bölündüğünde yumuşak hedef teriminin gradyanı yaklaşık 1/T² oranında
küçülür. T² ile çarpmak bu terimi sıcaklıktan bağımsız olarak CE ile aynı ölçekte tutar; böylece α'nın
anlamı T değiştikçe kaymaz (Hinton vd., 2015). Sentetik bir partide KL teriminin öğrenci logitlerine göre
gradyan normu:

<!-- tablo: Yumuşak hedef teriminin gradyan normu -->
| T | T² ile | T² olmadan |
|---|---|---|
| 1 | 0.0600 | 0.0600 |
| 2 | 0.0707 | 0.0177 |
| 4 | 0.0751 | 0.0047 |
| 8 | 0.0764 | 0.0012 |

**Sıcaklık ızgarası** (α = 0.5, tohum 42, yalnızca doğrulama; `results/tables/e2_distill_grid_val.csv`):

<!-- tablo: Sıcaklık ızgarası, doğrulama (tohum 42) -->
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

<!-- tablo: Damıtılmış ve damıtmasız öğrenci, doğrulama (3 tohum) -->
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

## 4.3 E3 ve E4

**E3: rastgele bölme ve alan adı bölmesi** (`results/tables/e3_split_protocol.csv`, yalnızca doğrulama, tek tohum 42).

<!-- tablo: E3, bölme protokolü, doğrulama (tohum 42) -->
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

<!-- tablo: E4, URL uzunluğu, doğrulama (tohum 42) -->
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

## 4.4 E5: Verimlilik

Ölçüm: aynı makine (Intel Core i7-13700H, Windows 11, PyTorch 2.9.1 CPU), batch = 1, tek iş parçacığı,
50 ısınma + 500 tekrar, medyan (`results/tables/efficiency.csv`).

<!-- tablo: E5, verimlilik -->
| Model | Parametre | Boyut (MB) | CPU ms/URL | Doğrulama makro-F1 |
|---|---|---|---|---|
| Öğretmen | 114.306 | 0.447 | 0.502 | 0.9976 |
| Öğrenci (damıtmasız) | 12.034 | 0.049 | 0.097 | 0.99748 ± 0.00009 |
| Öğrenci (damıtılmış) | 12.034 | 0.049 | 0.097 | 0.99748 ± 0.00006 |

Öğrenci, öğretmene göre 9,5 kat daha az parametreye sahip, 9,1 kat daha küçük ve yaklaşık 5 kat daha
hızlıdır; doğrulama makro-F1 kaybı ~0.0001'dir. Mutlak süreler makinenin anlık durumuna bağlıdır
(dört ölçümden ilki güç tasarrufu nedeniyle ~7 kat yavaştı), ancak öğretmen/öğrenci oranı her ölçümde
4,5–5,2 arasında kalmıştır. Bu nedenle oran raporlanmalıdır. Damıtma çıkarım maliyetini değiştirmez;
iki öğrenci aynı mimaridedir.

## 4.5 Açıklanabilirlik (XAI)

**Yöntemler.** (i) Layer Integrated Gradients: embedding katmanında, tamamen PAD (0) baseline,
50 adım; katkılar kimlik avı logit'ine göre işaretli (+ kimlik avı, − meşru). (ii) 1B Grad-CAM: son
evrişim katman(lar)ında, tahmin edilen sınıfa göre, [0, 1]'e normalize. Görselleştirmede alan adları
maskelendi (`render_html`). Bütün analizler doğrulama kümesinde yapıldı; hiçbir URL'ye ağ isteği
gönderilmedi.

**Vaka çalışmaları.** 8 vaka (doğru/yanlış, kısa/uzun, iki sınıf): `results/figures/xai_cases_val.html`.
Meşru kararlarda en güçlü kanıt `www.` ön ekidir; kimlik avı kararlarında şema (`http://`, `//`) ve yol
karakterleri (özellikle `/`) öne çıkar. Alan adının kendisi, Grad-CAM'de filtreleri aktive etse de
IG'ye göre karara az katkı verir.

<!-- sekil: ../../results/figures/xai_cases_val.png | Karakter düzeyinde açıklama örnekleri (doğrulama; alan adları maskeli). IG: kırmızı kimlik avı, mavi meşru yönünde; Grad-CAM: tahmin edilen sınıf yönünde (yalnızca kırmızı) -->

**Kısa yol testi** (URL metni değiştirilip tahminin değişme oranı; `results/tables/xai_shortcut_val.csv`):

<!-- tablo: Kısa yol testi: tahmini değişen URL oranı (doğrulama) -->
| Değişiklik | n | Öğretmen | Öğrenci |
|---|---|---|---|
| Meşru: `www.` kaldır | 20.229 | %99,7 | %99,8 |
| Meşru: `https` → `http` | 20.229 | %100 | %100 |
| Meşru: sona `/` ekle | 20.229 | %100 | %100 |
| Kimlik avı (http): `http` → `https` | 9.316 | %63,0 | %61,4 |
| Kimlik avı (www'siz): `www.` ekle | 7.806 | %1,2 | %1,2 |

**Bulgular.**
1. İki model de URL'nin **biçimini** öğrenmiştir: meşru bir URL'nin alan adına dokunmadan `www.`
   silmek, `https`'i `http` yapmak ya da sona tek bir `/` eklemek kararı neredeyse her zaman kimlik
   avına çevirir.
2. Öğrenilen kural birleşiktir ("`https://www.` + yol yok" = meşru): kimlik avına yalnızca `www.`
   eklemek modeli %1 oranında kandırır.
3. Doğrulamada kaçırılan kimlik avlarının tamamı bu kuraldan kaynaklanır (öğretmen, tohum 42): kaçırılan 82 kimlik avının 82'si `https://www.<alan adı>`
   biçiminde ve yolsuzdur. Doğrulama kümesinde bu biçimdeki kimlik avlarının %73'ü kaçırılmaktadır.
4. Öğretmen ve öğrenci kimlik avında büyük ölçüde aynı bölgelere bakar (en etkili bölge %90,5 aynı),
   meşruda daha az (%16): öğrenci `www.`'ye (pay 0.40 ve 0.25), öğretmen şemaya daha çok dayanır.
   Damıtma, öğrencinin açıklamalarını öğretmeninkilere benzetmemiştir.
5. Sonuç olarak yüksek skorlar büyük ölçüde veri setinin toplama biçimini yansıtır; model gerçek
   dünyada `http`'li ya da yollu meşru URL'leri büyük olasılıkla kimlik avı sayacaktır. Bu, Bölüm
   5'teki sınırlılıklara ve E6'nın gerekçesine bağlanır.

## 4.6 E6: Veri setleri arası genelleme

**Kurulum.** PhiUSIIL'de eğitilmiş modeller, hiç eğitim yapılmadan PhreshPhish'in resmî test bölmesinde
değerlendirildi. PhiUSIIL'in eğitim/doğrulama alan adlarıyla çakışan satırlar çıkarıldıktan sonra
122.761 URL kaldı (76.330 meşru, 46.431 kimlik avı; `results/tables/cross_dataset_manifest.json`). Bu küme
üzerinde eğitim, eşik ayarı ya da model seçimi yapılmadı; eşik 0.5.

**Hipotez (önceden yazıldı).** Bölüm 4.5'in ilk sürümü (7 Aralık 16:36) ve Bölüm 5'in taslağı (17:34),
PhreshPhish sonuçlarından (21:28) önce commit'lendi. O sürümde sayısal bir tahmin yoktu; hipotez şuydu:
"biçim kısa yoluna dayanan modellerin performansı belirgin biçimde düşecektir". E6 bu hipotezi doğruladı.

**Ana sonuç** (3 tohum; `results/tables/test_cross.csv`, `test_cross_students.csv`)

<!-- tablo: E6, PhreshPhish sonuçları -->
| Model | Makro-F1 | ROC-AUC | PR-AUC | FPR | Kimlik avı recall |
|---|---|---|---|---|---|
| Öğretmen | 0.254 ± 0.000 | 0.546 ± 0.058 | 0.419 ± 0.045 | 1.000 ± 0.000 | 0.901 ± 0.001 |
| Öğrenci, damıtmasız (3 tohum) | 0.255 ± 0.001 | 0.531 ± 0.053 | 0.424 ± 0.060 | 0.999 ± 0.001 | 0.899 ± 0.001 |
| Öğrenci, damıtılmış (T = 1, 3 tohum) | 0.255 ± 0.000 | 0.544 ± 0.059 | 0.440 ± 0.073 | 0.999 ± 0.000 | 0.900 ± 0.001 |
| TF-IDF + LR (normalizasyonsuz) | 0.346 | 0.695 | – | 0.903 | 0.886 |

Öğrenciler de öğretmenlerle aynı biçimde çöküyor: damıtma bu çöküşü düzeltmiyor (makro-F1 0.255, FPR ≈ 0.999,
ROC-AUC 0.53–0.54; `results/tables/test_cross_students.csv`). Öğretmenler PhreshPhish'teki meşru URL'lerin neredeyse tamamını (76.330'un 76.300'den fazlasını) kimlik avı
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

<!-- tablo: Ek analiz: normalizasyonun etkisi -->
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

## 4.7 E7: Karma eğitim (ek analiz)

**Amaç ve protokol.** E6, ham URL ile eğitilen modellerin PhreshPhish'te çöktüğünü gösterdi (kısa yol:
yolun varlığı). Kök neden eğitim verisinin tek biçimli olduğundan, E7 modeli PhiUSIIL'e ek olarak
PhreshPhish'in **resmî train bölmesiyle** eğitiyor (`scripts/prepare_mixed_split.py`). PhreshPhish test
bölmesi eğitimde veya model/ayar seçiminde kullanılmadı; ayarlar karma doğrulama kümesinden alındı.
Ancak PhreshPhish test, E6'da zaten açılmıştı, bu nedenle E7 bağımsız bir test değil, ek analizdir ve
`docs/final_runs.txt`'teki 11 koşuya girmez. PhiUSIIL test kümesi hiçbir yerde kullanılmadı;
yalnızca PhreshPhish-train'den çakışan alan adlarını atmak için alan adları okundu (`mixed_split_manifest.json`).

**Veri.** PhreshPhish train'den yalnızca url+etiket (19 MB, HTTP aralık okuması). PhiUSIIL'in tüm
bölmelerinde ve PhreshPhish test'te geçen alan adları atıldı (320.126 satır), kalandan sınıf dengeli
100.000 satır (alan adı başına en çok 20 URL) alındı: 90.140 train, 9.860 val (alan adına göre bölündü).

**Sonuçlar.** Eşik 0,5; PhreshPhish test, 122.761 URL.

<!-- tablo: E7, karma eğitim (ek analiz) -->
| Model | Tohum | Parametre | Karma val makro-F1 | PhreshPhish makro-F1 | FPR | Recall | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Öğretmen | 42 | 116.898 | 0.9749 | 0.8947 | 0.084 | 0.875 | 0.956 |
| Öğrenci (damıtmasız) | 42, 123, 2026 | 13.330 | 0.9719 ± 0.0006 | 0.878 ± 0.006 | 0.131 ± 0.020 | 0.907 | 0.953 |
| Öğrenci (damıtılmış, T=1, α=0.5) | 42 | 13.330 | 0.9719 | 0.8896 | 0.118 | 0.914 | 0.956 |
| *E6: öğrenci, `host` (ek analiz)* | 42, 123, 2026 | 11.618 | 0.829 ± 0.001 | 0.756 ± 0.017 | 0.210 | 0.731 | 0.815 |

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
   --audit results/tables/mixed300k_split_manifest.json` (süzmeden sonra 166.278 ek satır kalır).
5. **Çok öğretmenli damıtma** (`mixed300k`, T = 1, α = 0.5). Öğrenci, farklı yapıda üç
   öğretmenin (CNN, çift yönlü GRU, 2 katmanlı Transformer; hepsi tohum 42, 102–117 bin parametre) olasılık
   ortalamasından öğrendi. Öğretmenlerin val makro-F1'i 0.9682, 0.9659 ve 0.9498; ortalamalarınınki 0.9709.
   Öğrenciler 13.490 parametreli; 3 tohum:

   <!-- tablo: Çok öğretmenli damıtma, karma doğrulama kümesi (3 tohum) -->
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

   Aynı modeller PhreshPhish testinde de ölçüldü (122.761 URL, eşik 0.5; `test_cross_multi_teacher.csv`):

   <!-- tablo: Çok öğretmenli damıtma, PhreshPhish testi (öğrenciler 3 tohum, öğretmenler tohum 42) -->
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
   test E6'da açılmıştı; yanlış alarm hâlâ %6,5–13, tek başına kullanıma yeterli değil.

## 4.8 E7 ve E8: gerçekçi işletme noktası ve gerçek-site denemesi (ek analiz)

Bu bölümdeki bütün sonuçlar **ek analizdir**: PhreshPhish test kümesi E6'da açıldığından ve aşağıdaki kararların
çoğu o kümenin sonuçları görüldükten sonra alındığından, buradaki sayılar bağımsız test sonucu sayılmaz.

**Gerçekçi işletme noktası** (`scripts/realistic_eval.py`; `results/tables/realistic_operating_points_300k_*.csv`).
Eşik, karma doğrulama kümesinde (PhreshPhish train kaynaklı satırlar) hedef FPR'ye göre seçilip PhreshPhish
test'e uygulandı. Kimlik avı oranı π olan bir trafikte kesinlik = recall·π / (recall·π + FPR·(1−π)). Üç
tohumlu öğrenci topluluğu (olasılık ortalaması, `mixed300k`) tek öğrencilerden daha iyi: makro-F1 0.9135 (tek
öğrenciler 0.897–0.907, ortalama ≈ 0.902), FPR 0.072, recall 0.903.

<!-- tablo: Gerçekçi işletme noktaları (üç tohumlu öğrenci topluluğu, PhreshPhish) -->
| Hedef FPR (val) | Dış kümede FPR | Dış kümede recall | Kesinlik (π = 0.5) | (π = 0.1) | (π = 0.01) | (π = 0.001) |
|---|---|---|---|---|---|---|
| %5 | %5.9 | %89.4 | 0.938 | 0.628 | 0.133 | 0.015 |
| %1 | %1.5 | %78.9 | 0.981 | 0.852 | 0.344 | 0.049 |
| %0.1 | %0.09 | %57.8 | 0.999 | 0.987 | 0.871 | 0.401 |

Yorum: yanlış alarmı %0,1 düzeyine indirmek recall'u %58'e düşürüyor; çok seyrek kimlik avı oranlarında
(π = 0.001) kesinlik en iyi noktada bile ≈ 0.40. Yani sistem tek başına bir engelleme kararı için değil, ikinci
bir sinyal ya da inceleme kuyruğu için uygun. Negatif sınıfa 3 kat kayıp ağırlığı vermek (`--neg-weight 3`)
öğrenciyi kötüleştirdi (PhreshPhish makro-F1 0.888), bu yöntem bırakıldı (`test_cross_mixed300k_seeds_negw3.csv`).

**Gerçek-site duman testi** (`scripts/check_sites.py`; 20 elle seçilmiş meşru ve 7 kimlik avı benzeri URL;
istatistiksel kanıt değil, küçük bir örnek). Demoda kullanıcının denediği meşru sitelerde yüksek yanlış alarm
görüldü: küçük bir kişisel site (bilinmeyen alan adı), marka adlı bir kök URL, bir uygulama paneli URL'si ve
bir arama sonucu sayfası. Alan adları burada tür olarak yazıldı. Nedeni eğitim verisinin dar olması:
meşru URL'ler ağırlıkla kök sayfa ve haber/içerik sitelerinden geliyor. Veriyi genişleten ya da değiştiren üç bölme (`wide`, `wide2`, `wide3`) ile dört eğitim yapıldı (hepsi PhreshPhish
test kümesi etkisi altında):

<!-- tablo: Gerçek-site denemeleri (ek analiz) -->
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
eşleşme) Tranco'nun en popüler 5.000 alan adı arasındaysa karar "Bilinen site (beyaz liste)" olur; modelin ham
olasılığı yanında gösterilir ve "Beyaz liste: kapalı" düğmesiyle ham model görülebilir. Kullanıcı bilgisi içeren
URL'ler (`site@evil`), alt alan adları ve içerik barındıran ya da yönlendirme yapan adresler (ör. `docs.google.com`,
`sites.google.com`, `github.io`, `bit.ly`) beyaz listeye alınmaz. Bu katman modelin başarımını değiştirmez ve
raporlanan makro-F1/FPR sayılarına dahil değildir. Listede olmayan meşru siteler (ör. küçük kişisel site,
uygulama paneli, web posta) yine modelin ham çıktısıyla değerlendirilir ve yanlış alarm verir.

## Kaynaklar (bu bölüm için)
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.
- Selvaraju, R. R. vd. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV.
- Prasad, A., Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL detection framework. Computers & Security.
