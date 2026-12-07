# Rapor 2: Sonuçlar, damıtma, XAI, verimlilik (U-15 taslağı)

> **Durum:** Taslak. Bu bölümdeki tüm sayılar **doğrulama** kümesindendir. Test kümesi sonuçları
> 17 Aralık'taki tek seferlik değerlendirmeden (O-04) sonra `[TEST]` ile işaretli yerlere girecek;
> doğrulama sayıları o zaman "model seçimi" bağlamında kalacak. Test sonuçlarına bakıldıktan sonra
> hiçbir ayar değiştirilmeyecek.

Ortak düzen: alan adı (eTLD+1) bazlı sızıntısız bölme, `max_len` = 256, tohumlar 42, 123, 2026,
ortalama ± standart sapma (ddof = 1). Etiket: 1 = kimlik avı, 0 = meşru.

## 4.1 E1: Ana karşılaştırma

| Model | Parametre | Makro-F1 | Kimlik avı recall | FPR | PR-AUC |
|---|---|---|---|---|---|
| Çoğunluk sınıfı | – | 0.3656 | 0.0000 | 0.0000 | 0.4237 |
| TF-IDF + lojistik regresyon (C = 10) | – | 0.9963 | 0.9915 | 0.0000 | 0.9984 |
| Öğretmen CNN | 114.306 | 0.99757 ± 0.00004 | 0.99444 ± 0.00014 | 0.00003 ± 0.00006 | 0.99849 ± 0.00004 |
| Öğrenci CNN, damıtmasız | 12.034 | 0.99748 ± 0.00009 | 0.99431 ± 0.00014 | 0.00008 ± 0.00008 | 0.99844 ± 0.00006 |
| Öğrenci CNN, damıtılmış (T = 1, α = 0.5) | 12.034 | 0.99748 ± 0.00006 | 0.99428 ± 0.00020 | 0.00007 ± 0.00006 | 0.99858 ± 0.00001 |

Öğretmen makro-F1'i tohum başına 0.99761 / 0.99758 / 0.99752 (42 / 123 / 2026; M-08); FN 82 / 81 / 85.
Damıtmada yalnızca tohum 42 öğretmeni kullanıldı. Öğretmen ile öğrenciler arasındaki makro-F1 farkı
~0.0001'dir; damıtılmış öğrencinin PR-AUC'si (0.99858) öğretmeninkinden (0.99849) bile biraz yüksektir.

`[TEST]` Aynı tablo test kümesi için (`results/tables/test_final.csv`, M-13).

**Yorum.** Bütün öğrenilen modeller doğrulama makro-F1'inde 0.996–0.998 aralığında; aralarındaki
farklar tohumlar arası oynamayla (~0.0001) aynı büyüklükte. Karakter tabanlı CNN'ler TF-IDF + LR'yi
yalnızca ~0.001 geçiyor. Bu tavan etkisinin nedeni Bölüm 4.5'te gösterilmektedir: veri setinde meşru
URL'lerin tamamı aynı biçimde (`https://www.<alan adı>`, yol yok).

## 4.2 E2: Bilgi damıtma

**Kayıp.** Öğrenci, `L = (1 − α)·CE(y, z_s) + α·T²·KL(softmax(z_t / T) ‖ softmax(z_s / T))` ile
eğitildi; öğretmen donuk tutuldu (gradyan almaz, `eval` modunda).

**T² neden var.** Logitler T'ye bölündüğünde yumuşak hedef teriminin gradyanı yaklaşık 1/T² oranında
küçülür. T² ile çarpmak bu terimi sıcaklıktan bağımsız olarak CE ile aynı ölçekte tutar; böylece α'nın
anlamı T değiştikçe kaymaz (Hinton vd., 2015). Sentetik bir partide KL teriminin öğrenci logitlerine göre
gradyan normu:

| T | T² ile | T² olmadan |
|---|---|---|
| 1 | 0.0600 | 0.0600 |
| 2 | 0.0707 | 0.0177 |
| 4 | 0.0751 | 0.0047 |
| 8 | 0.0764 | 0.0012 |

**Sıcaklık ızgarası** (α = 0.5, tohum 42, yalnızca doğrulama; `results/tables/e2_distill_grid_val.csv`):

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

`[TEST]` Damıtılmış ve damıtmasız öğrencinin test kümesi karşılaştırması.

## 4.3 E3 ve E4

`[M-09]` Rastgele bölme ile alan adı bölmesi (`results/tables/e3_split_protocol.csv`).
Hazırlık notu: TF-IDF + LR iki bölmede de ~0.996 (`baseline_split_*_val.json`); sızıntının bu veri
setindeki etkisi küçük olabilir.

`[M-10]` URL uzunluğu 128 ve 256 (`results/tables/e4_maxlen.csv`, kesilme oranı ile birlikte).

## 4.4 E5: Verimlilik

Ölçüm: aynı makine (Intel Core i7-13700H, Windows 11, PyTorch 2.9.1 CPU), batch = 1, tek iş parçacığı,
50 ısınma + 500 tekrar, medyan (`results/tables/efficiency.csv`).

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

**Kısa yol testi** (URL metni değiştirilip tahminin değişme oranı; `results/tables/xai_shortcut_val.csv`):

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
3. Hataların tamamı bu kuraldan kaynaklanır: kaçırılan 82 kimlik avının 82'si `https://www.<alan adı>`
   biçiminde ve yolsuzdur. Doğrulama kümesinde bu biçimdeki kimlik avlarının %73'ü kaçırılmaktadır.
4. Öğretmen ve öğrenci kimlik avında büyük ölçüde aynı bölgelere bakar (en etkili bölge %90,5 aynı),
   meşruda daha az (%16): öğrenci `www.`'ye (pay 0.40 ve 0.25), öğretmen şemaya daha çok dayanır.
   Damıtma, öğrencinin açıklamalarını öğretmeninkilere benzetmemiştir.
5. Sonuç olarak yüksek skorlar büyük ölçüde veri setinin toplama biçimini yansıtır; model gerçek
   dünyada `http`'li ya da yollu meşru URL'leri büyük olasılıkla kimlik avı sayacaktır. Bu, Bölüm
   5'teki sınırlılıklara (O-06) ve E6'nın gerekçesine bağlanır.

## 4.6 E6: Veri setleri arası genelleme

`[M-11, TEST]` İkinci veri seti (PhreshPhish) üzerinde, PhiUSIIL ile eğitilmiş modellerin sonuçları
(`results/tables/test_cross.csv`). Beklenti (Bölüm 4.5'e dayanarak): biçim kısa yoluna dayanan modellerin
performansı belirgin biçimde düşecektir.

## Kaynaklar (bu bölüm için)
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.
- Selvaraju, R. R. vd. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV.
- Prasad, A., Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL detection framework. Computers & Security.
