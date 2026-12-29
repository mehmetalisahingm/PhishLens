# Sunum: Utku'nun slaytları (6–10)

> O-08 taslağı. Toplam 10 dakika; Utku'nun kısmı ~5 dakika, slayt başına ~1 dakika.
> Her slaytta: **ekranda ne var**, **ne söylenecek** (konuşma metni) ve **olası sorular**.
> Aksi yazmadıkça sayılar doğrulama kümesinden; test sonuçları (O-04, 18 Aralık) "test" diye belirtildi.
> Mehmet'in 1–5. slaytları: problem, veri, sızıntısız bölme, baseline, öğretmen.

---

## Slayt 6: Bilgi damıtma

**Ekranda**
- Şema: Öğretmen CNN (114 bin parametre) → yumuşak olasılıklar → Öğrenci CNN (12 bin parametre)
- Formül: `L = (1 − α)·CE + α·T²·KL(öğretmen_T ‖ öğrenci_T)`
- Tablo (3 tohum, doğrulama):

| | Makro-F1 | PR-AUC |
|---|---|---|
| Öğretmen | 0.99757 ± 0.00004 | 0.99849 |
| Öğrenci, damıtmasız | 0.99748 ± 0.00009 | 0.99844 |
| Öğrenci, damıtılmış (T = 1) | 0.99748 ± 0.00006 | 0.99858 |

- Alt satır: **Test (makro-F1): öğretmen 0,99928 · damıtmasız 0,99924 · damıtılmış 0,99925**

**Konuşma metni**
> "Öğretmenin bilgisini on kat küçük bir öğrenciye aktarmak için bilgi damıtma kullandık. Öğrenci hem
> gerçek etiketten hem de öğretmenin yumuşatılmış olasılıklarından öğreniyor. Sıcaklık T bu olasılıkları
> yumuşatıyor; T kareyle çarpmamızın nedeni, T'ye bölünce küçülen gradyanı telafi etmek. Böylece α'nın
> anlamı T değişince kaymıyor. Üç sıcaklık denedik, en iyisi T = 1 oldu ama farklar gürültü düzeyindeydi.
> Asıl sonuç şu: üç tohumda damıtma makro-F1'i iyileştirmedi, iki öğrenci de 0,99748. Nedeni tavan
> etkisi: öğretmenle öğrenci arasındaki fark zaten on binde bir; damıtmanın kapatacağı bir açık yok.
> Test kümesi de aynı şeyi söyledi: 0,99924'e karşı 0,99925. Doğrulamada PR-AUC'de gördüğümüz küçük
> avantaj da testte tekrarlanmadı."

**Olası sorular**
- *T² neden var?* → T'ye bölünce yumuşak hedef teriminin gradyanı ~1/T² küçülür; T² bunu telafi eder,
  iki kaybın dengesi T'den bağımsız kalır (Hinton 2015). T = 4'te T² olmadan gradyan 16 kat küçülüyor.
- *Damıtma neden işe yaramadı?* → Tavan etkisi; öğrenci damıtmasız da öğretmen seviyesinde. Ayrıca
  modeller basit bir biçim kuralı öğreniyor (slayt 8), öğretmenin aktaracağı ek "karanlık bilgi" az.
- *Neden 3 tohum?* → Tek tohumla damıtma +0,00015 gösterdi; 3 tohumla bunun şans olduğu çıktı.
- *Daha zor bir veride damıtma işe yarar mı?* → Ek analizde (karma veri, 3 tohum, doğrulama) küçük bir kazanç
  gördük: damıtmasız 0,9655, tek öğretmenli 0,9667, üç öğretmenli (CNN + GRU + Transformer) 0,9674. Üç
  öğretmenli, damıtmasızı üç tohumda da geçti; ama tek öğretmenliden iyi olduğunu söyleyemeyiz.

---

## Slayt 7: Verimlilik

**Ekranda**

| Model | Parametre | Boyut | CPU süresi / URL |
|---|---|---|---|
| Öğretmen | 114.306 | 0,45 MB | 0,50 ms |
| Öğrenci | 12.034 | 0,05 MB | 0,10 ms |

- Büyük yazı: **9,5× daha az parametre · 9× daha küçük · ~5× daha hızlı · makro-F1 kaybı ~0,0001**

**Konuşma metni**
> "Öğrenci, öğretmene göre 9,5 kat daha az parametreye sahip, 9 kat daha küçük ve yaklaşık 5 kat daha
> hızlı. Başarı kaybı yalnızca on binde bir. Ölçümü aynı bilgisayarda, tek URL ve tek iş parçacığıyla,
> 500 tekrarın medyanı olarak yaptık. Mutlak milisaniyeler makinenin o anki durumuna göre değişiyor;
> ilk ölçümümüz güç tasarrufu yüzünden yedi kat yavaş çıktı. Bu yüzden oranı raporluyoruz: dört ölçümde
> de öğretmen öğrenciden 4,5 ila 5 kat yavaştı. Yani pratikte küçük model yeterli."

**Olası sorular**
- *Neden mutlak süre değil oran?* → Dizüstü bilgisayarda frekans ve çekirdek türü değişiyor; oran kararlı.
- *Damıtılmış öğrenci daha mı hızlı?* → Hayır, iki öğrenci aynı mimaride; damıtma yalnızca eğitimi
  değiştirir, çıkarım maliyetini değiştirmez.

---

## Slayt 8: Model neye bakıyor? (XAI)

**Ekranda**
- `results/figures/xai_cases_val.html`'den 2 örnek (maskeli): bir meşru (`https://www.•••••.•••`,
  `www.` mavi) ve bir kimlik avı (şema ve `/` kırmızı)
- Kısa yol tablosu:

| URL'yi değiştir (alan adı aynı) | Tahmin değişen |
|---|---|
| Meşru: `www.` sil | %99,7 |
| Meşru: `https` → `http` | %100 |
| Meşru: sona `/` ekle | %100 |
| Kimlik avı: yalnızca `www.` ekle | %1 |

- Alt yazı: **Kaçırılan 82 kimlik avının 82'si `https://www.<alan adı>` biçiminde**

**Konuşma metni**
> "Modelin neye baktığını Integrated Gradients ve Grad-CAM ile inceledik. Kırmızı karakterler kimlik avı
> yönünde, mavi karakterler meşru yönünde oy veriyor. Meşru kararlarda en güçlü kanıt `www.`; kimlik
> avında şema ve yol karakterleri. Bunu test ettik: meşru bir URL'de alan adına hiç dokunmadan sadece
> `www.`'yi sildik ya da sona bir eğik çizgi ekledik. Model neredeyse her seferinde kararını kimlik avına
> çevirdi. Yani model kimlik avını değil, URL'nin biçimini öğrenmiş: `https://www.` ile başlayıp yolu
> olmayan her şeye meşru diyor. Kaçırdığı 82 kimlik avının hepsi de tam bu biçimde. Öğretmen ve öğrenci
> aynı kısa yolu kullanıyor."

**Olası sorular**
- *IG ile Grad-CAM farkı?* → IG: karakter çıkarılırsa çıktı ne kadar değişir, işaretli. Grad-CAM:
  filtreler nerede aktif, yalnızca tahmin edilen sınıf yönünde. İkisi aynı ana bulguyu verdi.
- *URL'lere istek gönderdiniz mi?* → Hayır; bütün değişiklikler metin üzerinde, alan adları maskeli.
- *Öğretmen ve öğrenci aynı yere mi bakıyor?* → Kimlik avında %90 aynı bölge; meşruda daha az
  (öğrenci `www.`'ye, öğretmen şemaya daha çok dayanıyor).

---

## Slayt 9: Sınırlılıklar ve ikinci veri seti (E6)

**Ekranda**
- **Tavan etkisi:** tek satırlık biçim kuralı %99,74; TF-IDF 0,996; modeller arası fark ≤ 0,0015
- **Toplama yanlılığı:** meşru URL'lerin %100'ü ana sayfa biçiminde → model kaynağı öğreniyor
- **E6, PhreshPhish** (hiç görülmemiş veri seti, 122.761 URL; eğitim ve ayar yok):

| | PhiUSIIL doğrulama | PhreshPhish |
|---|---|---|
| Öğretmen makro-F1 (3 tohum) | 0,9976 | **0,254** |
| Meşru URL'lerin kimlik avı sayılma oranı (FPR) | ~0 | **~%100** |
| Öğrenciler (damıtmasız / damıtılmış) | 0,9975 | **0,255 / 0,255** |

- Alt yazı: **Hipotezi sonuçtan önce yazdık; test doğruladı.**
- Küçük not: zamana göre bölme yok; tek öğretmen tohumu; sabit eşik

**Konuşma metni**
> "Sonuçlarımızı dürüstçe değerlendirmek gerekirse: bu veri setinde problem neredeyse çözülmüş; tek
> satırlık bir biçim kuralı bile yüzde 99,7 doğruluk veriyor. Bunun nedeni toplama yanlılığı: meşru
> URL'lerin hepsi ana sayfa, kimlik avları tam URL. Bu yanlılık eğitimde de testte de aynı olduğu için
> alan adına göre bölmek onu çözmüyor. Bu yüzden modelleri hiç görmedikleri ikinci bir veri setinde,
> PhreshPhish'te test ettik. XAI bulgusundan sonra modelin çökeceğini öngörüp bunu sonuçtan önce
> yazmıştık. Öyle de oldu: öğretmenin makro-F1'i 0,9976'dan 0,254'e düştü, meşru URL'lerin neredeyse
> hepsine kimlik avı dedi. Öğrenciler de aynı şekilde çöktü: 0,255. Çünkü orada meşru URL'lerin çoğunun
> yolu var ve model 'yol varsa kimlik avı' kuralını öğrenmişti. Yani bu veri setindeki yüksek skor, gerçek dünyaya genellenmiyor."

**Olası sorular**
- *Bu model gerçek hayatta kullanılabilir mi?* → Hayır; E6 bunu gösterdi: yollu meşru URL'lerin neredeyse
  tamamını kimlik avı sayıyor.
- *Neden E6 önemli?* → Aynı veri setinin test kümesi aynı yanlılığı taşır; farklı kaynaktan bir veri seti
  gerçek genellemeyi gösterir.
- *Kısa yolu düzeltmeyi denediniz mi?* → Ek analiz olarak evet: URL'yi yalnızca alan adına indirince
  PhreshPhish'te 0,756'ya çıkıyor, ama basit TF-IDF + LR de aynı girdiyle 0,776 alıyor. Bunu sonucu
  gördükten sonra yaptığımız için ana sonuç olarak değil, ek analiz olarak raporluyoruz.
- *Şema ve `www.`'yi silmek yetmedi mi?* → Hayır (0,332); yol duruyor ve PhiUSIIL'de yol yalnızca kimlik
  avında var.
- *PhreshPhish'i test kümesinden önce mi açtınız?* → Evet, raporda açıkça yazdık. Teste giren koşular
  bundan sonra değişmedi; öğrencilerin E6 sonucunu ana testle birlikte aldık:
  onlar da çöktü (0,255), damıtma bunu düzeltmedi.

---

## Slayt 10: Sonuç

**Ekranda**
1. Sızıntısız bölmede karakter CNN'leri doğrulamada ~0,9975, **testte ~0,9992–0,9993** makro-F1
2. 12 bin parametreli öğrenci ≈ öğretmen; 9,5× küçük, ~5× hızlı
3. Damıtma bu veri setinde fark yaratmadı (tavan etkisi)
4. XAI: modeller URL biçimine dayanıyor; doğrulamada kaçırılan bütün kimlik avları bu kısa yoldan
5. E6: ikinci veri setinde öğretmen 0,254, öğrenciler 0,255 (doğrulamada ~0,9975); yüksek skor genellenmiyor
6. Gelecek: biçim dengelenmiş veri, zamana göre bölme, daha zor veride damıtma (ek analizde küçük kazanç)

**Konuşma metni**
> "Özetle: küçük bir karakter CNN'i, büyük modelle aynı başarıyı on kat daha küçük ve beş kat daha hızlı
> sağlıyor. Damıtma bu veri setinde fark yaratmadı, çünkü kapatılacak bir açık yoktu. En önemli bulgumuz
> açıklanabilirlikten geldi: yüksek skorlar büyük ölçüde URL biçiminden kaynaklanıyor ve ikinci veri
> setinde bu skorlar çöküyor. Bu, kimlik avı veri setlerinin nasıl toplandığına dikkat edilmesi
> gerektiğini gösteriyor. Gelecekte biçim dengelenmiş
> bir veri setiyle ve zamana göre bölmeyle çalışmayı öneriyoruz. Teşekkürler."

---

## Hazırlık notları

- Slayt 8'deki örnekler için `results/figures/xai_cases_val.html`'i tarayıcıda açıp ekran görüntüsü alın
  (alan adları zaten maskeli).
- O-10 provasında Mehmet'in kısmındaki şu soruları da cevaplayabilmelisin: *Neden eTLD+1 bölmesi?*
  (aynı sitenin URL'leri hem eğitimde hem testte olmasın), *Baseline neden önemli?* (TF-IDF 0,996
  tavanı gösterdi).
- Süre: her slayt ~60 saniye; konuşma metinleri yüksek sesle ~50–60 saniye.
