# Rapor 3: Sınırlılıklar, sonuç, yapay zekâ beyanı (O-06 taslağı)

> **Durum:** Taslak (ortak bölüm; ikimiz de okuyup düzelteceğiz). Sayılar doğrulama kümesindendir;
> test sonuçları O-04'te (18 Aralık) girildi; "Test" etiketli sayılar `results/tables/test_final.csv` ve
> `test_cross_students.csv` dosyalarındandır.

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
(meşru = `https://www.` ile başlar, yolu yoktur) tüm veride %99,74 doğruluk verir; TF-IDF + lojistik
regresyon doğrulamada 0.9963 makro-F1'e ulaşır. Bu nedenle modeller arasındaki farklar (≤ 0.0015)
istatistiksel olarak ayırt edilmesi güç bir aralıkta kalır.

Açıklanabilirlik analizi (Bölüm 4.5), öğrenilen modellerin de bu kurala dayandığını doğrudan gösterir:
meşru bir URL'nin alan adına dokunmadan `www.` silmek, `https`'i `http` yapmak ya da sona `/` eklemek
öğretmen ve öğrencinin kararını %99,7–100 oranında kimlik avına çevirir. Kaçırılan 82 kimlik avının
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

PhreshPhish'e göre karma eğitimde yanlış alarm %6,5–13 aralığında kalıyor (Bölüm 4.7). Demoda elle denenen
meşru sitelerin bir kısmında (küçük/bilinmeyen alan adı, marka kelimesi içeren alan adı, uygulama paneli URL'si)
model yüksek kimlik avı olasılığı verdi (Bölüm 4.8). Eğitim verisini genişleten denemeler (FineWeb yollu URL'ler,
Tranco kök URL'leri, daha büyük model, `www.`/şema rastgeleleştirme) bunu tam gidermedi. PhreshPhish tabanlı sayılar da iyimser olabilir:
PhreshPhish'in meşru kısmı da toplama yanlılığı taşır. Bu nedenle model tek başına bir güvenlik kararında
kullanılmamalıdır; en fazla ikinci bir sinyal olarak anlamlıdır. Gerçek sistemler popüler alan adlarını modelden
önce ayrı bir beyaz listeyle süzer; demoda Tranco ilk 5.000 için böyle bir katman var (açılıp kapatılabilir),
ama değerlendirme sayılarına girmez ve listede olmayan meşru siteler (küçük, bilinmeyen alan adları, alt alan
adları) yine yanlış alarm verir. Ek olarak hatanın bir kısmı `www.` ve `http://` gibi biçim işaretlerinden
geliyor (Bölüm 4.8); bunu kırmayı deneyen eğitim PhreshPhish başarımını düşürdü.

## 6. Sonuç

- Alan adı bazlı sızıntısız bölmede karakter tabanlı CNN'ler doğrulama makro-F1'inde ~0.9975'e ulaştı;
  TF-IDF + LR'yi yalnızca ~0.001 geçtiler. Test kümesinde (PhiUSIIL) makro-F1 ≈ 0.9992–0.9993; TF-IDF + LR 0.9987.
- 12 bin parametreli öğrenci, 114 bin parametreli öğretmenle neredeyse aynı başarıyı (fark ~0.0001)
  9,5 kat daha küçük ve ~5 kat daha hızlı bir modelle sağlıyor. Pratik açıdan küçük model yeterlidir.
- Bilgi damıtma bu veri setinde makro-F1'i iyileştirmedi; nedeni tavan etkisidir: öğrencinin kapatacağı
  bir açık yoktur.
- Açıklanabilirlik analizi, iki modelin de URL biçimine dayandığını ve doğrulamada kaçırılan bütün
  kimlik avlarının bu kısa yoldan geldiğini gösterdi. Bu bulgu, yüksek skorların veri toplama biçimini yansıttığını ortaya koyuyor.
- İkinci veri setinde (PhreshPhish, E6) öğretmenlerin makro-F1'i 0.9976'dan 0.254'e düştü; meşru URL'lerin
  neredeyse tamamı kimlik avı sayıldı. Kısa yol gerçek genellemeyi bozuyor. Girdi alan adına indirgenince
  genelleme artıyor (0.756), ama basit bir TF-IDF + LR de aynı düzeye ulaşıyor (ek analiz). Öğrenciler de PhreshPhish'te öğretmenler gibi çöktü (makro-F1 0.255).
- **Ek analiz:** PhreshPhish'in eğitim bölmesi de eklenince çöküş büyük ölçüde gideriliyor (öğretmen 0.908, öğrenci 0.903;
  tek tohum), ama 0.5 eşiğinde yanlış alarm %6,5–8 düzeyinde kalıyor. Bu daha zor veride çok öğretmenli damıtma hem doğrulamada
  (0.9655 → 0.9674) hem PhreshPhish testinde (0.9032 → 0.9081) küçük bir kazanç verdi (3 tohum); tek öğretmenliden
  iyi olduğu söylenemez.
- **Gelecek çalışma:** biçim dengelenmiş bir veri seti (meşru URL'lerde yol ve `http` örnekleri), zamana
  göre bölme, ek analizde en yüksek sonucu veren GRU'nun (0.9252, tek tohum) farklı tohumlarla ve tek başına öğretmen
  olarak denenmesi, damıtma kazancının bağımsız bir test kümesinde ve daha büyük bir öğretmen–öğrenci açığında sınanması.

## 7. Yapay zekâ kullanım beyanı

Bu projede iki üye de üretken yapay zekâ araçları kullandı. Kullanım her PR'ın "Yapay zekâ kullanımı"
bölümünde kayıt altına alındı; aşağıdaki tablo bu kayıtların özetidir.

<!-- tablo: Yapay zekâ kullanımı -->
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
