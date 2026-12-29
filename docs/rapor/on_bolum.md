# PhishLens: Karakter tabanlı 1B CNN ve bilgi damıtma ile kimlik avı URL tespiti

Mehmet Ali Şahin · Utku `[soyadı ve öğrenci numaraları eklenecek]`<br>
YZM393 Yapay Sinir Ağları dönem projesi · Samsun Üniversitesi · 2026–2027 Güz<br>
Kod: <https://github.com/mehmetalisahingm/PhishLens>

## Özet

Bu projede kimlik avı URL'lerini yalnızca karakterlerine bakarak tespit eden bir öğretmen CNN'in bilgisini 9,5 kat
daha küçük bir öğrenci CNN'e aktardık. Alan adına göre sızıntısız bölünen PhiUSIIL test kümesinde öğretmen de
öğrenciler de 0.9992–0.9993 makro-F1 aldı; öğrenci CPU'da yaklaşık 5 kat hızlıdır ve damıtma bu veri setinde fark
yaratmadı. Açıklanabilirlik analizi bu yüksek skorun büyük ölçüde URL biçimine dayandığını gösterdi: aynı modeller
bağımsız PhreshPhish kümesinde 0.25 makro-F1'e düştü. Eğitime PhreshPhish'in eğitim bölmesi eklendiğinde (ek analiz)
sonuç yaklaşık 0.90'a çıktı; bu daha zor veride üç farklı öğretmenden damıtılan öğrenci damıtmasız olanı üç
tohumda da geçti (0.9081 ve 0.9032). Yanlış alarm oranı hâlâ %6,5–13 olduğundan sistem tek başına bir engelleme
kararı için değil, ikinci bir sinyal olarak uygundur.
