# Karakter tabanlı 1B CNN ve bilgi damıtma ile kimlik avı URL tespiti

**PhishLens** · YZM393 Yapay Sinir Ağları dönem projesi · Samsun Üniversitesi · 2026–2027 Güz

Hazırlayanlar: Mehmet Ali Şahin, Utku `[soyadı]` · Kod: <https://github.com/mehmetalisahingm/PhishLens>

## Özet

Bu projede bir URL'nin kimlik avı olup olmadığını, sayfaya bağlanmadan yalnızca karakterlerine bakarak
tahmin ettik. 114.306 parametreli bir öğretmen CNN'in bilgisini 12.034 parametreli bir öğrenciye bilgi damıtma
ile aktardık ve sonuçları, aynı sitenin URL'lerinin eğitim ve teste birlikte düşmediği alan adı bazlı bölmede
ölçtük. PhiUSIIL test kümesinde öğretmen 0.99928, damıtmasız öğrenci 0.99924, damıtılmış öğrenci 0.99925 makro-F1
aldı; TF-IDF + lojistik regresyon 0.9987'de kaldı. Öğrenci 9,5 kat daha küçük ve yaklaşık 5 kat daha hızlı, ama
damıtma bu veri setinde ölçülebilir bir kazanç sağlamadı.

Açıklanabilirlik analizi bu yüksek skorların büyük ölçüde URL'nin biçiminden (`https://www.` ve yolun olmaması)
geldiğini gösterdi. İkinci bir veri setinde (PhreshPhish) aynı modellerin makro-F1'i yaklaşık 0.25'e düştü ve meşru
URL'lerin neredeyse tamamı kimlik avı sayıldı. Ek analizlerde karma eğitim bu çöküşü büyük ölçüde giderdi
(yaklaşık 0.90) ve üç farklı öğretmenden damıtılan öğrenci damıtmasızı üç tohumda da geçti (0.9081 ve 0.9032), ancak
yanlış alarm oranı tek başına kullanım için yüksek kaldı.
