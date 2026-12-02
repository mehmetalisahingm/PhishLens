"""Veri temizliği ve SIZINTISIZ bölme. [SORUMLU: Mehmet — M-02, M-03, M-04]

Bu dosya projenin en kritik parçası: hocanın %30'luk "teknik doğruluk / sızıntısız
deney" ölçütü büyük ölçüde burada kazanılır ya da kaybedilir.

Testler: tests/test_data.py  →  `pytest tests/test_data.py -v`
"""
from __future__ import annotations

import pandas as pd

# Modele ASLA girmeyecek sütunlar (etiketi dolaylı taşır, öneri B5).
# Biz zaten yalnızca URL metnini kullanıyoruz; bu liste raporda gerekçe olarak geçer.
LEAKY_COLUMNS = ["URLSimilarityIndex", "URLTitleMatchScore", "DomainTitleMatchScore"]


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """M-02. Ham PhiUSIIL tablosunu temizler.

    Girdi: en az 'URL' ve 'label' sütunlu ham DataFrame (kaynakta 0 = phishing, 1 = meşru).
    Çıktı: yalnızca ['url', 'label'] sütunları, index sıfırdan.

    Yapılacaklar (sırayla):
      1. Sütunları seç ve 'url', 'label' olarak yeniden adlandır.
      2. Etiketi ÇEVİR: bizim kuralımız 1 = kimlik avı, 0 = meşru.
      3. URL'nin baş/son boşluklarını sil; boş URL'leri at.
      4. Şema ve alan adını küçük harfe çevir, yol/sorguyu OLDUĞU GİBİ bırak
         ("HTTPS://PayPal.com/LogIn?x=A" → "https://paypal.com/LogIn?x=A").
         İpucu: urllib.parse.urlsplit / urlunsplit.
      5. Aynı url + aynı etiket tekrarlarını tek satıra indir.
      6. Aynı url'nin İKİ FARKLI etiketle geçtiği satırların hepsini at (çelişkili etiket).
    Kaç satır atıldığını adım adım print et; bu sayılar rapora girecek.
    """
    raise NotImplementedError("M-02: clean_dataframe")


def registered_domain(url: str) -> str:
    """M-03. URL'nin kayıtlı alan adını (eTLD+1) döndürür, küçük harf.

    Örnekler:
      "https://login.secure.paypal.com/x"  → "paypal.com"
      "http://shop.example.co.uk/a?b=1"   → "example.co.uk"
      "http://192.168.1.10/login"         → "192.168.1.10"   (IP ise IP'nin kendisi)
      "www.google.com"                    → "google.com"     (şemasız da çalışmalı)
    İpucu: tldextract kütüphanesi. Önemli: tldextract.TLDExtract(suffix_list_urls=())
    ile internete çıkmadan, paketle gelen listeyi kullanın (Colab/CI tekrar üretilebilirliği).
    """
    raise NotImplementedError("M-03: registered_domain")


def group_split(df: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed: int = 42) -> pd.DataFrame:
    """M-03. ANA BÖLME: aynı kayıtlı alan adına ait tüm URL'ler TEK bir kümeye düşer.

    Girdi: 'url', 'label' sütunlu temiz DataFrame.
    Çıktı: aynı satırlar + 'domain' ve 'split' ('train'/'val'/'test') sütunları.

    Koşullar (testler bunları kontrol eder):
      - Hiçbir domain iki farklı kümede bulunmaz.
      - Küme boyutları oranlara ±%2 yakın olur.
      - Her kümede kimlik avı oranı genel orana ±%5 yakın olur.
      - Aynı seed → aynı bölme.
    İpucu: StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed) ile veriyi
    20 katlamaya bölüp katlamaları 14 / 3 / 3 olarak train / val / test'e dağıtın
    (20 × %5 = %70 / %15 / %15). Düz GroupShuffleSplit sınıf oranını korumaz,
    denge testi bu yüzden kalabilir. Sonunda her kümenin satır sayısını ve kimlik avı
    oranını yazdırın (rapor tablosu).
    """
    raise NotImplementedError("M-03: group_split")


def random_split(df: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed: int = 42) -> pd.DataFrame:
    """M-04. YALNIZCA E3 karşılaştırması için rastgele (domain'e bakmayan), sınıf
    oranını koruyan bölme. Çıktı biçimi group_split ile aynı ('split' sütunu)."""
    raise NotImplementedError("M-04: random_split")


def domain_overlap(df: pd.DataFrame) -> dict:
    """[HAZIR] Kümeler arasında ortak domain sayısı. group_split için hepsi 0 olmalı;
    random_split için büyük çıkar ve E3'te raporlanır."""
    sets = {s: set(df.loc[df["split"] == s, "domain"]) for s in ("train", "val", "test")}
    return {
        "train∩val": len(sets["train"] & sets["val"]),
        "train∩test": len(sets["train"] & sets["test"]),
        "val∩test": len(sets["val"] & sets["test"]),
    }
