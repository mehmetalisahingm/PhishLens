
"""Veri temizligi ve sizintisiz bolme.
SORUMLU: Mehmet - M-02, M-03, M-04
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd
import tldextract

from sklearn.model_selection import (
    StratifiedGroupKFold,
    train_test_split,
)


LEAKY_COLUMNS = [
    "URLSimilarityIndex",
    "URLTitleMatchScore",
    "DomainTitleMatchScore",
]

# Internet baglantisi olmadan domain analizi
EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())


# =====================================================
# M-02: VERI TEMIZLEME
# =====================================================

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ham PhiUSIIL veri setini temizler."""

    out = df[["URL", "label"]].copy()
    out = out.rename(columns={"URL": "url"})

    print("Baslangic kayit sayisi:", len(out))

    # Eksik verileri temizle
    before = len(out)

    out = out.dropna(subset=["url", "label"])
    out["url"] = out["url"].str.strip()
    out = out[out["url"] != ""].copy()

    print("Eksik ve bos kayit:", before - len(out))

    # Etiketleri tersine cevir
    # 1 = phishing, 0 = mesru
    labels = pd.to_numeric(out["label"], errors="raise")

    if not labels.isin([0, 1]).all():
        raise ValueError("Gecersiz sinif etiketi")

    out["label"] = 1 - labels.astype(int)

    # URL normalizasyonu
    def normalize(url):
        try:
            schemeless = "://" not in url and not url.startswith("//")

            p = urlsplit("//" + url if schemeless else url)

            netloc = p.netloc

            if "@" in netloc:
                userinfo, host = netloc.rsplit("@", 1)
                netloc = userinfo + "@" + host.lower()
            else:
                netloc = netloc.lower()

            normalized = urlunsplit((
                p.scheme.lower(),
                netloc,
                p.path,
                p.query,
                p.fragment,
            ))

            if schemeless and normalized.startswith("//"):
                normalized = normalized[2:]

            return normalized

        except ValueError:
            return url

    out["url"] = out["url"].map(normalize)

    # Tekrar eden URL ve etiketleri sil
    before = len(out)

    out = out.drop_duplicates(
        subset=["url", "label"]
    )

    print("Tekrar eden kayit:", before - len(out))

    # Celiskili etiketleri bul
    conflicts = out.groupby("url")["label"].nunique()

    conflicts = conflicts[conflicts > 1].index

    before = len(out)

    out = out[~out["url"].isin(conflicts)]

    print("Celiskili kayit:", before - len(out))

    # Indexleri yeniden olustur
    out = out.reset_index(drop=True)

    print("Temizlik sonrasi:", len(out))

    print("\nYeni sinif dagilimi:")
    print(out["label"].value_counts())

    return out


# =====================================================
# M-03: KAYITLI DOMAIN CIKARMA
# =====================================================

def registered_domain(url: str) -> str:
    """URL'nin kayitli alan adini (eTLD+1) dondurur."""

    url = str(url).strip()

    try:
        if "://" not in url and not url.startswith("//"):
            url = "//" + url

        parsed = urlsplit(url)

        host = parsed.hostname

        if not host:
            return ""

        host = host.lower().rstrip(".")

        # IP adresi kontrolu
        try:
            return str(ipaddress.ip_address(host))
        except ValueError:
            pass

        # Uluslararasi domainleri standartlastir
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            pass

        # Kayitli domaini bul
        extracted = EXTRACTOR(host)

        if extracted.domain and extracted.suffix:
            return (
                extracted.domain
                + "."
                + extracted.suffix
            )

        # Bilinmeyen domain uzantilarinda
        # host bilgisini kaybetme
        return host

    except ValueError:
        return ""


# =====================================================
# E6: URL NORMALIZASYONU (kisa yol azaltma)
# =====================================================

NORMALIZE_LEVELS = ("none", "basic", "host")
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")


def normalize_url(url: str, level: str = "basic") -> str:
    """URL'nin bicimsel kisa yollarini (sema, 'www.', sondaki '/') siler.

    none : degistirmez.
    basic: 'https://www.a.com/x/' -> 'a.com/x'
    host : yalnizca alan adi (yol, sorgu, parca atilir): 'https://www.a.com/x?y' -> 'a.com'
    """
    if level not in NORMALIZE_LEVELS:
        raise ValueError(f"Bilinmeyen normalizasyon seviyesi: {level}")
    url = str(url)
    if level == "none":
        return url
    url = _SCHEME.sub("", url.strip())
    if url.lower().startswith("www."):
        url = url[4:]
    if level == "host":
        return re.split(r"[/?#]", url, maxsplit=1)[0]
    return url.rstrip("/")


def normalize_series(urls, level: str = "basic"):
    """pandas.Series / liste icin normalize_url."""
    return [normalize_url(u, level) for u in urls]


# =====================================================
# ORTAK YARDIMCI FONKSIYONLAR
# =====================================================

def validate_ratios(ratios):
    ratios = np.asarray(ratios, dtype=float)

    if (
        ratios.shape != (3,)
        or not np.isfinite(ratios).all()
        or np.any(ratios <= 0)
        or not np.isclose(ratios.sum(), 1.0)
    ):
        raise ValueError(
            "Train, val ve test oranlari pozitif "
            "olmali ve toplamlari 1 olmalidir."
        )

    return ratios


def print_split_summary(df):
    """Her kumenin boyutunu ve phishing oranini yazdirir."""

    print("\nVeri bolme sonuclari:")

    for split_name in ("train", "val", "test"):

        subset = df[df["split"] == split_name]

        count = len(subset)

        percentage = count / len(df) * 100

        phishing_rate = subset["label"].mean() * 100

        print(
            f"{split_name}: "
            f"{count} kayit | "
            f"Veri orani: %{percentage:.2f} | "
            f"Phishing: %{phishing_rate:.2f}"
        )


# =====================================================
# M-03: SIZINTISIZ DOMAIN BAZLI BOLME
# =====================================================

def group_split(
    df: pd.DataFrame,
    ratios=(0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Ayni domainin farkli kumelere girmesini engeller."""

    ratios = validate_ratios(ratios)

    out = df.copy().reset_index(drop=True)

    # Domainleri cikar
    out["domain"] = out["url"].map(
        registered_domain
    )

    print("Toplam URL:", len(out))
    print("Benzersiz domain:", out["domain"].nunique())
    print("Bos domain:", out["domain"].eq("").sum())

    n_splits = 20

    if out["domain"].nunique() < n_splits:
        raise ValueError(
            "20 katlamali bolme icin en az "
            "20 farkli domain gerekiyor."
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    out["split"] = ""

    # Varsayilan oranlarda:
    # 14 fold train, 3 fold val, 3 fold test
    target_folds = ratios * n_splits

    fold_counts = np.floor(
        target_folds
    ).astype(int)

    remaining = n_splits - fold_counts.sum()

    remainders = target_folds - fold_counts

    for i in np.argsort(-remainders)[:remaining]:
        fold_counts[i] += 1

    if np.any(fold_counts == 0):
        raise ValueError(
            "Her kume en az bir fold icermelidir."
        )

    train_folds = fold_counts[0]
    val_folds = fold_counts[1]

    X = np.zeros(len(out))

    y = out["label"].to_numpy()

    groups = out["domain"].to_numpy()

    for fold, (_, fold_indices) in enumerate(
        splitter.split(X, y, groups)
    ):

        if fold < train_folds:

            split_name = "train"

        elif fold < train_folds + val_folds:

            split_name = "val"

        else:

            split_name = "test"

        out.loc[fold_indices, "split"] = split_name

    # Guvenlik kontrolu
    if out["split"].eq("").any():
        raise RuntimeError(
            "Bolunmemis kayit bulundu."
        )

    overlaps = domain_overlap(out)

    if any(overlaps.values()):
        raise RuntimeError(
            "Domain sizintisi tespit edildi."
        )

    print_split_summary(out)

    print("\nDomain sizintisi kontrolu:")
    print(overlaps)

    return out


# =====================================================
# M-04: RASTGELE VERI BOLME
# =====================================================

def random_split(
    df: pd.DataFrame,
    ratios=(0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """E3 deneyinde kullanilacak rastgele bolme."""

    train_ratio, val_ratio, test_ratio = (
        validate_ratios(ratios)
    )

    out = df.copy().reset_index(drop=True)

    out["domain"] = out["url"].map(
        registered_domain
    )

    indices = np.arange(len(out))

    # Ilk olarak train ve kalan veri
    train_indices, remaining_indices = (
        train_test_split(
            indices,
            test_size=val_ratio + test_ratio,
            random_state=seed,
            stratify=out["label"],
        )
    )

    # Kalan veriyi validation ve test olarak bol
    relative_test_ratio = (
        test_ratio / (val_ratio + test_ratio)
    )

    val_indices, test_indices = train_test_split(
        remaining_indices,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=out.loc[
            remaining_indices, "label"
        ],
    )

    out["split"] = ""

    out.loc[train_indices, "split"] = "train"

    out.loc[val_indices, "split"] = "val"

    out.loc[test_indices, "split"] = "test"

    print_split_summary(out)

    print("\nRastgele bolme domain ortakliklari:")
    print(domain_overlap(out))

    return out


# =====================================================
# DOMAIN SIZINTISI KONTROLU
# =====================================================

def domain_overlap(df: pd.DataFrame) -> dict:
    """Kumeler arasindaki ortak domain sayisini bulur."""

    sets = {
        s: set(
            df.loc[df["split"] == s, "domain"]
        )
        for s in ("train", "val", "test")
    }

    return {
        "train∩val": len(
            sets["train"] & sets["val"]
        ),
        "train∩test": len(
            sets["train"] & sets["test"]
        ),
        "val∩test": len(
            sets["val"] & sets["test"]
        ),
    }
