"""E6 / E4: URL biçim istatistikleri (kısa yol kaynağı) ve kesilme oranları.

PhiUSIIL için YALNIZCA train+val satırları kullanılır (test kümesine bakılmaz).
PhreshPhish (cross_test) tamamen dış kümedir.

Kullanım:
  python scripts/format_stats.py --primary data/processed/split_domain.parquet --cross data/processed/cross_test.parquet
Çıktı: results/tables/format_stats.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

LABELS = {0: "meşru", 1: "kimlik avı"}
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")


def has_path(url: str) -> bool:
    rest = SCHEME.sub("", url).split("/", 1)
    return len(rest) > 1 and rest[1].strip("/") != ""


def stats(df: pd.DataFrame, dataset: str) -> list[dict]:
    rows = []
    for label, name in LABELS.items():
        u = df.loc[df.label == label, "url"]
        n = len(u)
        rows.append({
            "dataset": dataset, "sınıf": name, "n": n,
            "yolu_olan": round(u.map(has_path).mean(), 4),
            "https": round(u.str.startswith("https://").mean(), 4),
            "http": round(u.str.startswith("http://").mean(), 4),
            "www": round(u.str.contains(r"^(?:[A-Za-z][A-Za-z0-9+.\-]*://)?www\.").mean(), 4),
            "sonda_slash": round(u.str.endswith("/").mean(), 4),
            "uzunluk_medyan": float(u.str.len().median()),
            "uzunluk_gt_128": round((u.str.len() > 128).mean(), 4),
            "uzunluk_gt_256": round((u.str.len() > 256).mean(), 4),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", default="data/processed/split_domain.parquet")
    ap.add_argument("--cross", default="data/processed/cross_test.parquet")
    ap.add_argument("--out", default="results/tables/format_stats.csv")
    a = ap.parse_args()

    primary = pd.read_parquet(a.primary, columns=["url", "label", "split"])
    primary = primary[primary.split.isin(["train", "val"])]
    cross = pd.read_parquet(a.cross, columns=["url", "label"])

    df = pd.DataFrame(stats(primary, "PhiUSIIL (train+val)") + stats(cross, "PhreshPhish (cross_test)"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
