"""Temizlik + iki bölme dosyası üretir (M-04 bu scripti çalıştırıp çıktıyı rapora koyar).

Kullanım:  python scripts/make_splits.py [--config configs/default.yaml]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.data import clean_dataframe, domain_overlap, group_split, random_split, registered_domain  # noqa: E402
from phishlens.utils import load_config  # noqa: E402


def summary(df: pd.DataFrame, name: str) -> pd.DataFrame:
    t = df.groupby("split").agg(n=("label", "size"), phish_rate=("label", "mean"),
                                domains=("domain", "nunique")).reindex(["train", "val", "test"])
    print(f"\n== {name} ==\n{t}\nortak domain: {domain_overlap(df)}")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    out = Path(cfg["data"]["processed_dir"]); out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(cfg["data"]["raw_csv"])
    print(f"Ham satır: {len(raw)}")
    df = clean_dataframe(raw)
    df["domain"] = df["url"].map(registered_domain)
    df.to_parquet(out / "clean.parquet", index=False)

    ratios, seed = tuple(cfg["data"]["split_ratios"]), cfg["seeds"][0]
    g = group_split(df[["url", "label"]], ratios, seed)
    r = random_split(df[["url", "label"]], ratios, seed)
    r["domain"] = r["url"].map(registered_domain)
    g.to_parquet(out / "split_domain.parquet", index=False)
    r.to_parquet(out / "split_random.parquet", index=False)

    tables = Path("results/tables"); tables.mkdir(parents=True, exist_ok=True)
    summary(g, "domain (ana)").to_csv(tables / "split_domain_summary.csv")
    summary(r, "random (E3)").to_csv(tables / "split_random_summary.csv")


if __name__ == "__main__":
    main()
