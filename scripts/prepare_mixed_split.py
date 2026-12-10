"""E7 (ek analiz): PhiUSIIL + PhreshPhish-train karma eğitim bölmesi. HİÇBİR model değerlendirilmez.

PhreshPhish'in resmî *train* bölmesinden yalnızca url+etiket sütunları (HTTP aralık okuması, ~birkaç on MB) alınır.
Sızıntı önlemi (alan adı = eTLD+1):
  * PhreshPhish-train'den, PhiUSIIL'in tüm bölmelerinde (train/val/test) ve cross_test'te (PhreshPhish test) geçen
    alan adları atılır. PhiUSIIL test kümesi YALNIZCA alan adı süzmek için okunur, hiçbir şey ölçülmez.
  * Eklenen PhreshPhish satırları alan adına göre train / val'e bölünür.
Çıktı: data/processed/split_mixed.parquet (split: train/val/test; test = PhiUSIIL test, değişmez) + denetim JSON'u.

Kullanım:
  python scripts/prepare_mixed_split.py --max-extra 100000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare_cross_dataset import (HF, REPO, RELEASE, RangeFile, SOURCE_TO_PHIUSIIL,  # noqa: E402
                                   _get_json, resolve_revision, valid_web_url)
from phishlens.data import clean_dataframe, registered_domain  # noqa: E402


def fetch_train(revision):
    sha = resolve_revision(revision)
    tree = _get_json(f"{HF}/api/datasets/{REPO}/tree/{sha}/data")
    names = sorted(i["path"] for i in tree if i["type"] == "file" and i["path"].startswith("data/train-"))
    frames, fetched = [], 0
    for n in names:
        f = RangeFile(f"{HF}/datasets/{REPO}/resolve/{sha}/{n}")
        frames.append(pq.ParquetFile(f).read(columns=["url", "label"]).to_pandas())
        fetched += f.fetched
    return pd.concat(frames, ignore_index=True), sha, len(names), fetched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", type=Path, default=Path("data/processed/split_domain.parquet"))
    ap.add_argument("--cross", type=Path, default=Path("data/processed/cross_test.parquet"))
    ap.add_argument("--output", type=Path, default=Path("data/processed/split_mixed.parquet"))
    ap.add_argument("--audit", type=Path, default=Path("results/tables/mixed_split_manifest.json"))
    ap.add_argument("--max-extra", type=int, default=100000, help="eklenecek en çok PhreşPhish satırı (sınıf dengeli)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.output.exists() or a.audit.exists():
        ap.error("Çıktı zaten var; önceki veriyi koruyun.")

    prim = pd.read_parquet(a.primary)
    cross = pd.read_parquet(a.cross, columns=["url"])
    raw, sha, n_shards, fetched = fetch_train(RELEASE)
    unknown = raw["label"].dropna().loc[lambda s: ~s.isin(SOURCE_TO_PHIUSIIL)]
    if len(unknown):
        raise ValueError("Bilinmeyen etiket")
    m = raw.rename(columns={"url": "URL"}).dropna()
    m["label"] = m["label"].map(SOURCE_TO_PHIUSIIL)
    clean = clean_dataframe(m)
    clean["domain"] = clean["url"].map(registered_domain)
    clean = clean[clean["url"].map(valid_web_url) & clean["domain"].ne("")]
    forbidden = set(prim["domain"] if "domain" in prim else prim["url"].map(registered_domain)) \
        | set(cross["url"].map(registered_domain))
    forbidden |= set(prim["url"]) | set(cross["url"])
    keep = clean[~clean["domain"].isin(forbidden) & ~clean["url"].isin(forbidden)]
    # sınıf dengeli, alan adı başına en çok 20 URL (tek bir sitenin baskın olmaması için)
    rng = np.random.default_rng(a.seed)
    keep = keep.sample(frac=1, random_state=a.seed).groupby("domain").head(20)
    per = a.max_extra // 2
    keep = pd.concat([g.sample(min(len(g), per), random_state=a.seed) for _, g in keep.groupby("label")])
    doms = keep["domain"].unique()
    val_doms = set(rng.choice(doms, size=int(len(doms) * a.val_frac), replace=False))
    extra = keep[["url", "label", "domain"]].assign(split=np.where(keep["domain"].isin(val_doms), "val", "train"),
                                                    source="phreshphish_train")
    base = prim[["url", "label", "domain", "split"]].assign(source="phiusiil")
    out = pd.concat([base, extra], ignore_index=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.output, index=False)
    audit = {"revision": sha, "train_shards": n_shards, "bytes_fetched": fetched, "raw_rows": len(raw),
             "clean_rows": len(clean), "removed_domain_or_url_overlap": int(len(clean) - len(clean[~clean["domain"].isin(forbidden) & ~clean["url"].isin(forbidden)])),
             "extra_rows": len(extra), "extra_by_split": extra["split"].value_counts().to_dict(),
             "extra_by_label": {str(k): int(v) for k, v in extra["label"].value_counts().items()},
             "final_by_split_source": {f"{k[0]}/{k[1]}": int(v) for k, v in out.groupby(["split", "source"]).size().items()},
             "note": "PhiUSIIL test satırları değişmedi; yalnızca alan adı süzmek için okundu."}
    a.audit.parent.mkdir(parents=True, exist_ok=True)
    a.audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
