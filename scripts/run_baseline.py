"""M-05: çoğunluk + TF-IDF/LR baseline'ları. Varsayılan olarak DOĞRULAMA kümesinde raporlar.
Test kümesi yalnızca O-04 günü --split test ile bir kez çalıştırılır.

Kullanım:  python scripts/run_baseline.py [--split-file data/processed/split_random.parquet] [--split val]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.baseline import majority_baseline, tfidf_logreg  # noqa: E402
from phishlens.metrics import classification_report_dict  # noqa: E402
from phishlens.utils import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    df = pd.read_parquet(a.split_file or cfg["data"]["split_file"])
    tr, ev = df[df.split == "train"], df[df.split == a.split]

    res = {"majority": classification_report_dict(ev.label, majority_baseline(tr.label, len(ev)))}
    pipe = tfidf_logreg(tr.url, tr.label, seed=cfg["seeds"][0])
    res["tfidf_lr"] = classification_report_dict(ev.label, pipe.predict_proba(ev.url)[:, 1])

    name = Path(a.split_file or cfg["data"]["split_file"]).stem
    out = Path(f"results/tables/baseline_{name}_{a.split}.json")
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    for k, v in res.items():
        print(f"{k:10s} macro_f1={v['macro_f1']:.4f}  recall={v['phish_recall']:.4f}  fpr={v['fpr']:.4f}")
    if res["tfidf_lr"]["macro_f1"] >= 0.98:
        print("\n⚠️  TAVAN UYARISI: TF-IDF+LR ≥ 0.98. E6 (veri setleri arası test) zorunlu → O-02'de konuşun.")


if __name__ == "__main__":
    main()
