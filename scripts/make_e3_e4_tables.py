"""M-09 / M-10: E3 (rastgele vs alan adı bölmesi) ve E4 (max_len 128 vs 256) tabloları. YALNIZCA doğrulama.

Kullanım (runs/ klasörü çalışılan dizinde olmalı):
  python scripts/make_e3_e4_tables.py
Girdi : runs/teacher_domain_L256_s42, runs/teacher_random_L256_s42, runs/teacher_domain_L128_s42,
        results/tables/baseline_split_{domain,random}_val.json, results/tables/format_stats.csv
Çıktı : results/tables/e3_split_protocol.csv, results/tables/e4_maxlen.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = ["macro_f1", "phish_recall", "fpr", "pr_auc", "roc_auc"]


def load_run(path: Path) -> dict:
    r = json.loads((path / "result.json").read_text(encoding="utf-8"))
    h = r["history"]
    return {"params": r["params"], "train_minutes": r["train_minutes"],
            "best_epoch": h["best_epoch"], "epochs_run": len(h["history"]),
            **{m: round(r["val"][m], 5) for m in METRICS}}


def baseline_row(split: str, tables: Path) -> dict:
    t = json.loads((tables / f"baseline_split_{split}_val.json").read_text(encoding="utf-8"))["tfidf_lr"]
    return {m: round(t[m], 5) for m in METRICS}


def truncation_share(tables: Path, length: int) -> float:
    """PhiUSIIL (train+val) için URL'lerin `length` karakteri aşan oranı (sınıf sayısıyla ağırlıklı)."""
    fs = pd.read_csv(tables / "format_stats.csv")
    fs = fs[fs.dataset.str.startswith("PhiUSIIL")]
    return round(float((fs[f"uzunluk_gt_{length}"] * fs["n"]).sum() / fs["n"].sum()), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tables", default="results/tables")
    a = ap.parse_args()
    runs, tables = Path(a.runs), Path(a.tables)

    e3 = []
    for split, run in (("domain", "teacher_domain_L256_s42"), ("random", "teacher_random_L256_s42")):
        e3.append({"bölme": split, "model": "TeacherCNN (tohum 42)", **load_run(runs / run)})
        e3.append({"bölme": split, "model": "TF-IDF + LR", **baseline_row(split, tables)})
    pd.DataFrame(e3).to_csv(tables / "e3_split_protocol.csv", index=False)

    e4 = []
    for length, run in ((256, "teacher_domain_L256_s42"), (128, "teacher_domain_L128_s42")):
        e4.append({"max_len": length, "kesilen_url_orani": truncation_share(tables, length),
                   **load_run(runs / run)})
    pd.DataFrame(e4).to_csv(tables / "e4_maxlen.csv", index=False)

    print(pd.DataFrame(e3).to_string(index=False))
    print()
    print(pd.DataFrame(e4).to_string(index=False))


if __name__ == "__main__":
    main()
