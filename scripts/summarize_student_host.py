"""U-15: norm-host öğrenci koşularının (3 tohum) doğrulama özeti + host TF-IDF+LR ile karşılaştırma. YALNIZCA doğrulama.

Kullanım:
  python scripts/summarize_student_host.py --runs runs/student_domain_L256_s42_norm-host runs/student_domain_L256_s123_norm-host runs/student_domain_L256_s2026_norm-host
Çıktı:
  results/tables/student_domain_L256_norm-host_val.csv          (tohum başına + baseline satırı)
  results/tables/student_domain_L256_norm-host_val_summary.json (ortalama ± std)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = ["macro_f1", "phish_precision", "phish_recall", "fpr", "fnr", "pr_auc", "roc_auc", "accuracy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baseline", default="results/tables/baseline_split_domain_norm-host_val.json")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()

    results = sorted((json.loads((Path(r) / "result.json").read_text(encoding="utf-8")) for r in a.runs),
                     key=lambda r: r["seed"])
    rows = []
    for r in results:
        c = r["val"]["confusion"]
        rows.append({"model": r["name"], "seed": r["seed"], **{m: r["val"][m] for m in METRICS},
                     **{k: c[k] for k in ("tn", "fp", "fn", "tp")},
                     "best_epoch": r["history"]["best_epoch"], "params": r["params"],
                     "train_minutes": r["train_minutes"]})
    df = pd.DataFrame(rows)

    b = json.loads(Path(a.baseline).read_text(encoding="utf-8"))["tfidf_lr"]
    brow = {"model": "tfidf_lr_norm-host", "seed": "", **{m: b[m] for m in METRICS},
            **{k: b["confusion"][k] for k in ("tn", "fp", "fn", "tp")}}
    out = Path(a.out)
    pd.concat([df, pd.DataFrame([brow])], ignore_index=True).to_csv(
        out / "student_domain_L256_norm-host_val.csv", index=False)

    summary = {"description": "StudentCNN (norm-host, 3 tohum) ve host TF-IDF+LR. YALNIZCA doğrulama.",
               "seeds": df["seed"].tolist(), "params": int(df["params"].iloc[0]),
               "mean_std": {m: f"{df[m].mean():.4f} ± {df[m].std(ddof=1):.4f}" for m in METRICS},
               "baseline_tfidf_lr": {m: round(b[m], 4) for m in METRICS},
               "baseline_confusion": b["confusion"],
               "not": "macro-F1 eşitliği (0.829) tesadüf: hata matrisleri farklı, bkz. csv"}
    (out / "student_domain_L256_norm-host_val_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.concat([df, pd.DataFrame([brow])])[["model", "macro_f1", "fp", "fn", "roc_auc", "pr_auc"]].to_string(index=False))
    print(json.dumps(summary["mean_std"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
