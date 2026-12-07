"""M-08: öğretmen koşularının (3 tohum) özet tablosu ve eğitim eğrisi şekli. YALNIZCA doğrulama kümesi.

Kullanım:
    python scripts/summarize_teacher.py --runs runs/teacher_domain_L256_s42 runs/teacher_domain_L256_s123 runs/teacher_domain_L256_s2026

Çıktılar:
    results/tables/teacher_domain_L256_val.csv            (tohum başına)
    results/tables/teacher_domain_L256_val_summary.json   (ortalama ± std)
    results/figures/teacher_training_curves.png           (train loss ve val macro-F1, epoch'a göre)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

METRICS = ["macro_f1", "phish_precision", "phish_recall", "fpr", "fnr", "pr_auc", "roc_auc", "accuracy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out-tables", default="results/tables")
    ap.add_argument("--out-figures", default="results/figures")
    a = ap.parse_args()

    results = [json.loads((Path(r) / "result.json").read_text(encoding="utf-8")) for r in a.runs]
    results.sort(key=lambda r: r["seed"])

    rows = []
    for r in results:
        h = r["history"]
        c = r["val"]["confusion"]
        rows.append({
            "run": r["name"], "seed": r["seed"], **{m: r["val"][m] for m in METRICS},
            "tn": c["tn"], "fp": c["fp"], "fn": c["fn"], "tp": c["tp"],
            "best_epoch": h["best_epoch"], "epochs_run": len(h["history"]),
            "params": r["params"], "train_minutes": r["train_minutes"],
        })
    df = pd.DataFrame(rows)

    out_t = Path(a.out_tables)
    out_t.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_t / "teacher_domain_L256_val.csv", index=False)

    summary = {
        "task": "M-08",
        "description": "Öğretmen (TeacherCNN), 3 tohum. YALNIZCA doğrulama kümesi.",
        "split": results[0]["config"]["data"]["split_file"],
        "max_len": results[0]["config"]["data"]["max_len"],
        "seeds": [r["seed"] for r in results],
        "params": results[0]["params"],
        "mean_std": {m: f"{df[m].mean():.4f} ± {df[m].std(ddof=1):.4f}" for m in METRICS},
        "fn_per_seed": df["fn"].tolist(),
        "fp_per_seed": df["fp"].tolist(),
        "best_epoch_per_seed": df["best_epoch"].tolist(),
        "epochs_run_per_seed": df["epochs_run"].tolist(),
    }
    (out_t / "teacher_domain_L256_val_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for r, color in zip(results, ["#1f77b4", "#d95f02", "#2ca02c"]):
        hist = pd.DataFrame(r["history"]["history"])
        lbl = f"tohum {r['seed']}"
        ax1.plot(hist["epoch"], hist["train_loss"], color=color, label=lbl)
        ax2.plot(hist["epoch"], hist["val_macro_f1"], color=color, label=lbl)
        be = r["history"]["best_epoch"]
        ax2.plot(be, r["history"]["best_val_macro_f1"], "o", color=color, markersize=7)
    ax1.set_yscale("log")
    ax1.set(xlabel="epoch", ylabel="eğitim kaybı (log)", title="Eğitim kaybı")
    ax2.set(xlabel="epoch", ylabel="val macro-F1", title="Doğrulama macro-F1 (nokta = seçilen epoch)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.tight_layout()
    out_f = Path(a.out_figures)
    out_f.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_f / "teacher_training_curves.png", dpi=150)

    print(df[["seed", "macro_f1", "fn", "fp", "best_epoch", "epochs_run"]].to_string(index=False))
    print(json.dumps(summary["mean_std"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
