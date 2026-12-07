
"""M-05: Majority ve TF-IDF + Logistic Regression."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from phishlens.baseline import (
    majority_baseline,
    tfidf_logreg,
)

from phishlens.data import NORMALIZE_LEVELS, normalize_series
from phishlens.metrics import classification_report_dict
from phishlens.utils import load_config


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--config",
        default="configs/default.yaml"
    )

    ap.add_argument(
        "--split-file",
        default=None
    )

    ap.add_argument(
        "--split",
        default="val",
        choices=["val", "test"]
    )

    ap.add_argument(
        "--normalize",
        default="none",
        choices=NORMALIZE_LEVELS,
        help="URL kisa yol azaltma: none | basic | host"
    )

    ap.add_argument(
        "--cross-file",
        default=None,
        help="E6: bagimsiz veri seti (ornek: data/processed/cross_test.parquet)"
    )

    a = ap.parse_args()

    cfg = load_config(a.config)

    split_file = (
        a.split_file or cfg["data"]["split_file"]
    )

    df = pd.read_parquet(split_file)
    df["url"] = normalize_series(df["url"], a.normalize)

    # Veri kumelerini ayir
    tr = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    ev = df[df["split"] == a.split]

    print("Egitim kayit sayisi:", len(tr))
    print("Dogrulama kayit sayisi:", len(val))
    print("Degerlendirme kayit sayisi:", len(ev))

    # Majority Baseline
    print("\nMajority Baseline hesaplaniyor...")

    res = {
        "majority": classification_report_dict(
            ev.label,
            majority_baseline(tr.label, len(ev))
        )
    }

    # TF-IDF + Logistic Regression
    print("\nTF-IDF + Logistic Regression basliyor...")

    pipe = tfidf_logreg(
        tr.url,
        tr.label,
        seed=cfg["seeds"][0],
        val_urls=val.url,
        y_val=val.label
    )

    # Model olasiliklarini hesapla
    probabilities = pipe.predict_proba(ev.url)[:, 1]

    res["tfidf_lr"] = classification_report_dict(
        ev.label,
        probabilities
    )

    # E6: bagimsiz veri setinde degerlendirme (model secimi yalniz val ile yapildi)
    if a.cross_file:
        cross = pd.read_parquet(a.cross_file)
        cross["url"] = normalize_series(cross["url"], a.normalize)
        res["cross"] = {
            "file": Path(a.cross_file).name,
            "n": len(cross),
            "majority": classification_report_dict(
                cross.label,
                majority_baseline(tr.label, len(cross))
            ),
            "tfidf_lr": classification_report_dict(
                cross.label,
                pipe.predict_proba(cross.url)[:, 1]
            ),
        }

    # Secilen hiperparametreleri kaydet
    res["tfidf_lr"]["best_c"] = float(
        pipe.named_steps["logreg"].C
    )

    res["tfidf_lr"]["validation_scores"] = {
        str(k): float(v)
        for k, v in pipe.validation_scores_.items()
    }

    # Sonuclari kaydet
    name = Path(split_file).stem
    tag = "" if a.normalize == "none" else f"_norm-{a.normalize}"

    out = Path(
        f"results/tables/baseline_{name}{tag}_{a.split}.json"
    )

    out.parent.mkdir(parents=True, exist_ok=True)

    out.write_text(
        json.dumps(res, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Sonuclari terminalde goster
    print("\n" + "=" * 55)
    print("MODEL SONUCLARI")
    print("=" * 55)

    for k, v in res.items():

        if k == "cross":
            continue

        print(f"\nModel: {k}")
        print(f"Accuracy:    {v['accuracy']:.4f}")
        print(f"Macro F1:    {v['macro_f1']:.4f}")
        print(f"Precision:   {v['phish_precision']:.4f}")
        print(f"Recall:      {v['phish_recall']:.4f}")
        print(f"Phishing F1: {v['phish_f1']:.4f}")
        print(f"ROC AUC:     {v['roc_auc']:.4f}")
        print(f"PR AUC:      {v['pr_auc']:.4f}")
        print(f"FPR:         {v['fpr']:.4f}")
        print(f"FNR:         {v['fnr']:.4f}")
        print(f"Confusion:   {v['confusion']}")

    if (
        a.split == "val"
        and name == "split_domain"
        and res["tfidf_lr"]["macro_f1"] >= 0.98
    ):
        print("\nTAVAN UYARISI!")
        print("TF-IDF + LR Macro F1 >= 0.98")
        print("E6: Veri setleri arasi deney zorunlu.")

    print("\nSonuclar kaydedildi:", out)


if __name__ == "__main__":
    main()
