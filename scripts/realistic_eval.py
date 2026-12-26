"""Gerçekçi işletme noktaları: hedef yanlış alarm oranında (FPR) eşik seç, dış kümede recall ve gerçek orandaki precision ver.

Eşik YALNIZCA doğrulama kümesinde seçilir (karma bölmenin PhreshPhish-train kökenli val satırları; dış küme
dağılımına en yakın val). Seçilen SABİT eşik dış kümeye (PhreshPhish test) yalnızca uygulanır, arama orada yapılmaz.

Precision, phishing oranı (prevalans) π için, recall ve FPR'den hesaplanır:
    precision(π) = recall·π / (recall·π + FPR·(1-π))
Böylece "1000 URL'den 1'i phishing" gibi gerçek trafik oranlarında, uyarıların kaçta kaçının doğru olduğu görülür.

Örnek:
  python scripts/realistic_eval.py --runs runs/student_mixed300k_L256_s42 runs/teacher_mixed300k_L256_s42 \\
      --split-file C:/.../data/processed/split_mixed300k.parquet --cross-file C:/.../data/processed/cross_test.parquet \\
      --i-understand-test-is-final
Çıktı: results/tables/realistic_operating_points.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from make_figures import predict_run  # noqa: E402
from phishlens.utils import get_device  # noqa: E402

FPR_TARGETS = [0.05, 0.02, 0.01, 0.005, 0.001]
PREVALENCES = [0.5, 0.1, 0.01, 0.001]


def threshold_for_fpr(y, p, target):
    """FPR <= target koşulunda en yüksek recall'lı eşik (eşitlikte en yüksek eşik)."""
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    ok = np.where(fpr <= target)[0]
    best = ok[np.argmax(tpr[ok])]
    # aynı tpr'yi veren noktalar arasında en yüksek eşiği al (en az yanlış alarm)
    same = ok[tpr[ok] == tpr[best]]
    t = float(thr[same[0]])
    # hiçbir pozitif tahmin FPR hedefini sağlamıyorsa roc_curve +inf verir: 1.0'a çevirmek, tam 1.0 olasılıklı
    # örnekleri (float32 softmax) pozitif sayar. Olasılık aralığının hemen üstünü kullan (hepsini reddet).
    return t if np.isfinite(t) else float(np.nextafter(1.0, 2.0))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def precision_at(recall, fpr, prev):
    tp, fp = recall * prev, fpr * (1 - prev)
    return tp / (tp + fp) if tp + fp > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split-file", required=True, help="val satırları + 'source' sütunu olan karma bölme")
    ap.add_argument("--cross-file", required=True)
    ap.add_argument("--val-source", default="phreshphish_train", help="eşik seçilecek val kaynağı ('' = tüm val)")
    ap.add_argument("--out", default="results/tables/realistic_operating_points.csv")
    ap.add_argument("--i-understand-test-is-final", action="store_true")
    a = ap.parse_args()
    if not a.i_understand_test_is_final:
        sys.exit("Dış kümeye uygulama için --i-understand-test-is-final gerekir (eşik yine de val'dedir).")

    df = pd.read_parquet(a.split_file)
    val = df[df["split"] == "val"]
    mask = (val["source"] == a.val_source).to_numpy() if a.val_source else np.ones(len(val), bool)
    if not mask.any():
        sys.exit(f"Val'de '{a.val_source}' kaynağı yok.")

    dev, rows = get_device(), []
    for r in map(Path, a.runs):
        name, yv, pv = predict_run(r, "val", a.split_file, dev)
        yv, pv = np.asarray(yv)[mask], np.asarray(pv)[mask]
        _, yc, pc = predict_run(r, "test", a.cross_file, dev)
        yc, pc = np.asarray(yc), np.asarray(pc)
        npos, nneg = int((yc == 1).sum()), int((yc == 0).sum())
        for tgt in FPR_TARGETS:
            t = np.float64(threshold_for_fpr(yv, pv, tgt))   # float64: float32 olasılıklarla karşılaştırınca yuvarlanmasın
            pred = pc >= t
            tp, fp = int((pred & (yc == 1)).sum()), int((pred & (yc == 0)).sum())
            rec, fpr = tp / npos, fp / nneg
            row = {"run": name, "target_fpr": tgt, "threshold": t,
                   "val_fpr": float((pv[yv == 0] >= t).mean()), "val_recall": float((pv[yv == 1] >= t).mean()),
                   "cross_fpr": fpr, "cross_fpr_lo": wilson(fp, nneg)[0], "cross_fpr_hi": wilson(fp, nneg)[1],
                   "cross_recall": rec, "cross_recall_lo": wilson(tp, npos)[0], "cross_recall_hi": wilson(tp, npos)[1]}
            for pi in PREVALENCES:
                row[f"precision_at_{pi:g}"] = precision_at(rec, fpr, pi)
            rows.append(row)

    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.drop(columns=["threshold", "cross_fpr_lo", "cross_fpr_hi", "cross_recall_lo", "cross_recall_hi"]).round(4).to_string(index=False))
    print("yazıldı:", a.out)


if __name__ == "__main__":
    main()
