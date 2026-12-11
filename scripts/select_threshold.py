"""Eşik seçimi: en az `--recall-floor` recall koşulunda en düşük FPR'yi veren eşik. YALNIZCA doğrulama kümesinde aranır.

Eşik yalnızca val skorlarından seçilir; arama test/dış kümede ASLA yapılmaz. `--cross-file` verilirse seçilen
SABİT eşik dış kümeye yalnızca uygulanıp raporlanır (kilit bayrağı gerekir, eşik değişmez).

Girdiler (açıkça):
  --runs        best.pt + vocab.json + result.json içeren koşu klasörleri (CNN)
  --tfidf       verilirse TF-IDF + LR'yi YENİDEN kurar: TF-IDF ön işleme ve sınıflandırıcı TRAIN'de fit edilir,
                yalnızca C ∈ {0.1, 1, 10} val'de seçilir (dakikalar sürer; skor artefaktı kaydedilmediği için
                başka yol yok)
  --normalize   --tfidf için URL normalizasyonu (CNN koşularında result.json'daki ayar kullanılır)
  --split-file  val bölmesi (varsayılan: koşunun config'indeki dosya)

Örnek:
  python scripts/select_threshold.py --runs runs/student_domain_L256_s42_norm-host runs/student_domain_L256_s123_norm-host \\
      runs/student_domain_L256_s2026_norm-host --tfidf --normalize host --split-file data/processed/split_domain.parquet
  # dış kümeye sabit eşikle raporlama (isteğe bağlı):
  ... --cross-file data/processed/cross_test.parquet --i-understand-test-is-final
Çıktı: results/tables/threshold_val.csv (varsayılan)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from make_figures import predict_run  # noqa: E402
from phishlens.baseline import tfidf_logreg  # noqa: E402
from phishlens.data import NORMALIZE_LEVELS, normalize_series  # noqa: E402
from phishlens.metrics import classification_report_dict  # noqa: E402
from phishlens.utils import get_device  # noqa: E402

KEYS = ["macro_f1", "phish_recall", "fpr", "phish_precision", "pr_auc", "roc_auc"]


def pick_threshold(y, p, recall_floor: float) -> float:
    """tpr >= recall_floor olan en düşük FPR'li nokta; eşitlikte en yüksek eşik (>= kuralıyla uyumlu)."""
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    ok = np.where(tpr >= recall_floor)[0]
    if not len(ok):
        raise ValueError("Bu recall koşulu val skorlarıyla sağlanamıyor.")
    t = float(thr[ok[np.argmin(fpr[ok])]])
    return t if np.isfinite(t) else 1.0


def check_val_source(path, cross_file=None) -> Path:
    """Eşik seçmeden önce çözülmüş val kaynağını doğrular; make_figures.predict_run split sütunu yoksa
    TÜM dosyayı kullandığı için burada sert hata verilir."""
    path = Path(path).resolve()
    if cross_file and path == Path(cross_file).resolve():
        raise SystemExit(f"Val kaynağı ile --cross-file aynı dosyaya çözülüyor: {path}")
    if "split" not in pq.read_schema(path).names:
        raise SystemExit(f"Val kaynağında 'split' sütunu yok (tüm dosya val sayılırdı): {path}")
    df = pd.read_parquet(path, columns=["split", "label"])
    val = df[df["split"] == "val"]
    if val.empty:
        raise SystemExit(f"Val kaynağında 'val' satırı yok: {path}")
    if set(val["label"].unique()) != {0, 1}:
        raise SystemExit(f"Val kaynağında iki etiket (0 ve 1) birlikte yok: {path}")
    return path


def report(label, name, seed, norm, y_val, p_val, t, recall_floor, cross=None):
    row = {"model": label, "run": name, "seed": seed, "normalize": norm, "recall_floor": recall_floor,
           "threshold": t,
           **{f"val_{k}": v for k, v in classification_report_dict(y_val, p_val, t).items() if k in KEYS},
           **{f"val05_{k}": v for k, v in classification_report_dict(y_val, p_val, 0.5).items() if k in ("phish_recall", "fpr")}}
    if cross is not None:
        y, p = cross
        row.update({f"cross_{k}": v for k, v in classification_report_dict(y, p, t).items() if k in KEYS})
        row.update({f"cross05_{k}": v for k, v in classification_report_dict(y, p, 0.5).items() if k in ("phish_recall", "fpr", "macro_f1")})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--tfidf", action="store_true")
    ap.add_argument("--normalize", default="none", choices=NORMALIZE_LEVELS)
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--recall-floor", type=float, default=0.90)
    ap.add_argument("--cross-file", default=None)
    ap.add_argument("--out", default="results/tables/threshold_val.csv")
    ap.add_argument("--i-understand-test-is-final", action="store_true")
    a = ap.parse_args()
    if a.cross_file and not a.i_understand_test_is_final:
        sys.exit("Dış kümeye uygulama için --i-understand-test-is-final gerekir (eşik yine de val'dedir).")

    dev, rows = get_device(), []
    for r in map(Path, a.runs):
        cfg = json.loads((r / "result.json").read_text(encoding="utf-8"))
        val_src = check_val_source(a.split_file or cfg["config"]["data"]["split_file"], a.cross_file)
        name, y, p = predict_run(r, "val", str(val_src), dev)
        cross = None
        if a.cross_file:
            _, yc, pc = predict_run(r, "test", a.cross_file, dev)
            cross = (yc, pc)
        t = pick_threshold(y, p, a.recall_floor)
        rows.append(report(cfg["model"], name, cfg["seed"], cfg["config"]["data"].get("normalize", "none"),
                           y, p, t, a.recall_floor, cross))

    if a.tfidf:
        split_file = check_val_source(a.split_file or "data/processed/split_domain.parquet", a.cross_file)
        df = pd.read_parquet(split_file)
        df["url"] = normalize_series(df["url"], a.normalize)
        tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
        pipe = tfidf_logreg(tr.url, tr.label, val_urls=va.url, y_val=va.label)
        p = pipe.predict_proba(va.url)[:, 1]
        cross = None
        if a.cross_file:
            c = pd.read_parquet(a.cross_file)
            cross = (c.label.to_numpy(), pipe.predict_proba(normalize_series(c["url"], a.normalize))[:, 1])
        t = pick_threshold(va.label.to_numpy(), p, a.recall_floor)
        rows.append(report("tfidf_lr", f"tfidf_lr_norm-{a.normalize}", "", a.normalize,
                           va.label.to_numpy(), p, t, a.recall_floor, cross))

    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.round(4).to_string(index=False))
    print("yazıldı:", a.out)


if __name__ == "__main__":
    main()
