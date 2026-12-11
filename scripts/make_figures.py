"""M-12: şekil scripti. Varsayılan YALNIZCA doğrulama; test için kilit bayrağı gerekir.

  # öğrenme eğrileri (result.json'lardan; tahmin gerekmez)
  python scripts/make_figures.py curves --runs runs/a runs/b --out results/figures/curves.png
  # karmaşıklık matrisi + PR eğrisi (best.pt ile tahmin)
  python scripts/make_figures.py eval --runs runs/a runs/b --split val --out-prefix results/figures/val_x
  python scripts/make_figures.py eval --runs ... --split test --i-understand-test-is-final   # yalnız O-04 sonrası
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.data import normalize_series  # noqa: E402
from phishlens.metrics import classification_report_dict  # noqa: E402
from phishlens.models import build_model  # noqa: E402
from phishlens.train import URLDataset, make_loader, predict_proba  # noqa: E402
from phishlens.utils import get_device, resolve_split_file  # noqa: E402
from phishlens.vocab import CharVocab  # noqa: E402


def load_result(run: Path) -> dict:
    return json.loads((run / "result.json").read_text(encoding="utf-8"))


def plot_curves(runs, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for run in runs:
        r = load_result(run)
        h = pd.DataFrame(r["history"]["history"])
        line, = a1.plot(h["epoch"], h["train_loss"], label=r["name"])
        a2.plot(h["epoch"], h["val_macro_f1"], color=line.get_color(), label=r["name"])
        a2.plot(r["history"]["best_epoch"], r["history"]["best_val_macro_f1"], "o", color=line.get_color())
    a1.set_yscale("log")
    a1.set(xlabel="epoch", ylabel="eğitim kaybı (log)", title="Eğitim kaybı")
    a2.set(xlabel="epoch", ylabel="val macro-F1", title="Doğrulama macro-F1 (nokta = seçilen epoch)")
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("yazıldı:", out)


def predict_run(run: Path, split: str, split_file, dev):
    res = load_result(run)
    cfg = res["config"]
    df = pd.read_parquet(split_file or resolve_split_file(cfg["data"]["split_file"]))
    ev = df[df.split == split] if "split" in df else df
    ev = ev.assign(url=normalize_series(ev.url, cfg["data"].get("normalize", "none")))
    vocab = CharVocab.load(run / "vocab.json")
    model = build_model("teacher" if res["model"] == "teacher" else "student", vocab.size, cfg).to(dev)
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    loader = make_loader(URLDataset(vocab.encode_batch(ev.url), ev.label.tolist()), 512, False)
    return res["name"], *predict_proba(model, loader, dev)


def plot_confusion(ax, m, title):
    c = m["confusion"]
    cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["meşru", "kimlik avı"], yticklabels=["meşru", "kimlik avı"],
           xlabel="tahmin", ylabel="gerçek", title=title)


def eval_figures(runs, split, split_file, prefix):
    dev = get_device()
    preds = [predict_run(r, split, split_file, dev) for r in runs]
    fig, axes = plt.subplots(1, len(preds), figsize=(3.6 * len(preds), 3.4), squeeze=False)
    for ax, (name, y, p) in zip(axes[0], preds):
        plot_confusion(ax, classification_report_dict(y, p), name.replace("_domain_L256", ""))
    fig.tight_layout()
    fig.savefig(f"{prefix}_confusion.png", dpi=150)
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, y, p in preds:
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, label=name.replace("_domain_L256", ""))
    ax.set(xlabel="recall", ylabel="precision", title=f"PR eğrisi ({split})")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{prefix}_pr.png", dpi=150)
    print("yazıldı:", f"{prefix}_confusion.png", f"{prefix}_pr.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["curves", "eval"])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results/figures/curves.png")
    ap.add_argument("--out-prefix", default=None, help="varsayılan: results/figures/{split}")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--i-understand-test-is-final", action="store_true")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    if a.cmd == "curves":
        plot_curves(runs, a.out)
    else:
        if a.split == "test" and not a.i_understand_test_is_final:
            sys.exit("Test kümesi tek seferliktir (O-04). Önce --split val ile deneyin.")
        eval_figures(runs, a.split, a.split_file, a.out_prefix or f"results/figures/{a.split}")


if __name__ == "__main__":
    main()
