"""O-04: TEST KÜMESİ DEĞERLENDİRMESİ — projede YALNIZCA BİR KEZ.

Bu script bilerek kilitlidir. Config'ler dondurulduktan (O-03) sonra
--i-understand-test-is-final ile çalıştırılır; sonuçlar olduğu gibi raporlanır,
test sonucuna bakıp model/ayar DEĞİŞTİRİLMEZ (şablon A6).

Kullanım:
  python scripts/evaluate_test.py --runs runs/teacher_domain_L256_s42 runs/... --i-understand-test-is-final
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.data import normalize_series  # noqa: E402
from phishlens.metrics import classification_report_dict  # noqa: E402
from phishlens.models import build_model  # noqa: E402
from phishlens.train import URLDataset, make_loader, predict_proba  # noqa: E402
from phishlens.utils import get_device, resolve_split_file  # noqa: E402
from phishlens.vocab import CharVocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split-file", default=None, help="E6 için başka veri setinin test dosyası")
    ap.add_argument("--out", default=None, help="çıktı CSV yolu (varsayılan: results/tables/test_cross.csv ya da test_final.csv)")
    ap.add_argument("--i-understand-test-is-final", action="store_true")
    a = ap.parse_args()
    if not a.i_understand_test_is_final:
        sys.exit("Test kümesi tek seferliktir. Emin olduğunuzda --i-understand-test-is-final ekleyin.")

    dev, rows = get_device(), []
    for r in map(Path, a.runs):
        res = json.loads((r / "result.json").read_text(encoding="utf-8"))
        cfg = res["config"]
        df = pd.read_parquet(a.split_file or resolve_split_file(cfg["data"]["split_file"]))
        te = df[df.split == "test"] if "split" in df else df
        te = te.assign(url=normalize_series(te.url, cfg["data"].get("normalize", "none")))
        vocab = CharVocab.load(r / "vocab.json")
        kind = "teacher" if res["model"] == "teacher" else "student"
        model = build_model(kind, vocab.size, cfg).to(dev)
        model.load_state_dict(torch.load(r / "best.pt", map_location=dev))
        loader = make_loader(URLDataset(vocab.encode_batch(te.url), te.label.tolist()), 512, False)
        y, p = predict_proba(model, loader, dev)
        m = classification_report_dict(y, p)
        rows.append({"run": res["name"], "model": res["model"], "seed": res["seed"], **{k: v for k, v in m.items() if k != "confusion"}, **m["confusion"]})
        print(f"{res['name']}: test macro_f1={m['macro_f1']:.4f}")

    tag = "test_cross" if a.split_file else "test_final"
    out = Path(a.out or f"results/tables/{tag}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Yazıldı: {out}")


if __name__ == "__main__":
    main()
