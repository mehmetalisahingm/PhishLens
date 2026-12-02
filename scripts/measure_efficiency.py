"""U-11 / E5: eğitilmiş modellerin parametre, boyut ve CPU gecikmesi tablosu.
Hepsi AYNI makinede çalıştırılmalı (Colab CPU ya da kendi bilgisayarınız; raporda yazın).

Kullanım:  python scripts/measure_efficiency.py --runs runs/teacher_domain_L256_s42 runs/distilled_...
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.efficiency import efficiency_report  # noqa: E402
from phishlens.models import build_model  # noqa: E402
from phishlens.vocab import CharVocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    rows = []
    for r in map(Path, a.runs):
        res = json.loads((r / "result.json").read_text())
        vocab = CharVocab.load(r / "vocab.json")
        kind = "teacher" if res["model"] == "teacher" else "student"
        model = build_model(kind, vocab.size, res["config"])
        model.load_state_dict(torch.load(r / "best.pt", map_location="cpu"))
        e = res["config"]["efficiency"]
        rows.append({"run": res["name"], **efficiency_report(model, max_len=vocab.max_len, vocab_size=vocab.size,
                                                           warmup=e["warmup"], repeats=e["repeats"])})
    df = pd.DataFrame(rows)
    df["cpu"] = platform.processor() or platform.machine()
    df.to_csv("results/tables/efficiency.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
