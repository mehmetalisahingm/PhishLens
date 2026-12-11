"""Tarayıcı demosu için modeli JSON'a aktarır (demo/models/*.json). Eğitim/değerlendirme yapmaz.

BatchNorm (eval) önceden evrişim ağırlığına katlanır; ağırlıklar [çıkış][çekirdek][kanal] sırasına çevrilir.
Kullanım:
  python scripts/export_web_model.py --run runs/distilled_mixed_... --out demo/models/small.json --label "Küçük model (öğrenci)" --meta '{"phresh_f1": 0.8896}'
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.models import build_model  # noqa: E402
from phishlens.vocab import CharVocab  # noqa: E402


def flat(t, nd=5):
    return [round(float(x), nd) for x in t.reshape(-1).tolist()]


def conv_entry(w, b):
    out_c, in_c, k = w.shape
    return {"outC": out_c, "inC": in_c, "k": k, "w": flat(w.permute(0, 2, 1)), "b": flat(b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default=None, help="verilirse çıktı file:// ile de açılan bir .js dosyasıdır (PL_MODELS[key])")
    ap.add_argument("--label", default="")
    ap.add_argument("--meta", default="{}")
    a = ap.parse_args()
    run = Path(a.run)
    res = json.loads((run / "result.json").read_text(encoding="utf-8"))
    cfg, kind = res["config"], ("teacher" if res["model"] == "teacher" else "student")
    vocab = CharVocab.load(run / "vocab.json")
    model = build_model(kind, vocab.size, cfg)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model.eval()
    sd = {k: v.detach() for k, v in model.state_dict().items()}
    out = {"kind": kind, "arch": "parallel" if kind == "teacher" else "stack", "maxLen": vocab.max_len,
           "vocab": vocab.char2id, "normalize": cfg["data"].get("normalize", "none"),
           "embed": {"n": vocab.size, "d": sd["embedding.weight"].shape[1], "w": flat(sd["embedding.weight"])}}
    if kind == "teacher":
        convs = []
        for i in range(len(cfg["teacher"]["kernel_sizes"])):
            w, b = sd[f"convs.{i}.weight"], sd[f"convs.{i}.bias"]
            g, be = sd[f"norms.{i}.weight"], sd[f"norms.{i}.bias"]
            mu, var = sd[f"norms.{i}.running_mean"], sd[f"norms.{i}.running_var"]
            s = g / torch.sqrt(var + 1e-5)
            convs.append(conv_entry(w * s[:, None, None], (b - mu) * s + be))
        out["convs"] = convs
    else:
        out["convs"] = [conv_entry(sd["conv1.weight"], sd["conv1.bias"]), conv_entry(sd["conv2.weight"], sd["conv2.bias"])]
    for name in ("fc1", "fc2"):
        w = sd[f"{name}.weight"]
        out[name] = {"in": w.shape[1], "out": w.shape[0], "w": flat(w), "b": flat(sd[f"{name}.bias"])}
    out["meta"] = {"label": a.label, "run": res["name"], "params": res["params"], **json.loads(a.meta)}
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    if a.key:
        body = f"window.PL_MODELS=window.PL_MODELS||{{}};window.PL_MODELS[{json.dumps(a.key)}]={body};"
    p.write_text(body, encoding="utf-8")
    print(p, round(p.stat().st_size / 1024), "KB")


if __name__ == "__main__":
    main()
