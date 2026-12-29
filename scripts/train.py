"""Öğretmen / öğrenci / damıtılmış öğrenci eğitimi. Test kümesine dokunmaz.

Örnekler:
  python scripts/train.py --model teacher --seed 42
  python scripts/train.py --model student --seed 42                              # damıtmasız (α = 0)
  python scripts/train.py --model student --distill runs/teacher_s42/best.pt --T 4 --alpha 0.5 --seed 42
  python scripts/train.py --model student --distill runs/teacher_s42/best.pt runs/teacher_s123/best.pt --T 1   # çok öğretmenli
  python scripts/train.py --model teacher_gru --seed 42                          # farklı yapıda öğretmen (teacher_transformer da var)
  python scripts/train.py --model teacher --split-file data/processed/split_random.parquet   # E3
  python scripts/train.py --model teacher --max-len 128                                       # E4

Çıktı: runs/<ad>/ altında best.pt, vocab.json, result.json (config + val metrikleri + süre)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.data import NORMALIZE_LEVELS, normalize_series  # noqa: E402
from phishlens.distill import EnsembleTeacher, make_distill_loss  # noqa: E402
from phishlens.metrics import classification_report_dict  # noqa: E402
from phishlens.models import TEACHER_KINDS, build_model, model_kind  # noqa: E402
from phishlens.train import URLDataset, make_loader, predict_proba, train_model  # noqa: E402
from phishlens.utils import count_parameters, get_device, load_config, set_seed  # noqa: E402
from phishlens.vocab import CharVocab  # noqa: E402


def teacher_kind(ckpt: str) -> str:
    """Öğretmenin yapısını yanındaki result.json'dan okur; dosya yoksa CNN öğretmen sayılır."""
    res = Path(ckpt).parent / "result.json"
    if not res.exists():
        return "teacher"
    kind = model_kind(json.loads(res.read_text(errors="replace"))["model"])
    if kind not in TEACHER_KINDS:
        raise SystemExit(f"--distill: bu koşu bir öğretmen değil: {ckpt}")
    return kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", choices=[*TEACHER_KINDS, "student"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--distill", nargs="+", default=None,
                    help="öğretmen checkpoint klasörü/best.pt; birden fazla verilirse olasılıklarının ortalamasından damıtılır")
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--neg-weight", type=float, default=None,
                    help="meşru (0) sınıfın kayıp ağırlığı; yanlış alarmı doğrudan cezalandırır (damıtmayla birlikte kullanılmaz)")
    ap.add_argument("--normalize", choices=NORMALIZE_LEVELS, default=None,
                    help="URL kısa yol azaltma: none | basic (şema, www., sondaki /) | host (yalnızca alan adı)")
    a = ap.parse_args()
    if a.distill and len({Path(p).resolve() for p in a.distill}) != len(a.distill):
        ap.error("--distill: aynı öğretmen birden fazla kez verildi")

    tkinds = [teacher_kind(p) for p in a.distill or []]

    cfg = load_config(a.config)
    if a.normalize: cfg["data"]["normalize"] = a.normalize
    norm = cfg["data"].get("normalize", "none")
    if a.max_len: cfg["data"]["max_len"] = a.max_len
    if a.split_file: cfg["data"]["split_file"] = a.split_file
    if a.T is not None: cfg["distill"]["temperature"] = a.T
    if a.alpha is not None: cfg["distill"]["alpha"] = a.alpha
    if a.neg_weight is not None: cfg["train"]["neg_weight"] = a.neg_weight   # result.json'a yazılsın
    set_seed(a.seed)
    dev = get_device()

    split_tag = Path(cfg["data"]["split_file"]).stem.replace("split_", "")
    kind = "distilled" if a.distill else a.model
    name = a.name or f"{kind}_{split_tag}_L{cfg['data']['max_len']}_s{a.seed}"
    if a.distill and not a.name: name += f"_T{cfg['distill']['temperature']:g}_a{cfg['distill']['alpha']:g}"
    if a.distill and len(a.distill) > 1 and not a.name: name += f"_t{len(a.distill)}"
    if set(tkinds) - {"teacher"} and not a.name: name += "-" + "-".join(sorted(TEACHER_KINDS[k] for k in tkinds))
    if norm != "none" and not a.name: name += f"_norm-{norm}"
    if a.neg_weight is not None and not a.name: name += f"_nw{a.neg_weight:g}"
    run = Path("runs") / name; run.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cfg["data"]["split_file"])
    df["url"] = normalize_series(df.url, norm)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    vocab = CharVocab(cfg["data"]["max_len"]).fit(tr.url)      # yalnızca eğitimden!
    vocab.save(run / "vocab.json")
    bs, nw = cfg["train"]["batch_size"], cfg["train"]["num_workers"]
    tl = make_loader(URLDataset(vocab.encode_batch(tr.url), tr.label.tolist()), bs, True, a.seed, nw)
    vl = make_loader(URLDataset(vocab.encode_batch(va.url), va.label.tolist()), bs * 2, False, a.seed, nw)

    model = build_model(a.model, vocab.size, cfg).to(dev)
    teacher, loss_fn = None, None
    if a.distill:
        cfg["distill"]["teachers"] = [Path(p).as_posix() for p in a.distill]   # result.json'a yazılsın
        teachers = []
        for ckpt, tkind in zip(a.distill, tkinds):
            tvocab = CharVocab.load(Path(ckpt).parent / "vocab.json")
            assert tvocab.char2id == vocab.char2id, f"Öğretmen ve öğrenci aynı bölme/sözlüğü kullanmalı: {ckpt}"
            t = build_model(tkind, vocab.size, cfg).to(dev)
            t.load_state_dict(torch.load(ckpt, map_location=dev))
            teachers.append(t)
        teacher = teachers[0] if len(teachers) == 1 else EnsembleTeacher(teachers, cfg["distill"]["temperature"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        loss_fn = make_distill_loss(cfg["distill"]["temperature"], cfg["distill"]["alpha"])

    if a.neg_weight is not None:
        assert not a.distill, "--neg-weight damıtmayla birlikte kullanılmaz"
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([a.neg_weight, 1.0], device=dev))

    t0 = time.time()
    hist = train_model(model, tl, vl, cfg, dev, run / "best.pt", loss_fn=loss_fn, teacher=teacher)
    y, p = predict_proba(model, vl, dev)
    result = {"name": name, "model": kind, "seed": a.seed, "params": count_parameters(model),
              "vocab_size": vocab.size, "train_minutes": round((time.time() - t0) / 60, 2),
              "val": classification_report_dict(y, p), "history": hist, "config": cfg}
    (run / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    print(f"{name}: val macro_f1={result['val']['macro_f1']:.4f}  params={result['params']}")


if __name__ == "__main__":
    main()
