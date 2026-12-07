"""U-14: XAI vaka çalışmaları ve kısa yol kontrolü. YALNIZCA doğrulama kümesi.

1) 8 vaka (doğru/yanlış, kısa/uzun): öğretmen ve öğrenci için IG ve Grad-CAM, alan adı maskeli HTML.
2) 400 val örneğinde öğretmen-öğrenci açıklama uyumu (Spearman, en etkili bölge).
3) Kısa yol testi: URL metni değiştirilir ("www." sil/ekle, http<->https, sona "/"), tahmin değişimi ölçülür.
   Hiçbir URL'ye ağ isteği gönderilmez; yalnızca dize işlemi.

Kullanım:
  python scripts/xai_case_studies.py --teacher runs/teacher_domain_L256_s42 \
      --student runs/distilled_domain_L256_s42_T1_a0.5
Çıktı: results/figures/xai_cases_val.html, results/tables/xai_agreement_val.json,
       results/tables/xai_shortcut_val.csv
"""
import argparse
import html
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.models import build_model  # noqa: E402
from phishlens.utils import load_config, set_seed  # noqa: E402
from phishlens.vocab import CharVocab  # noqa: E402
from phishlens.xai import char_attributions_ig, grad_cam_1d, render_html  # noqa: E402

REGIONS = ["şema", "www", "alan adı", "yol"]


def load_run(run: Path):
    res = json.loads((run / "result.json").read_text(encoding="utf-8"))
    vocab = CharVocab.load(run / "vocab.json")
    kind = "teacher" if res["model"] == "teacher" else "student"
    model = build_model(kind, vocab.size, res["config"])
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    return model.eval(), vocab, res["name"]


@torch.no_grad()
def predict(model, vocab, urls, bs=4096):
    ids = torch.tensor(vocab.encode_batch(urls), dtype=torch.long)
    return torch.cat([torch.softmax(model(ids[i:i + bs]), 1)[:, 1] for i in range(0, len(ids), bs)]).numpy()


def regions(u: str) -> list[str]:
    """Karakter başına bölge: şema, www, alan adı (host), yol (yol/sorgu/parça)."""
    lab = ["yol"] * len(u)
    i = u.find("://")
    i = i + 3 if i >= 0 else 0
    for k in range(i):
        lab[k] = "şema"
    host_end = i + len(urlsplit(u if "://" in u else "//" + u).netloc or "")
    j = i
    if u[i:i + 4].lower() == "www.":
        for k in range(i, i + 4):
            lab[k] = "www"
        j = i + 4
    for k in range(j, min(host_end, len(u))):
        lab[k] = "alan adı"
    return lab


def mask_path_emails(u: str) -> str:
    """Yoldaki e-postaları ve gömülü adresleri (//host, %2f%2fhost) da maskele (uzunluk korunur)."""
    dots = lambda s: "".join(c if c == "." else "•" for c in s)
    u = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", lambda m: "•" * len(m.group()), u)
    start = u.find("://")
    head, tail = (u[:start + 3], u[start + 3:]) if start >= 0 else ("", u)
    tail = re.sub(r"(?i)(//|%2f%2f)([\w.-]+)", lambda m: m.group(1) + dots(m.group(2)), tail)
    return head + tail


def select_cases(va: pd.DataFrame, rng) -> list[tuple[str, int]]:
    L = va.url.str.len()
    ok, wrong = va.pred_s == va.label, va.pred_s != va.label
    pools = [
        ("Doğru meşru, kısa", ok & (va.label == 0) & (L <= L[va.label == 0].median())),
        ("Doğru meşru, uzun", ok & (va.label == 0) & (L >= L[va.label == 0].quantile(0.9))),
        ("Doğru kimlik avı, kısa", ok & (va.label == 1) & (L <= 35)),
        ("Doğru kimlik avı, uzun (kesilmiş)", ok & (va.label == 1) & (L > 256)),
        # Val'de kaçırılan kimlik avlarının hepsi "https://www.<alan adı>" biçiminde (www'siz FN yok)
        ("Kaçırılan kimlik avı (FN)", wrong & (va.label == 1)),
        ("Yanlış alarm (FP)", wrong & (va.label == 0)),
    ]
    cases = []
    for name, q in pools:
        idx = va.index[q]
        if len(idx) == 0:
            continue
        n = 2 if name.startswith(("Yanlış alarm", "Kaçırılan")) else 1
        for i in rng.choice(idx, size=min(n, len(idx)), replace=False):
            cases.append((name, int(i)))
    return cases[:8]


def explain(model, vocab, url):
    ids = torch.tensor(vocab.encode(url), dtype=torch.long)
    n = min(len(url), vocab.max_len)
    ig = char_attributions_ig(model, ids, target=1)[:n]
    with torch.no_grad():
        pred = int(model(ids.unsqueeze(0)).argmax(1))
    cam = grad_cam_1d(model, ids, target=pred)[:n]
    return ig, cam, pred


def region_share(scores, lab):
    tot = {r: 0.0 for r in REGIONS}
    for v, r in zip(np.abs(scores), lab):
        tot[r] += v
    s = sum(tot.values()) or 1.0
    return {r: tot[r] / s for r in REGIONS}


def shortcut_tests(models, va):
    has_www = va.url.str.contains("://www.", regex=False)
    tests = [
        ("meşru: 'www.' kaldır", va.label == 0, lambda u: u.replace("://www.", "://", 1), has_www),
        ("kimlik avı: 'www.' ekle", va.label == 1, lambda u: u.replace("://", "://www.", 1),
         ~has_www & va.url.str.contains("://", regex=False)),
        ("kimlik avı: http -> https", va.label == 1, lambda u: "https://" + u[7:], va.url.str.startswith("http://")),
        ("meşru: https -> http", va.label == 0, lambda u: "http://" + u[8:], va.url.str.startswith("https://")),
        ("meşru: sona '/' ekle", va.label == 0, lambda u: u + "/", ~va.url.str.endswith("/")),
        ("meşru: sona '/index.html' ekle", va.label == 0, lambda u: u + "/index.html", ~va.url.str.endswith("/")),
    ]
    rows = []
    for name, cls, f, cond in tests:
        sub = va[cls & cond]
        mod = sub.url.map(f).tolist()
        for mname, (m, vocab) in models.items():
            p0 = sub[f"p_{mname}"].to_numpy()
            p1 = predict(m, vocab, mod)
            flip = ((p0 >= 0.5) != (p1 >= 0.5)).mean()
            rows.append({"test": name, "model": mname, "n": len(sub),
                         "flip_rate": round(float(flip), 4),
                         "mean_p_phish_before": round(float(p0.mean()), 4),
                         "mean_p_phish_after": round(float(p1.mean()), 4)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="runs/teacher_domain_L256_s42")
    ap.add_argument("--student", default="runs/distilled_domain_L256_s42_T1_a0.5")
    ap.add_argument("--n-agree", type=int, default=200, help="sınıf başına uyum örneği")
    a = ap.parse_args()
    set_seed(42)
    rng = np.random.RandomState(42)

    teacher, tv, tname = load_run(Path(a.teacher))
    student, sv, sname = load_run(Path(a.student))
    assert tv.char2id == sv.char2id
    cfg = load_config()
    df = pd.read_parquet(cfg["data"]["split_file"])
    va = df[df.split == "val"].reset_index(drop=True)  # test kümesi KULLANILMAZ
    va["p_öğretmen"] = predict(teacher, tv, va.url)
    va["p_öğrenci"] = predict(student, sv, va.url)
    va["pred_s"] = (va["p_öğrenci"] >= 0.5).astype(int)

    # 1) vakalar
    blocks = []
    for name, i in select_cases(va, rng):
        u = va.url[i]
        shown = mask_path_emails(u)
        rows = []
        for mname, (m, v) in {"Öğretmen": (teacher, tv), "Öğrenci": (student, sv)}.items():
            ig, cam, pred = explain(m, v, u)
            cls = "kimlik avı" if pred else "meşru"
            rows.append(f"<tr><td>{mname} IG</td><td>{render_html(shown, ig)}</td></tr>")
            rows.append(f"<tr><td>{mname} Grad-CAM ({cls})</td><td>{render_html(shown, cam)}</td></tr>")
        lab = "kimlik avı" if va.label[i] else "meşru"
        blocks.append(
            f"<h3>{html.escape(name)}</h3><p>Etiket: <b>{lab}</b> · uzunluk {len(u)} · "
            f"p(kimlik avı): öğretmen {va['p_öğretmen'][i]:.3f}, öğrenci {va['p_öğrenci'][i]:.3f}</p>"
            f"<table>{''.join(rows)}</table>")
    page = f"""<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>PhishLens XAI vakaları</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:24px auto;padding:0 16px}}
td{{padding:4px 8px;vertical-align:top}} td:first-child{{white-space:nowrap;color:#555}}
table{{border-collapse:collapse;margin-bottom:8px;overflow-x:auto;display:block}}</style></head><body>
<h1>PhishLens: XAI vaka çalışmaları (doğrulama kümesi)</h1>
<p>Öğretmen: <code>{tname}</code> · Öğrenci: <code>{sname}</code>. Alan adları ve yoldaki e-postalar maskeli (•).
<b>IG</b>: kırmızı = kimlik avı yönünde, mavi = meşru yönünde. <b>Grad-CAM</b>: tahmin edilen sınıf yönündeki kanıt
(yalnızca kırmızı). Renk yoğunluğu satır içinde en büyük değere göre. Fareyle karakterin üstüne gelince skor görünür.</p>
{''.join(blocks)}</body></html>"""
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    Path("results/figures/xai_cases_val.html").write_text(page, encoding="utf-8")

    # 2) öğretmen-öğrenci uyumu
    idx = np.concatenate([rng.choice(va.index[va.label == c], a.n_agree, replace=False) for c in (0, 1)])
    agree = {c: {"spearman": [], "top_region_same": [], "share_t": [], "share_s": []} for c in (0, 1)}
    for i in idx:
        u, c = va.url[i], int(va.label[i])
        n = min(len(u), tv.max_len)
        lab = regions(u)[:n]
        it = char_attributions_ig(teacher, torch.tensor(tv.encode(u)), target=1)[:n]
        is_ = char_attributions_ig(student, torch.tensor(sv.encode(u)), target=1)[:n]
        agree[c]["spearman"].append(spearmanr(it, is_).statistic)
        agree[c]["top_region_same"].append(lab[int(np.abs(it).argmax())] == lab[int(np.abs(is_).argmax())])
        agree[c]["share_t"].append(region_share(it, lab))
        agree[c]["share_s"].append(region_share(is_, lab))
    out = {}
    for c, d in agree.items():
        name = "kimlik avı" if c else "meşru"
        out[name] = {
            "n": len(d["spearman"]),
            "spearman_median": round(float(np.nanmedian(d["spearman"])), 3),
            "top_region_same": round(float(np.mean(d["top_region_same"])), 3),
            "region_share_teacher": {r: round(float(np.mean([s[r] for s in d["share_t"]])), 3) for r in REGIONS},
            "region_share_student": {r: round(float(np.mean([s[r] for s in d["share_s"]])), 3) for r in REGIONS},
        }
    out["models"] = {"teacher": tname, "student": sname}
    # Kaçırılan kimlik avları meşru biçimde mi? ("https://www.<host>", yol yok)
    legit_like = va.url.str.match(r"^https://www\.[^/?#]+$")
    out["fn_legit_like_format"] = {
        m: {"fn": int(((va.label == 1) & (va[f"p_{m}"] < 0.5)).sum()),
            "fn_legit_like": int(((va.label == 1) & (va[f"p_{m}"] < 0.5) & legit_like).sum()),
            "phish_legit_like_total": int(((va.label == 1) & legit_like).sum()),
            "legit_legit_like_share": round(float(legit_like[va.label == 0].mean()), 4)}
        for m in ("öğretmen", "öğrenci")}
    Path("results/tables/xai_agreement_val.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                              encoding="utf-8")

    # 3) kısa yol testi
    sc = shortcut_tests({"öğretmen": (teacher, tv), "öğrenci": (student, sv)}, va)
    sc.to_csv("results/tables/xai_shortcut_val.csv", index=False)

    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(sc.to_string(index=False))


if __name__ == "__main__":
    main()
