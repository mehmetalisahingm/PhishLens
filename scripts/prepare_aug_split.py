"""E8: www./şema kısa yolunu kırmak için eğitim satırlarında www. ve http/https'i etiketten bağımsız rastgeleleştirir.

Gözlem (split_wide2): www. olan URL'lerin yalnızca %19'u kimlik avı, olmayanların %57'si; PhiUSIIL'de meşru URL'lerin
%100'ünde www. var. Model "www. yok = şüpheli" diye öğreniyor (meşru val'de yanlış alarm: www. yokken %8.8, varken %0.9).
Bu betik yalnızca eğitim satırlarını değiştirir; doğrulama ve test doğal dağılımda kalır.
www. yalnızca ana alan adının kendisi (host == eTLD+1) ya da zaten www.<eTLD+1> olan URL'lerde açılıp kapatılır.
"""
import argparse, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--p", type=float, default=0.8, help="değiştirilecek eğitim satırı oranı")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
df = pd.read_parquet(a.base)
RX = re.compile(r"^(https?)://(www\.)?([^/?#]*)(.*)$", re.I | re.S)
tr = np.where(df.split.values == "train")[0]
sel = tr[rng.random(len(tr)) < a.p]
urls = df.url.astype(object).to_numpy(copy=True); dom = df.domain.astype(object).to_numpy()
n_www = n_sch = 0
for i in sel:
    m = RX.match(urls[i])
    if not m: continue
    scheme, www, host, rest = m.group(1), m.group(2) or "", m.group(3), m.group(4)
    new_scheme = "https" if rng.random() < 0.5 else "http"
    if (host.lower() == dom[i].lower()) or (www and host.lower() == dom[i].lower()):
        new_www = "www." if rng.random() < 0.5 else ""
    else:
        new_www = www
    n_www += new_www != www; n_sch += new_scheme != scheme.lower()
    urls[i] = f"{new_scheme}://{new_www}{host}{rest}"
out = df.copy(); out["url"] = urls
out.to_parquet(a.out, index=False)
t = out[out.split == "train"]
h = t.url.str.replace(r"^[a-z]+://", "", regex=True).str.split("/").str[0]
t = t.assign(www=h.str.startswith("www."), http=t.url.str.startswith("http://"))
print(f"değişen: www {n_www}, şema {n_sch} (eğitim {len(tr)})")
print(t.groupby("label")[["www", "http"]].mean().round(3))
print(t.groupby("source")[["www", "http"]].mean().round(3))
