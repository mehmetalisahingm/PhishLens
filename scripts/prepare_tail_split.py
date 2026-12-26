"""E8 denemesi: karma bölmeye Tranco "kuyruk" (az bilinen) alan adlarından meşru URL'ler ekler.

Amaç: model yalnızca bilinen büyük siteleri meşru saymasın; küçük/kişisel sitelerde yanlış alarm azalsın.
Meşru satırlar yalnızca kök biçiminde (https://alan, https://www.alan/) üretilir; bu, "yol yok = meşru" kısayolunu
güçlendirebileceğinden PhreshPhish testinde phishing recall'u mutlaka kontrol edilmelidir.
Alan adları PhiUSIIL/PhreshPhish test ve tüm bölmelerdeki alan adlarından arındırılır. Tranco sırası 20.000-400.000.
"""
import argparse, io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.data import registered_domain  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tranco", default="data/external/tranco.zip")
ap.add_argument("--base", required=True)
ap.add_argument("--cross", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=40000)
ap.add_argument("--rank-min", type=int, default=20000)
ap.add_argument("--rank-max", type=int, default=400000)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
base = pd.read_parquet(a.base)
known = set(base.domain) | set(pd.read_parquet(a.cross, columns=["url"]).url.map(registered_domain))
with zipfile.ZipFile(a.tranco) as z:
    tr = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, names=["rank", "d"])
tr = tr[(tr["rank"] >= a.rank_min) & (tr["rank"] <= a.rank_max)].copy()
tr["domain"] = tr.d.map(lambda d: registered_domain("http://" + d))
tr = tr[~tr.domain.isin(known)].drop_duplicates("domain")
tr = tr.sample(min(a.n, len(tr)), random_state=a.seed)
rng = np.random.default_rng(a.seed)
rows = []
for d, dom in zip(tr.d, tr.domain):
    variants = [f"https://{d}", f"https://www.{d}/", f"http://{d}/"]
    rows.append((variants[rng.integers(len(variants))], 0, dom))
add = pd.DataFrame(rows, columns=["url", "label", "domain"])
add["source"] = "tranco_tail"
add["split"] = np.where(rng.random(len(add)) < 0.9, "train", "val")
out = pd.concat([base, add], ignore_index=True)
out.to_parquet(a.out, index=False)
print(out.groupby(["split", "source", "label"]).size())
