"""E8: geniş karma bölme. split_mixed300k + FineWeb meşru URL'leri (çeşitli, yollu) + Phishing.Database taze phishing.

Kurallar: test kümeleri (PhiUSIIL test, cross_test) ve taban bölmedeki tüm alan adları dışarıda tutulur; alan adı başına
en çok --per-domain URL; yeni satırlar alan adına göre %90 train / %10 val; FineWeb URL'lerinin eski http: şeması,
phishing'in https oranına eşitlenecek biçimde https'e çevrilir (şema kısayolunu önlemek için).
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phishlens.data import registered_domain  # noqa: E402
from prepare_cross_dataset import valid_web_url  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--cross", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--fineweb", default="data/external/fineweb_urls.parquet")
ap.add_argument("--phishdb", default="data/external/phishdb_active.txt")
ap.add_argument("--n-benign", type=int, default=160000); ap.add_argument("--n-phish", type=int, default=160000)
ap.add_argument("--per-domain", type=int, default=4); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
base = pd.read_parquet(a.base)
known = set(base.domain) | set(pd.read_parquet(a.cross, columns=["url"]).url.map(registered_domain))

def prep(urls, label, source, per_domain):
    df = pd.DataFrame({"url": pd.Series(urls).astype(str).str.strip()}).drop_duplicates()
    df = df[df.url.map(valid_web_url) & (df.url.str.len() <= 300)]
    df["domain"] = df.url.map(registered_domain)
    df = df[df.domain.ne("") & ~df.domain.isin(known)]
    df = df.sample(frac=1, random_state=a.seed).groupby("domain").head(per_domain).copy()
    df["label"], df["source"] = label, source
    return df

ph_raw = open(a.phishdb, encoding="utf-8", errors="ignore").read().split()
ph = prep(ph_raw, 1, "phishing_database", a.per_domain - 1)
fw = prep(pd.read_parquet(a.fineweb).url, 0, "fineweb", a.per_domain)
https_ph = ph.url.str.lower().str.startswith("https://").mean()
http_fw = fw.url.str.lower().str.startswith("http://")
flip = http_fw & (rng.random(len(fw)) < max(0, 1 - (1 - https_ph) / max(http_fw.mean(), 1e-9)) )
fw.loc[flip, "url"] = "https://" + fw.loc[flip, "url"].str[7:]
print(f"phishing https oranı {https_ph:.2f}; fineweb https oranı (sonra) {fw.url.str.lower().str.startswith('https://').mean():.2f}")
ph = ph.sample(min(a.n_phish, len(ph)), random_state=a.seed); fw = fw.sample(min(a.n_benign, len(fw)), random_state=a.seed)
add = pd.concat([ph, fw], ignore_index=True)
dom_split = {d: ("val" if h < .1 else "train") for d, h in zip(add.domain.unique(), rng.random(add.domain.nunique()))}
add["split"] = add.domain.map(dom_split)
out = pd.concat([base, add[base.columns]], ignore_index=True)
out.to_parquet(a.out, index=False)
print(out.groupby(["split", "source", "label"]).size())
