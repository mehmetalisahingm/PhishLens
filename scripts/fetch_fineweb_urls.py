"""Meşru URL kaynağı (E8): FineWeb örneğinin yalnızca `url` sütunu (Common Crawl kökenli gerçek web sayfaları).

HTTP Range ile yalnızca url sütun parçaları okunur (metin indirilmez). Her `--stride`. satır grubu alınır.
FineWeb (ODC-By) kalite süzgecinden geçmiş, çeşitli (blog, haber, küçük site) gerçek URL'ler içerir; kesin "meşru"
etiketi yoktur (hafif gürültü olabilir). Çıktı: data/external/fineweb_urls.parquet (url).
"""
import argparse, io, sys, time
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_cross_dataset import RangeFile  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="sample/10BT/000_00000.parquet")
ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--out", default="data/external/fineweb_urls.parquet")
a = ap.parse_args()
u = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/{a.file}"
rf = RangeFile(u); pf = pq.ParquetFile(io.BufferedReader(rf, 1 << 20))
n = pf.metadata.num_row_groups; urls = []
for i in range(0, n, a.stride):
    for att in range(3):
        try:
            urls += pf.read_row_group(i, columns=["url"]).column(0).to_pylist(); break
        except Exception as e:
            time.sleep(3)
    if (i // a.stride) % 20 == 0:
        print(f"{i}/{n} urls={len(urls)} MB={rf.fetched/1e6:.0f}", flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"url": urls}).to_parquet(a.out, index=False)
print("bitti", len(urls), flush=True)
