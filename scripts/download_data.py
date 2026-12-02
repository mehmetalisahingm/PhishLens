"""PhiUSIIL veri setini UCI'dan indirir → data/raw/. [HAZIR]

Kullanım:  python scripts/download_data.py
Lisans: CC BY 4.0 (atıf: Prasad & Chandra, 2024).
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
OUT = Path("data/raw")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"İndiriliyor: {URL}")
    blob = urllib.request.urlopen(URL, timeout=120).read()
    print(f"{len(blob) / 1e6:.1f} MB, sha256={hashlib.sha256(blob).hexdigest()[:16]}…")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if name.lower().endswith(".csv"):
                target = OUT / Path(name).name
                target.write_bytes(z.read(name))
                print(f"Yazıldı: {target}")


if __name__ == "__main__":
    main()
