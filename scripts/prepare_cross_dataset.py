"""M-11: prepare PhreshPhish held-out data, without evaluating any model.

Only URL and label are loaded from the publisher's test split. Never open URLs.
Official dataset: https://huggingface.co/datasets/phreshphish/phreshphish
Dalton et al. (2025), arXiv:2507.10854. CC BY 4.0; anti-phishing research only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.data import clean_dataframe, registered_domain  # noqa: E402

REPO = "phreshphish/phreshphish"
RELEASE = "v1.0.1"
# clean_dataframe accepts the ORIGINAL PhiUSIIL labels (0=phish, 1=benign).
SOURCE_TO_PHIUSIIL = {"phish": 0, "benign": 1}


def counts(df):
    return {str(label): int((df["label"] == label).sum()) for label in (0, 1)}


def valid_web_url(url):
    try:
        p = urlsplit(url if "://" in url or url.startswith("//") else "//" + url)
        return bool(p.hostname) and p.scheme.lower() in ("", "http", "https")
    except ValueError:
        return False


def prepare_cross(raw: pd.DataFrame, primary: pd.DataFrame):
    """Return test-only records and aggregate audit; no predictions or URL examples."""
    raw = raw[["url", "label"]].copy()
    unknown = raw["label"].dropna().loc[lambda s: ~s.isin(SOURCE_TO_PHIUSIIL)]
    if len(unknown):
        raise ValueError("Unknown PhreshPhish label; verify the dataset card.")
    n_missing = int(raw[["url", "label"]].isna().any(axis=1).sum())
    mapped = raw.rename(columns={"url": "URL"})
    mapped["label"] = mapped["label"].map(SOURCE_TO_PHIUSIIL)
    clean = clean_dataframe(mapped)
    before = counts(clean)
    clean["domain"] = clean["url"].map(registered_domain)
    valid = clean["url"].map(valid_web_url) & clean["domain"].ne("")
    invalid = int((~valid).sum())
    clean = clean.loc[valid].copy()

    # Include validation domains too: those influenced hyperparameter selection.
    known = primary.loc[primary["split"].isin(["train", "val"]), "url"]
    if known.empty:
        raise ValueError("Primary split must contain train/val records.")
    known_domains = set(known.map(registered_domain)) - {""}
    known_urls = set(known)
    overlap_domain = clean["domain"].isin(known_domains)
    overlap_url = clean["url"].isin(known_urls)
    excluded = overlap_domain | overlap_url
    kept = clean.loc[~excluded, ["url", "label", "domain"]].reset_index(drop=True)
    kept["split"] = "test"
    if set(kept["label"]) != {0, 1}:
        raise ValueError("Both classes must remain after filtering.")
    if set(kept["domain"]) & known_domains or set(kept["url"]) & known_urls:
        raise RuntimeError("Primary train/validation overlap remains.")
    audit = {
        "raw_rows": len(raw), "missing_url_or_label": n_missing,
        "raw_class_counts": {"0": int(raw["label"].eq("benign").sum()),
                             "1": int(raw["label"].eq("phish").sum())},
        "clean_rows": sum(before.values()), "clean_class_counts": before,
        "invalid_url_or_domain_removed": invalid,
        "overlap_domain_rows": int(overlap_domain.sum()),
        "overlap_exact_url_rows": int(overlap_url.sum()),
        "overlap_removed_union": int(excluded.sum()),
        "overlap_removed_by_class": counts(clean.loc[excluded]),
        "final_rows": len(kept), "final_class_counts": counts(kept),
        "final_unique_domains": int(kept["domain"].nunique()),
        "remaining_primary_train_val_domain_overlap": 0,
        "remaining_primary_train_val_url_overlap": 0,
    }
    return kept, audit


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


HF = "https://huggingface.co"


def _get_json(url):
    with urlopen(Request(url, headers={"User-Agent": "phishlens-research"}), timeout=60) as r:
        return json.loads(r.read())


def resolve_revision(revision):
    sha = _get_json(f"{HF}/api/datasets/{REPO}/revision/{revision}").get("sha")
    if not sha:
        raise RuntimeError("Could not resolve source revision.")
    return sha


def list_test_shards(sha):
    tree = _get_json(f"{HF}/api/datasets/{REPO}/tree/{sha}/data")
    names = sorted(i["path"] for i in tree
                   if i["type"] == "file" and i["path"].startswith("data/test-"))
    if not names:
        raise RuntimeError("No test shards found.")
    return names


class RangeFile(io.RawIOBase):
    """Read-only file over HTTP Range requests; counts the bytes actually fetched."""

    def __init__(self, url):
        self.url, self.pos, self.fetched = url, 0, 0
        with urlopen(self._request("bytes=0-0"), timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _request(self, byte_range):
        return Request(self.url, headers={"Range": byte_range, "User-Agent": "phishlens-research"})

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        with urlopen(self._request(f"bytes={self.pos}-{self.pos + n - 1}"), timeout=120) as r:
            data = r.read()
        self.pos += len(data)
        self.fetched += len(data)
        return data

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)


def load_source(revision, inputs):
    if inputs:
        frames = [pd.read_parquet(p, columns=["url", "label"]) for p in inputs]
        return pd.concat(frames, ignore_index=True), {
            "mode": "local parquet", "requested_revision": revision,
            "files": [{"name": Path(p).name, "sha256": sha256(Path(p))} for p in inputs],
        }
    sha = resolve_revision(revision)
    # Shards are ~9 GB in total because of the HTML column. HTTP range reads fetch only the
    # url/label column chunks (~5 MB) plus each footer; no webpage is ever visited.
    frames, files = [], []
    for name in list_test_shards(sha):
        f = RangeFile(f"https://huggingface.co/datasets/{REPO}/resolve/{sha}/{name}")
        frames.append(pq.ParquetFile(f).read(columns=["url", "label"]).to_pandas())
        files.append({"name": name, "bytes": f.size, "bytes_fetched": f.fetched})
    raw = pd.concat(frames, ignore_index=True)
    if revision == RELEASE and len(raw) != 168060:
        raise RuntimeError(f"Unexpected v1.0.1 test row count: {len(raw)}")
    return raw, {"mode": "official test split (column range reads)", "revision": sha,
                 "requested_revision": revision, "files": files}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--primary", type=Path, default=Path("data/processed/split_domain.parquet"))
    ap.add_argument("--output", type=Path, default=Path("data/processed/cross_test.parquet"))
    ap.add_argument("--audit", type=Path, default=Path("results/tables/cross_dataset_manifest.json"))
    ap.add_argument("--revision", default=RELEASE)
    ap.add_argument("--input", nargs="+", help="Optional local publisher test parquet shards (ALL shards).")
    a = ap.parse_args()
    if a.output.resolve() == a.primary.resolve() or a.audit.resolve() in (a.output.resolve(), a.primary.resolve()):
        ap.error("Primary, output and audit paths must be distinct.")
    if a.output.exists() or a.audit.exists():
        ap.error("Output or audit already exists; preserve the previous dataset and choose new paths.")
    primary = pd.read_parquet(a.primary, columns=["url", "split"])
    raw, source = load_source(a.revision, a.input)
    out, audit = prepare_cross(raw, primary)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.audit.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.output, index=False)
    audit.update({"dataset": REPO, "license": "CC BY 4.0; anti-phishing research",
                  "source": source, "source_split": "test",
                  "primary_sha256": sha256(a.primary), "output_sha256": sha256(a.output),
                  "label_mapping": {"benign": 0, "phish": 1},
                  "protocol": "No training, prediction or threshold tuning on this dataset."})
    a.audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print("External test prepared; do not evaluate until O-04.")


if __name__ == "__main__":
    main()
