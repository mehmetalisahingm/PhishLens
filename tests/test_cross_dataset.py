"""Offline, synthetic checks; no real URLs are opened."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_cross_dataset import prepare_cross


def test_cross_labels_dedup_conflicts_and_primary_overlap():
    primary = pd.DataFrame({"url": ["https://shop.example.com/", "https://valid.example.org/",
                                     "https://primary-test.example.net/"],
                            "split": ["train", "val", "test"]})
    raw = pd.DataFrame({"url": ["https://a.example.com/path", "https://valid.example.org/path",
                                 "https://primary-test.example.net/",
                                 "HTTPS://GOOD.TEST/path", "https://good.test/path",
                                 "https://bad.test/verify", "https://conflict.test/",
                                 "https://conflict.test/", None],
                        "label": ["phish", "benign", "benign", "benign", "benign",
                                  "phish", "benign", "phish", "phish"]})
    out, audit = prepare_cross(raw, primary)
    assert out.set_index("url")["label"].to_dict() == {
        "https://primary-test.example.net/": 0,
        "https://good.test/path": 0,
        "https://bad.test/verify": 1,
    }
    assert out["split"].eq("test").all()
    assert audit["overlap_removed_union"] == 2
    assert audit["final_class_counts"] == {"0": 2, "1": 1}
    assert audit["remaining_primary_train_val_domain_overlap"] == 0


def test_unknown_label_fails_closed():
    primary = pd.DataFrame({"url": ["https://example.com"], "split": ["train"]})
    raw = pd.DataFrame({"url": ["https://other.test"], "label": ["unknown"]})
    with pytest.raises(ValueError, match="Unknown"):
        prepare_cross(raw, primary)


def test_invalid_urls_and_missing_class():
    primary = pd.DataFrame({"url": ["https://example.com"], "split": ["train"]})
    raw = pd.DataFrame({"url": ["https://good.test", "ftp://bad.test"], "label": ["benign", "phish"]})
    with pytest.raises(ValueError, match="Both classes"):
        prepare_cross(raw, primary)
