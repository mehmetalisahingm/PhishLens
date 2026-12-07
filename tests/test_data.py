"""M-02, M-03, M-04 kabul testleri."""
import numpy as np
import pandas as pd
import pytest

from phishlens.data import clean_dataframe, domain_overlap, group_split, random_split, registered_domain


def raw_df():
    return pd.DataFrame({
        "URL": ["HTTPS://PayPal.com/LogIn?x=A", "https://paypal.com/LogIn?x=A",  # tekrar
                " http://a.com/ ", "http://b.com/x", "http://b.com/x",            # çelişki (b)
                "", "http://c.com"],
        "label": [0, 0, 1, 0, 1, 1, 1],   # kaynak: 0 = phishing, 1 = meşru
        "URLSimilarityIndex": [1, 2, 3, 4, 5, 6, 7],
    })


def test_clean_columns_and_label_flip():
    out = clean_dataframe(raw_df())
    assert list(out.columns) == ["url", "label"]
    row = out[out.url == "https://paypal.com/LogIn?x=A"]
    assert len(row) == 1 and row.label.iloc[0] == 1          # phishing → 1


def test_clean_drops_conflicts_empty_and_strips():
    out = clean_dataframe(raw_df())
    assert "http://b.com/x" not in set(out.url)               # çelişkili etiket
    assert "" not in set(out.url)
    assert "http://a.com/" in set(out.url)
    assert out.index.tolist() == list(range(len(out)))


@pytest.mark.parametrize("url,expected", [
    ("https://login.secure.paypal.com/x", "paypal.com"),
    ("http://shop.example.co.uk/a?b=1", "example.co.uk"),
    ("http://192.168.1.10/login", "192.168.1.10"),
    ("www.google.com", "google.com"),
    ("HTTP://WWW.Example.COM/Path", "example.com"),
])
def test_registered_domain(url, expected):
    assert registered_domain(url) == expected


def synthetic(n_domains=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_domains):
        label = int(rng.random() < 0.43)
        for k in range(rng.integers(1, 8)):
            rows.append({"url": f"http://s{k}.site{d}.com/p{k}", "label": label})
    return pd.DataFrame(rows)


def test_group_split_no_domain_leak():
    out = group_split(synthetic())
    assert set(out.split) == {"train", "val", "test"}
    assert domain_overlap(out) == {"train∩val": 0, "train∩test": 0, "val∩test": 0}


def test_group_split_ratios_and_balance():
    df = synthetic(n_domains=2000)
    out = group_split(df, ratios=(0.70, 0.15, 0.15))
    frac = out.split.value_counts(normalize=True)
    for s, r in zip(("train", "val", "test"), (0.70, 0.15, 0.15)):
        assert abs(frac[s] - r) <= 0.02, (s, frac[s])
    overall = out.label.mean()
    for s in ("train", "val", "test"):
        assert abs(out.loc[out.split == s, "label"].mean() - overall) <= 0.05


def test_group_split_reproducible():
    df = synthetic()
    a, b = group_split(df, seed=7), group_split(df, seed=7)
    assert (a.split.values == b.split.values).all()


def test_random_split_leaks_domains():
    out = random_split(synthetic())
    out["domain"] = out.url.map(registered_domain)
    assert sum(domain_overlap(out).values()) > 0   # E3'ün göstereceği şey


def test_normalize_url_levels():
    from phishlens.data import normalize_url

    u = "https://www.example.com/a/b/?q=1"
    assert normalize_url(u, "none") == u
    assert normalize_url(u, "basic") == "example.com/a/b/?q=1"
    assert normalize_url(u, "host") == "example.com"
    # şema, www. ve sondaki / farkı kalkmalı
    forms = ["https://www.a.com/", "http://a.com", "a.com/", "https://a.com"]
    assert {normalize_url(f, "basic") for f in forms} == {"a.com"}
    assert normalize_url("http://a.com:8080/x", "host") == "a.com:8080"
    with pytest.raises(ValueError):
        normalize_url("a.com", "bogus")
