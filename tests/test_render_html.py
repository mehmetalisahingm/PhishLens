"""U-14 testleri: render_html (captum gerekmez, CI'da da çalışır)."""
import re

import numpy as np

from phishlens.xai import _mask_host, render_html


def _chars(out):
    return re.findall(r'title="[^"]*">([^<]*)</span>', out)


def test_mask_keeps_www_dots_scheme_path():
    assert _mask_host("https://www.example.com/login?x=1") == "https://www.•••••••.•••/login?x=1"
    assert _mask_host("http://a.b.co:8080/p") == "http://•.•.•••••••/p"
    assert _mask_host("example.com") == "•••••••.•••"


def test_domain_not_leaked_and_length_preserved():
    url = "https://secure-paypa1.example.net/verify"
    out = render_html(url, np.ones(256))
    assert "paypa1" not in out and "example" not in out
    assert "".join(_chars(out)) == _mask_host(url)
    assert "".join(_chars(render_html(url, np.ones(256), mask_domain=False))) == url


def test_truncated_to_scores_and_escaped():
    url = "https://www.x.com/<script>&" + "a" * 300
    out = render_html(url, np.zeros(64), mask_domain=False)
    assert len(_chars(out)) == 64
    chars = _chars(out)
    assert "<" not in "".join(chars) and "&lt;" in chars and "&amp;" in chars


def test_colour_sign_and_intensity():
    out = render_html("abc", np.array([2.0, -1.0, 0.0]), mask_domain=False)
    alphas = re.findall(r"rgba\((\d+,\d+,\d+),([\d.]+)\)", out)
    assert alphas[0] == ("220,38,38", "1.00")   # pozitif, en güçlü: tam kırmızı
    assert alphas[1] == ("37,99,235", "0.50")   # negatif, yarı yoğunluk: mavi
    assert alphas[2][1] == "0.00"
