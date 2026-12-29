import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_report import build, unify_numbers  # noqa: E402


def test_unify_numbers():
    assert unify_numbers("114.306 parametre, 76.330'un") == "114\u00a0306 parametre, 76\u00a0330'un"
    assert unify_numbers("%99,7 ve 9,5 kat") == "%99.7 ve 9.5 kat"
    assert unify_numbers("1.000 ± 0.000, 0.997, 43.5, C ∈ {0.1, 1, 10}") == "1.000 ± 0.000, 0.997, 43.5, C ∈ {0.1, 1, 10}"
    assert unify_numbers("`a_114.306,5` arXiv:1503.02531") == "`a_114.306,5` arXiv:1503.02531"


def test_report_has_no_leftover_markers():
    text = build()
    assert "[TEST" not in text and "<!-- tablo" not in text and "<!-- sekil" not in text
    heads = [h for h in ("## 1. ", "## 2. ", "## 3. ", "## 4. ", "## 5. ", "## 6. ", "## 7. ", "## Kaynaklar") if h in text]
    assert len(heads) == 8 and [text.index("\n" + h) for h in heads] == sorted(text.index("\n" + h) for h in heads)
