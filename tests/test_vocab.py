"""U-01 kabul testleri."""
from phishlens.vocab import PAD_ID, UNK_ID, CharVocab


def test_fit_ids_start_at_2():
    v = CharVocab(max_len=10).fit(["abc", "aab"])
    assert set(v.char2id) == {"a", "b", "c"}
    assert min(v.char2id.values()) == 2
    assert v.size == 5
    assert v.char2id["a"] == 2          # en sık karakter ilk id'yi alır


def test_encode_pad_and_truncate():
    v = CharVocab(max_len=5).fit(["abcdef"])
    short = v.encode("ab")
    assert len(short) == 5 and short[2:] == [PAD_ID] * 3
    long = v.encode("abcdefgh")
    assert len(long) == 5 and long == v.encode("abcde")


def test_unknown_and_min_freq():
    v = CharVocab(max_len=4, min_freq=2).fit(["aab"])
    assert "b" not in v.char2id
    assert v.encode("bz") [:2] == [UNK_ID, UNK_ID]


def test_truncation_rate():
    v = CharVocab(max_len=3).fit(["abc"])
    assert v.truncation_rate(["ab", "abc", "abcd", "abcde"]) == 0.5


def test_save_load(tmp_path):
    v = CharVocab(max_len=6).fit(["hello"])
    v.save(tmp_path / "v.json")
    w = CharVocab.load(tmp_path / "v.json")
    assert w.encode("hello") == v.encode("hello")
