"""O-03: başka bilgisayarda mutlak yolla eğitilmiş koşuların bölme dosyası burada bulunabilmeli."""
import pytest

from phishlens.utils import resolve_split_file


def test_existing_path_returned_as_is(tmp_path):
    f = tmp_path / "split_domain.parquet"
    f.write_bytes(b"x")
    assert resolve_split_file(f) == f


def test_foreign_absolute_path_falls_back_to_data_dir(tmp_path):
    (tmp_path / "split_random.parquet").write_bytes(b"x")
    for foreign in ("C:/Users/baskasi/Desktop/PhishLens/data/processed/split_random.parquet",
                    r"C:\Users\baskasi\PhishLens\data\processed\split_random.parquet",
                    "/home/baskasi/PhishLens/data/processed/split_random.parquet"):
        assert resolve_split_file(foreign, data_dir=tmp_path) == tmp_path / "split_random.parquet"


def test_missing_everywhere_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_split_file("C:/yok/split_yok.parquet", data_dir=tmp_path)
