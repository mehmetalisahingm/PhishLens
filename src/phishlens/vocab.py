"""Karakter sözlüğü ve URL kodlama. [SORUMLU: Utku — U-01]

Testler: tests/test_vocab.py
"""
from __future__ import annotations

import json
from pathlib import Path

PAD_ID = 0   # doldurma
UNK_ID = 1   # sözlükte olmayan karakter


class CharVocab:
    """URL'leri sabit uzunlukta tamsayı dizilerine çevirir.

    Kurallar:
      - Sözlük YALNIZCA eğitim kümesinden oluşturulur (fit), val/test'te görülen yeni
        karakterler UNK_ID olur. Bu bir sızıntı kuralıdır, raporda belirtilecek.
      - 0 = PAD, 1 = UNK; gerçek karakterler 2'den başlar.
      - min_freq'ten az geçen karakterler sözlüğe girmez (UNK olur).
      - encode: max_len'den uzun URL'ler SONDAN kesilir, kısalar SAĞDAN 0 ile doldurulur.
    """

    def __init__(self, max_len: int = 256, min_freq: int = 1):
        self.max_len = max_len
        self.min_freq = min_freq
        self.char2id: dict[str, int] = {}

    def fit(self, urls) -> "CharVocab":
        """U-01. Karakter sıklıklarını say, min_freq altını at, sıklığa göre
        (eşitlikte karaktere göre) sıralayıp 2'den başlayarak id ver. self döndür."""
        raise NotImplementedError("U-01: CharVocab.fit")

    def encode(self, url: str) -> list[int]:
        """U-01. Tek URL → uzunluğu tam olarak max_len olan id listesi."""
        raise NotImplementedError("U-01: CharVocab.encode")

    def encode_batch(self, urls) -> list[list[int]]:
        return [self.encode(u) for u in urls]

    @property
    def size(self) -> int:
        """Embedding katmanının num_embeddings değeri (PAD ve UNK dahil)."""
        return len(self.char2id) + 2

    def truncation_rate(self, urls) -> float:
        """U-01. max_len'den uzun URL oranı (E4 ve rapor için)."""
        raise NotImplementedError("U-01: CharVocab.truncation_rate")

    # --- kaydet / yükle [HAZIR] ---
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"max_len": self.max_len, "min_freq": self.min_freq,
                                          "char2id": self.char2id}, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "CharVocab":
        d = json.loads(Path(path).read_text())
        v = cls(d["max_len"], d["min_freq"])
        v.char2id = d["char2id"]
        return v
