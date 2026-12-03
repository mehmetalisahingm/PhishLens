"""Karakter sözlüğü ve URL kodlama. [SORUMLU: Utku — U-01]

Testler: tests/test_vocab.py
"""
from __future__ import annotations

import json
from collections import Counter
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
        counts: Counter[str] = Counter()
        for url in urls:
            counts.update(url)
        kept = [c for c, n in counts.items() if n >= self.min_freq]
        kept.sort(key=lambda c: (-counts[c], c))
        self.char2id = {c: i for i, c in enumerate(kept, start=UNK_ID + 1)}
        return self

    def encode(self, url: str) -> list[int]:
        """U-01. Tek URL → uzunluğu tam olarak max_len olan id listesi."""
        ids = [self.char2id.get(c, UNK_ID) for c in url[:self.max_len]]
        return ids + [PAD_ID] * (self.max_len - len(ids))

    def encode_batch(self, urls) -> list[list[int]]:
        return [self.encode(u) for u in urls]

    @property
    def size(self) -> int:
        """Embedding katmanının num_embeddings değeri (PAD ve UNK dahil)."""
        return len(self.char2id) + 2

    def truncation_rate(self, urls) -> float:
        """U-01. max_len'den uzun URL oranı (E4 ve rapor için)."""
        lengths = [len(u) for u in urls]
        if not lengths:
            return 0.0
        return sum(n > self.max_len for n in lengths) / len(lengths)

    # --- kaydet / yükle [HAZIR] ---
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"max_len": self.max_len, "min_freq": self.min_freq,
                                          "char2id": self.char2id}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharVocab":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        v = cls(d["max_len"], d["min_freq"])
        v.char2id = d["char2id"]
        return v
