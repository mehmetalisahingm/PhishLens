"""Klasik karşılaştırma modelleri (öneri B7). [SORUMLU: Mehmet — M-05]

Bunlar YALNIZCA baseline'dır (şablon A2: ana yöntem klasik ML olamaz).
M-05 aynı zamanda TAVAN PİLOTU: TF-IDF + LR domain bölmesinde ~0.99 makro-F1
alıyorsa E6 (veri setleri arası test) zorunlu hale gelir.
"""
from __future__ import annotations

import numpy as np


def majority_baseline(y_train, n_test: int) -> np.ndarray:
    """M-05. Eğitimdeki çoğunluk sınıfının olasılığını (0 veya 1) n_test kez döndürür."""
    raise NotImplementedError("M-05: majority_baseline")


def tfidf_logreg(train_urls, y_train, seed: int = 42):
    """M-05. sklearn Pipeline: TfidfVectorizer(analyzer="char", ngram_range=(1, 5),
    min_df=3, sublinear_tf=True) + LogisticRegression(max_iter=2000, C=1.0).
    C değerini {0.1, 1, 10} içinden YALNIZCA doğrulama makro-F1'ine göre seçin.
    Eğitilmiş pipeline'ı döndürün; olasılık için pipeline.predict_proba(urls)[:, 1].
    """
    raise NotImplementedError("M-05: tfidf_logreg")
