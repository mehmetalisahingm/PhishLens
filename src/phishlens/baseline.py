
"""M-05: Klasik karsilastirma modelleri."""

from __future__ import annotations

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def majority_baseline(y_train, n_test: int) -> np.ndarray:
    """Cogunluk sinifini tahmin eder."""

    labels = np.asarray(y_train, dtype=int)

    majority_class = np.bincount(
        labels, minlength=2
    ).argmax()

    return np.full(
        n_test, majority_class, dtype=float
    )


def tfidf_logreg(
    train_urls,
    y_train,
    seed: int = 42,
    *,
    val_urls,
    y_val
):
    """TF-IDF + Logistic Regression modeli."""

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 5),
        min_df=3,
        sublinear_tf=True
    )

    print("TF-IDF egitim verisinden ogreniliyor...")

    X_train = vectorizer.fit_transform(train_urls)
    X_val = vectorizer.transform(val_urls)

    best_score = -1.0
    best_model = None

    scores = {}

    # Hiperparametre karsilastirmasi
    for c in [0.1, 1.0, 10.0]:

        print(f"\nModel egitiliyor: C={c}")

        model = LogisticRegression(
            C=c,
            max_iter=2000,
            random_state=seed
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        score = f1_score(
            y_val,
            predictions,
            average="macro"
        )

        scores[c] = float(score)

        print(f"Validation Macro F1: {score:.4f}")

        if score > best_score:
            best_score = score
            best_model = model

    print("\nEn iyi C:", best_model.C)
    print("En iyi Macro F1:", best_score)

    pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("logreg", best_model)
    ])

    pipeline.validation_scores_ = scores

    return pipeline
