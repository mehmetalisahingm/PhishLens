"""Değerlendirme metrikleri (öneri B8). [HAZIR]

Kural: pozitif sınıf = 1 = kimlik avı. Eşik varsayılan 0.5; eşik seçilecekse
YALNIZCA doğrulama kümesinde seçilir, test kümesine aynen uygulanır.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_report_dict(y_true, prob_phish, threshold: float = 0.5) -> dict:
    """y_true: 0/1 etiketler, prob_phish: kimlik avı olasılıkları (0-1).

    Döndürür: macro_f1 (ana metrik), phish_precision/recall/f1, pr_auc, roc_auc,
    fpr (meşruya yanlış alarm oranı), fnr, accuracy, confusion (tn, fp, fn, tp).
    """
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob_phish, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "phish_precision": precision_score(y_true, y_pred, zero_division=0),
        "phish_recall": recall_score(y_true, y_pred, zero_division=0),
        "phish_f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, prob) if both else float("nan"),
        "roc_auc": roc_auc_score(y_true, prob) if both else float("nan"),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
        "accuracy": (tp + tn) / len(y_true),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": threshold,
    }


def mean_std_table(runs: list[dict], keys=("macro_f1", "phish_recall", "fpr", "pr_auc")) -> dict:
    """3 tohumun sonuçlarını 'ortalama ± std' biçiminde özetler (öneri B8)."""
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=float)
        out[k] = f"{vals.mean():.4f} ± {vals.std(ddof=1) if len(vals) > 1 else 0:.4f}"
    return out
