"""Bilgi damıtma kaybı (Hinton vd., 2015; öneri B6). [SORUMLU: Utku — U-06]

L = (1 - α) · CE(y, z_s) + α · T² · KL( softmax(z_t / T) ‖ softmax(z_s / T) )

Testler: tests/test_distill.py
  - α = 0 iken sonuç tam olarak düz çapraz entropiye eşit olmalı.
  - Öğrenci logitleri öğretmeninkilerle aynıysa KL terimi 0 olmalı.
  - Kayıp negatif olmamalı ve öğrenci logitlerine göre türevlenebilir olmalı.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                      targets: torch.Tensor, temperature: float = 4.0,
                      alpha: float = 0.5) -> torch.Tensor:
    """U-06. Batch ortalaması skaler kayıp döndürür.

    İpucu: F.kl_div(F.log_softmax(z_s / T, dim=1), F.softmax(z_t / T, dim=1),
    reduction="batchmean"). Argüman sırasına dikkat: ilk argüman LOG olasılık.
    T² çarpanı neden var? Raporda tek cümleyle açıklayın (gradyan ölçeği 1/T² küçülür).
    """
    T = temperature
    ce = F.cross_entropy(student_logits, targets)
    soft_teacher = F.softmax(teacher_logits.detach() / T, dim=1)   # öğretmen donuk: gradyan almaz
    kl = F.kl_div(F.log_softmax(student_logits / T, dim=1), soft_teacher, reduction="batchmean")
    # T² çarpanı: yumuşak hedeflerin gradyanı 1/T² küçülür; bununla CE'ye denk ölçeğe gelir
    return (1 - alpha) * ce + alpha * T * T * kl


def make_distill_loss(temperature: float, alpha: float):
    """[HAZIR] train_model'e verilecek loss_fn(student_logits, teacher_logits, y)."""
    def _loss(s, t, y):
        return distillation_loss(s, t, y, temperature, alpha)
    return _loss
