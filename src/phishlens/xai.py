"""Açıklanabilirlik (öneri B10). [SORUMLU: Utku — U-12, U-13, U-14]"""
from __future__ import annotations

import numpy as np
import torch


def char_attributions_ig(model, ids: torch.Tensor, target: int = 1, n_steps: int = 50) -> np.ndarray:
    """U-12. Captum LayerIntegratedGradients'ı modelin embedding katmanına uygula.
    ids: (1, max_len). Baseline: tamamen PAD (0) dizisi.
    Döndür: (max_len,) karakter başına katkı (embedding boyutu üzerinden toplanmış).
    """
    raise NotImplementedError("U-12: char_attributions_ig")


def grad_cam_1d(model, ids: torch.Tensor, target: int = 1) -> np.ndarray:
    """U-13. Son evrişim katmanında 1B Grad-CAM (model.last_conv_layers()).
    Kanal ağırlığı = gradyanların zaman ekseni ortalaması; harita = ReLU(Σ ağırlık·aktivasyon),
    max_len'e doğrusal enterpolasyon, [0, 1]'e normalize. Döndür: (max_len,)."""
    raise NotImplementedError("U-13: grad_cam_1d")


def render_html(url: str, scores: np.ndarray, mask_domain: bool = True) -> str:
    """U-14. URL karakterlerini katkıya göre renklendiren küçük bir HTML parçası.
    mask_domain=True: rapor/sunumda gerçek saldırı alan adı maskelenir (etik, öneri B5)."""
    raise NotImplementedError("U-14: render_html")
