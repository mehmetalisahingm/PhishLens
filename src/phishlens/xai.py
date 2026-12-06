"""Açıklanabilirlik (öneri B10). [SORUMLU: Utku — U-12, U-13, U-14]"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def char_attributions_ig(model, ids: torch.Tensor, target: int = 1, n_steps: int = 50) -> np.ndarray:
    """U-12. Captum LayerIntegratedGradients'ı modelin embedding katmanına uygula.
    ids: (1, max_len). Baseline: tamamen PAD (0) dizisi.
    Döndür: (max_len,) karakter başına katkı (embedding boyutu üzerinden toplanmış).

    Katkılar target sınıfının LOGIT'ine göredir (softmax öncesi); toplamları yaklaşık
    logit(ids) - logit(PAD dizisi) eder (IG'nin tamlık özelliği). PAD konumlarında girdi
    baseline ile aynı olduğu için katkı tam 0'dır.
    """
    from captum.attr import LayerIntegratedGradients  # yalnızca burada gerekli; CI'da captum kurulu değil

    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    if ids.shape[0] != 1:
        raise ValueError(f"Tek URL bekleniyor, gelen boyut: {tuple(ids.shape)}")
    model.eval()                                   # Dropout/BatchNorm açıklama sırasında sabit kalsın
    device = next(model.parameters()).device
    ids = ids.to(device=device, dtype=torch.long)
    embedding = next(m for m in model.modules() if isinstance(m, nn.Embedding))
    lig = LayerIntegratedGradients(model, embedding)
    attr = lig.attribute(ids, baselines=torch.zeros_like(ids), target=target, n_steps=n_steps)
    return attr.sum(dim=-1).squeeze(0).detach().cpu().numpy()   # (1, L, E) → (L,)


def grad_cam_1d(model, ids: torch.Tensor, target: int = 1) -> np.ndarray:
    """U-13. Son evrişim katmanında 1B Grad-CAM (model.last_conv_layers()).
    Kanal ağırlığı = gradyanların zaman ekseni ortalaması; harita = ReLU(Σ ağırlık·aktivasyon),
    max_len'e doğrusal enterpolasyon, [0, 1]'e normalize. Döndür: (max_len,)."""
    raise NotImplementedError("U-13: grad_cam_1d")


def render_html(url: str, scores: np.ndarray, mask_domain: bool = True) -> str:
    """U-14. URL karakterlerini katkıya göre renklendiren küçük bir HTML parçası.
    mask_domain=True: rapor/sunumda gerçek saldırı alan adı maskelenir (etik, öneri B5)."""
    raise NotImplementedError("U-14: render_html")
