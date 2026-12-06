"""Açıklanabilirlik (öneri B10). [SORUMLU: Utku — U-12, U-13, U-14]"""
from __future__ import annotations

import html

import numpy as np
import torch
import torch.nn.functional as F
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
    max_len'e doğrusal enterpolasyon, [0, 1]'e normalize. Döndür: (max_len,).

    Birden çok katman (öğretmenin k = 3, 5, 7 dalları) varsa her dalın haritası max_len'e
    getirilip toplanır, sonra normalize edilir. Grad-CAM yalnızca target yönündeki
    (pozitif) kanıtı gösterir; IG'nin aksine işaretli değildir.
    """
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    if ids.shape[0] != 1:
        raise ValueError(f"Tek URL bekleniyor, gelen boyut: {tuple(ids.shape)}")
    model.eval()
    device = next(model.parameters()).device
    ids = ids.to(device=device, dtype=torch.long)
    max_len = ids.shape[1]

    acts: list[torch.Tensor] = []

    def keep(_module, _inp, out):
        # Çıktıyı grafiğin yaprağı yapıp sakla: model donuk olsa da (requires_grad=False)
        # bu aktivasyona göre gradyan alınabilir. Sonraki katmanlar bu tensörden devam eder.
        out = out.detach().requires_grad_(True)
        acts.append(out)
        return out

    hooks = [layer.register_forward_hook(keep) for layer in model.last_conv_layers()]
    try:
        with torch.enable_grad():
            logit = model(ids)[0, target]
            grads = torch.autograd.grad(logit, acts)   # parametre gradyanlarına dokunmaz
    finally:
        for h in hooks:
            h.remove()

    cam = torch.zeros(max_len, device=device)
    for a, g in zip(acts, grads):                  # a, g: (1, C, L')
        w = g.mean(dim=2, keepdim=True)            # kanal ağırlığı: zaman ekseni ortalaması
        m = torch.relu((w * a).sum(dim=1, keepdim=True))       # (1, 1, L')
        if m.shape[-1] != max_len:
            m = F.interpolate(m, size=max_len, mode="linear", align_corners=False)
        cam += m.view(-1)
    cam = cam.detach()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.cpu().numpy()


def render_html(url: str, scores: np.ndarray, mask_domain: bool = True) -> str:
    """U-14. URL karakterlerini katkıya göre renklendiren küçük bir HTML parçası.
    mask_domain=True: rapor/sunumda gerçek saldırı alan adı maskelenir (etik, öneri B5).

    - scores: (max_len,) karakter başına katkı (IG: işaretli, Grad-CAM: [0, 1]). URL
      max_len'den uzunsa yalnızca modelin gördüğü ilk len(scores) karakter gösterilir.
    - Renk: pozitif (target yönünde) kırmızı, negatif mavi; yoğunluk |skor| / max|skor|.
    - Maskeleme: host'taki her karakter "•" olur; baştaki "www." ve noktalar korunur
      (alan adının yapısı ve "www." kısa yolu görünür kalır). Şema ve yol açık kalır.
      Konumlar değişmez, böylece renkler doğru karaktere düşer.
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)
    n = min(len(url), len(scores))
    text, s = url[:n], scores[:n]
    if mask_domain:
        text = _mask_host(text)

    peak = float(np.max(np.abs(s))) if n else 0.0
    spans = []
    for ch, v in zip(text, s):
        a = abs(v) / peak if peak > 0 else 0.0
        rgb = "220,38,38" if v > 0 else "37,99,235"
        spans.append(
            f'<span style="background:rgba({rgb},{a:.2f})" title="{v:+.3f}">{html.escape(ch)}</span>'
        )
    return '<span style="font-family:monospace;white-space:pre">' + "".join(spans) + "</span>"


def _mask_host(url: str) -> str:
    """Host karakterlerini "•" ile değiştir; "www." öneki ve noktalar kalır. Uzunluk değişmez."""
    start = url.find("://")
    start = start + 3 if start >= 0 else 0
    end = start
    while end < len(url) and url[end] not in "/?#":
        end += 1
    keep = 4 if url[start:start + 4].lower() == "www." else 0
    host = url[start + keep:end]
    masked = "".join(c if c == "." else "•" for c in host)
    return url[:start + keep] + masked + url[end:]
