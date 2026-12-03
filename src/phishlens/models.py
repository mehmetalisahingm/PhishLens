"""Öğretmen ve öğrenci 1B CNN'ler (öneri B6). [SORUMLU: Mehmet — M-06 TeacherCNN, Utku — U-02 StudentCNN]

İkisi de girdi olarak (B, max_len) boyutlu long tensör alır ve (B, 2) LOGIT döndürür
(softmax YOK; CrossEntropyLoss ve damıtma kaybı logit bekler).
Embedding'de padding_idx=0 kullanın.

Testler: tests/test_models.py (çıktı boyutu + parametre sayısı aralıkları)
Beklenen parametre (vocab_size = 100): öğretmen ≈ 115 bin, öğrenci ≈ 12 bin.
"""
from __future__ import annotations

import torch
from torch import nn


class TeacherCNN(nn.Module):
    """M-06. Embedding(vocab, 32) → paralel 3 dal [Conv1d(32→128, k) + BatchNorm1d + ReLU
    + global max pooling], k ∈ {3, 5, 7} → birleştir (384) → Linear(384→128) + ReLU
    + Dropout(0.3) → Linear(128→2).

    Not: Conv1d (B, C, L) bekler, Embedding (B, L, C) verir → transpose(1, 2).
    """

    def __init__(self, vocab_size: int, embed_dim: int = 32, kernel_sizes=(3, 5, 7),
                 channels: int = 128, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        raise NotImplementedError("M-06: TeacherCNN.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("M-06: TeacherCNN.forward")

    def last_conv_layers(self) -> list[nn.Module]:
        """1B Grad-CAM için son evrişim katman(lar)ı (U-13 kullanacak)."""
        raise NotImplementedError("M-06")


class StudentCNN(nn.Module):
    """U-02. Embedding(vocab, 16) → Conv1d(16→32, k=5) + ReLU → Conv1d(32→64, k=3) + ReLU
    → global max pooling → Linear(64→32) + ReLU → Linear(32→2).
    """

    def __init__(self, vocab_size: int, embed_dim: int = 16, conv1_channels: int = 32,
                 conv1_kernel: int = 5, conv2_channels: int = 64, conv2_kernel: int = 3,
                 hidden: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # padding=k//2: dizi uzunluğu korunur, Grad-CAM konumları karakterlerle hizalı kalır
        self.conv1 = nn.Conv1d(embed_dim, conv1_channels, conv1_kernel, padding=conv1_kernel // 2)
        self.conv2 = nn.Conv1d(conv1_channels, conv2_channels, conv2_kernel, padding=conv2_kernel // 2)
        self.fc1 = nn.Linear(conv2_channels, hidden)
        self.fc2 = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x).transpose(1, 2)      # (B, L, C) → (B, C, L)
        h = torch.relu(self.conv1(h))
        h = torch.relu(self.conv2(h))
        h = h.amax(dim=2)                          # global max pooling → (B, C)
        return self.fc2(torch.relu(self.fc1(h)))

    def last_conv_layers(self) -> list[nn.Module]:
        return [self.conv2]


def build_model(kind: str, vocab_size: int, cfg: dict) -> nn.Module:
    """[HAZIR] kind ∈ {'teacher', 'student'}; mimari ayarları configs/default.yaml'dan."""
    if kind == "teacher":
        c = cfg["teacher"]
        return TeacherCNN(vocab_size, c["embed_dim"], tuple(c["kernel_sizes"]),
                          c["channels"], c["hidden"], c["dropout"])
    if kind == "student":
        return StudentCNN(vocab_size, **cfg["student"])
    raise ValueError(kind)
