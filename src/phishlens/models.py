
"""TeacherCNN ve StudentCNN modelleri."""

from __future__ import annotations

import torch
from torch import nn


# =====================================================
# M-06 - TEACHER CNN (MEHMET)
# =====================================================

class TeacherCNN(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        kernel_sizes=(3, 5, 7),
        channels: int = 128,
        hidden: int = 128,
        dropout: float = 0.3
    ):
        super().__init__()

        # Karakter embedding katmani
        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        # Paralel convolution katmanlari
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embed_dim,
                out_channels=channels,
                kernel_size=k,
                padding=k // 2
            )
            for k in kernel_sizes
        ])

        # Batch normalization
        self.norms = nn.ModuleList([
            nn.BatchNorm1d(channels)
            for _ in kernel_sizes
        ])

        # Fully connected katman
        self.fc1 = nn.Linear(
            channels * len(kernel_sizes),
            hidden
        )

        self.dropout = nn.Dropout(dropout)

        # Iki sinif: mesru ve phishing
        self.fc2 = nn.Linear(hidden, 2)

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        # (B, L) -> (B, L, C)
        h = self.embedding(x)

        # Conv1D icin (B, C, L)
        h = h.transpose(1, 2)

        features = []

        # Paralel CNN dallari
        for conv, norm in zip(
            self.convs,
            self.norms
        ):
            z = conv(h)

            z = norm(z)

            z = torch.relu(z)

            # Global max pooling
            z = z.amax(dim=2)

            features.append(z)

        # 128 + 128 + 128 = 384
        h = torch.cat(features, dim=1)

        # Fully connected
        h = torch.relu(self.fc1(h))

        h = self.dropout(h)

        # Softmax yok, logit donduruyoruz
        return self.fc2(h)

    def last_conv_layers(self) -> list[nn.Module]:

        # Grad-CAM icin evrisim katmanlari
        return list(self.convs)


# =====================================================
# U-02 - STUDENT CNN (UTKU)
# =====================================================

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
        h = self.embedding(x).transpose(1, 2)
        h = torch.relu(self.conv1(h))
        h = torch.relu(self.conv2(h))
        h = h.amax(dim=2)
        return self.fc2(torch.relu(self.fc1(h)))

    def last_conv_layers(self) -> list[nn.Module]:
        return [self.conv2]


# =====================================================
# MODEL OLUSTURUCU
# =====================================================

def build_model(
    kind: str,
    vocab_size: int,
    cfg: dict
) -> nn.Module:

    if kind == "teacher":

        c = cfg["teacher"]

        return TeacherCNN(
            vocab_size,
            c["embed_dim"],
            tuple(c["kernel_sizes"]),
            c["channels"],
            c["hidden"],
            c["dropout"]
        )

    if kind == "student":

        return StudentCNN(
            vocab_size,
            **cfg["student"]
        )

    raise ValueError(kind)
