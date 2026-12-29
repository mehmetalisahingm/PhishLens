
"""Öğretmen (CNN, GRU, Transformer) ve öğrenci (StudentCNN) modelleri."""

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
# FARKLI YAPIDA OGRETMENLER (cok ogretmenli damitma)
# =====================================================
# Girdi ve cikti TeacherCNN ile ayni: (B, L) karakter id -> (B, 2) logit.

def _trim_padding(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sağdaki dolguyu batch'teki en uzun URL'ye kadar kırpar. Döndürür: (x, uzunluklar, gerçek karakter maskesi).
    Tamamı dolgu olan satırın uzunluğu 1 sayılır; yoksa GRU hata, dikkat katmanı NaN verir."""
    pos = torch.arange(1, x.size(1) + 1, device=x.device)
    lengths = ((x != 0) * pos).amax(dim=1).clamp(min=1)
    x = x[:, :int(lengths.max())]
    return x, lengths, pos[:x.size(1)] <= lengths.unsqueeze(1)


def _masked_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, L, C) üzerinde dolgu konumlarını saymadan global max pooling."""
    return h.masked_fill(~mask.unsqueeze(-1), float("-inf")).amax(dim=1)


class TeacherGRU(nn.Module):
    """URL'yi iki yönde sırayla okur; CNN'in görmediği karakter sırasını ve uzun bağlamı taşır."""

    def __init__(self, vocab_size: int, embed_dim: int = 32, gru_hidden: int = 96,
                 hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, gru_hidden, batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(2 * gru_hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, lengths, mask = _trim_padding(x)
        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(x), lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        h, _ = nn.utils.rnn.pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=x.size(1))
        h = _masked_max(h, mask)
        return self.fc2(self.dropout(torch.relu(self.fc1(h))))


class TeacherTransformer(nn.Module):
    """Dikkat (attention) ile URL'nin uzak parçalarını doğrudan ilişkilendirir (ör. alan adı ile yol)."""

    def __init__(self, vocab_size: int, max_len: int = 256, d_model: int = 64, heads: int = 4,
                 layers: int = 2, ff: int = 128, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        self.fc1 = nn.Linear(d_model, hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _, mask = _trim_padding(x)
        h = self.embedding(x) + self.position(torch.arange(x.size(1), device=x.device))
        h = self.encoder(h, src_key_padding_mask=~mask)
        h = _masked_max(h, mask)
        return self.fc2(self.dropout(torch.relu(self.fc1(h))))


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

TEACHER_KINDS = {"teacher": "cnn", "teacher_gru": "gru", "teacher_transformer": "transformer"}


def model_kind(result_model: str) -> str:
    """result.json'daki "model" alanı -> build_model türü (damıtılmış koşular da öğrenci mimarisidir)."""
    return result_model if result_model in TEACHER_KINDS else "student"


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

    if kind == "teacher_gru":

        return TeacherGRU(
            vocab_size,
            **cfg["teacher_gru"]
        )

    if kind == "teacher_transformer":

        return TeacherTransformer(
            vocab_size,
            max_len=cfg["data"]["max_len"],
            **cfg["teacher_transformer"]
        )

    if kind == "student":

        return StudentCNN(
            vocab_size,
            **cfg["student"]
        )

    raise ValueError(kind)
