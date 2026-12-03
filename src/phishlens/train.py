"""Veri yükleyici ve eğitim döngüsü. [SORUMLU: Utku — U-03, U-04, U-05]

Öneri metninde "eğitim döngüsü ekip tarafından yazılacak" dedik: bu dosya o söz.
Testler: tests/test_train.py (küçük sentetik veride kaybın düştüğünü kontrol eder).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class URLDataset(Dataset):
    """U-03. (encoded_ids, labels) → __getitem__: (LongTensor[max_len], LongTensor skaler).

    encoded_ids: CharVocab.encode_batch çıktısı (list[list[int]] veya np.ndarray).
    """

    def __init__(self, encoded_ids, labels):
        self.x = torch.as_tensor(np.asarray(encoded_ids), dtype=torch.long)
        self.y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
        if len(self.x) != len(self.y):
            raise ValueError(f"URL sayısı ({len(self.x)}) ile etiket sayısı ({len(self.y)}) farklı")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int = 42,
                num_workers: int = 0) -> DataLoader:
    """[HAZIR] Tekrarlanabilir karıştırma için tohumlu generator."""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=num_workers)


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device) -> tuple[np.ndarray, np.ndarray]:
    """U-05. Tüm loader için (y_true, kimlik_avı_olasılığı) döndürür.
    model.eval() unutmayın; olasılık = softmax(logit)[:, 1]."""
    raise NotImplementedError("U-05: predict_proba")


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                cfg: dict, device, ckpt_path: str | Path, loss_fn=None,
                teacher: nn.Module | None = None) -> dict:
    """U-04. Genel eğitim döngüsü (öğretmen, öğrenci ve damıtma bunu kullanır).

      - Optimizer: AdamW(lr=cfg['train']['lr'], weight_decay=cfg['train']['weight_decay'])
      - Her epoch: train → val üzerinde predict_proba → metrics.classification_report_dict
      - Erken durdurma: val macro_f1 'patience' epoch iyileşmezse dur.
      - En iyi val macro_f1'deki ağırlıkları ckpt_path'e kaydet; sonunda modele geri yükle.
      - loss_fn None ise nn.CrossEntropyLoss(). Damıtmada teacher verilir ve
        loss_fn(student_logits, teacher_logits, y) imzasıyla çağrılır (U-06/U-07).
        teacher.eval() ve torch.no_grad() altında çalıştırılmalı (öğretmen DONUK).
      - TEST KÜMESİNE BURADA ASLA DOKUNULMAZ.

    Döndürür: {"best_epoch", "best_val_macro_f1", "history": [ {epoch, train_loss, val_macro_f1}, ... ]}
    """
    raise NotImplementedError("U-04: train_model")
