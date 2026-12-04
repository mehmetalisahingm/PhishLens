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

from phishlens.metrics import classification_report_dict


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
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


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
    tc = cfg["train"]
    patience = int(tc["patience"])
    max_epochs = int(tc["max_epochs"])
    if patience < 1 or max_epochs < 1:
        raise ValueError("patience and max_epochs must be positive")
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.to(device)
    if teacher is not None:
        if loss_fn is None:
            raise ValueError("Distillation requires a loss function")
        if teacher is model:
            raise ValueError("Teacher must be a separate model")
        teacher.to(device).eval()
        teacher.requires_grad_(False)
    elif loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])

    history, best_epoch, best_f1 = [], 0, -1.0
    stale = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            if teacher is None:
                loss = loss_fn(logits, y)
            else:
                with torch.no_grad():
                    teacher_logits = teacher(x)
                loss = loss_fn(logits, teacher_logits, y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
        if not n:
            raise ValueError("Empty training loader")

        y_val, p_val = predict_proba(model, val_loader, device)
        f1 = float(classification_report_dict(y_val, p_val)["macro_f1"])
        history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": f1})
        print(f"Epoch {epoch}/{max_epochs} loss={total/n:.5f} val_macro_f1={f1:.5f}", flush=True)
        if f1 > best_f1:
            best_epoch, best_f1 = epoch, f1
            torch.save(model.state_dict(), ckpt_path)
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}", flush=True)
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "history": history}
