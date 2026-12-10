"""Ortak yardımcılar: tohum sabitleme, config okuma, cihaz seçimi. [HAZIR]"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Python, NumPy ve PyTorch tohumlarını sabitler (tekrarlanabilirlik, şablon A6)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str | Path = "configs/default.yaml", **overrides: Any) -> dict:
    """YAML config'i okur. overrides ile nokta yolu verilen alanlar ezilir:
    load_config(**{"distill.temperature": 2.0})"""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for dotted, value in overrides.items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return cfg


def resolve_split_file(path: str | Path, data_dir: str | Path = "data/processed") -> Path:
    """result.json'daki bölme dosyası yolunu bu bilgisayarda bulur.

    Koşu başka bir bilgisayarda mutlak yolla eğitildiyse (ör. C:/Users/<kişi>/.../split_random.parquet)
    o yol burada yoktur; bu durumda aynı adlı dosya `data_dir` altında aranır. İkisi de yoksa hata verir.
    """
    p = Path(path)
    if p.exists():
        return p
    local = Path(data_dir) / Path(str(path).replace("\\", "/")).name
    if local.exists():
        return local
    raise FileNotFoundError(f"Bölme dosyası bulunamadı: {path} (denenen: {local})")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
