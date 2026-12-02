"""Verimlilik ölçümleri (öneri B8 / E5). [HAZIR]

Adil kıyas için: aynı makine, CPU, batch = 1, ısınma sonrası medyan.
"""
from __future__ import annotations

import io
import statistics
import time

import torch

from .utils import count_parameters


def model_size_mb(model: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1024**2


@torch.no_grad()
def cpu_latency_ms(model: torch.nn.Module, max_len: int = 256, vocab_size: int = 100,
                   warmup: int = 50, repeats: int = 500, threads: int = 1) -> float:
    """Tek bir URL (batch = 1) için medyan çıkarım süresi, milisaniye."""
    torch.set_num_threads(threads)
    model = model.to("cpu").eval()
    x = torch.randint(1, vocab_size, (1, max_len))
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def efficiency_report(model: torch.nn.Module, **latency_kwargs) -> dict:
    return {
        "params": count_parameters(model),
        "size_mb": round(model_size_mb(model), 4),
        "cpu_ms_per_url": round(cpu_latency_ms(model, **latency_kwargs), 4),
    }
