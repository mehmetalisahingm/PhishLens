"""Hazır altyapı testleri (metrics, efficiency, utils). Bunlar baştan yeşil olmalı."""
import numpy as np
import torch

from phishlens.efficiency import efficiency_report
from phishlens.metrics import classification_report_dict, mean_std_table
from phishlens.utils import load_config, set_seed


def test_metrics_perfect_and_fpr():
    r = classification_report_dict([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8])
    assert r["macro_f1"] == 1.0 and r["fpr"] == 0.0 and r["confusion"]["tp"] == 2
    r = classification_report_dict([0, 0, 1, 1], [0.9, 0.2, 0.9, 0.8])
    assert r["fpr"] == 0.5 and r["phish_recall"] == 1.0


def test_mean_std_table():
    t = mean_std_table([{"macro_f1": 0.9, "phish_recall": 1, "fpr": 0, "pr_auc": 1}] * 3)
    assert t["macro_f1"].startswith("0.9000 ± 0.0000")


def test_efficiency_report_runs():
    m = torch.nn.Sequential(torch.nn.Embedding(10, 4), torch.nn.Flatten(), torch.nn.Linear(4 * 8, 2))
    r = efficiency_report(m, max_len=8, vocab_size=10, warmup=2, repeats=5)
    assert r["params"] == 10 * 4 + 32 * 2 + 2 and r["cpu_ms_per_url"] > 0


def test_config_and_seed():
    cfg = load_config("configs/default.yaml", **{"distill.temperature": 2.0})
    assert cfg["distill"]["temperature"] == 2.0 and cfg["data"]["max_len"] == 256
    set_seed(1); a = np.random.rand(); set_seed(1)
    assert a == np.random.rand()
