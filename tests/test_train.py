"""U-03, U-04, U-05 kabul testleri: küçük sentetik bir görevde öğrenebiliyor mu?
Görev: içinde 'z' geçen dizi = 1. StudentCNN (U-02) yazılmadıysa atlanır."""
import torch

from phishlens.models import StudentCNN
from phishlens.train import URLDataset, make_loader, predict_proba, train_model
from phishlens.utils import load_config, set_seed


def toy(n=600, L=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(2, 20, (n, L), generator=g)
    y = (torch.rand(n, generator=g) < 0.5).long()
    pos = torch.randint(0, L, (n,), generator=g)
    x[y == 1, pos[y == 1]] = 25          # 'z' karakteri
    return x.tolist(), y.tolist()


def test_dataset_items():
    ds = URLDataset(*toy(10))
    assert len(ds) == 10
    xi, yi = ds[0]
    assert xi.dtype == torch.long and xi.shape == (32,) and yi.dtype == torch.long


def test_training_learns_toy_task(tmp_path):
    set_seed(0)
    cfg = load_config("configs/default.yaml", **{"train.max_epochs": 15, "train.patience": 5})
    tr, va = URLDataset(*toy(600, seed=1)), URLDataset(*toy(200, seed=2))
    model = StudentCNN(vocab_size=30)
    res = train_model(model, make_loader(tr, 64, True), make_loader(va, 128, False), cfg,
                      torch.device("cpu"), tmp_path / "best.pt")
    assert res["best_val_macro_f1"] > 0.9
    assert (tmp_path / "best.pt").exists()
    y, p = predict_proba(model, make_loader(va, 128, False), torch.device("cpu"))
    assert len(y) == len(p) == 200 and ((p >= 0) & (p <= 1)).all()
