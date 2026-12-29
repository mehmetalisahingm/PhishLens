"""U-06 kabul testleri ve çok öğretmenli damıtma."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from phishlens.distill import EnsembleTeacher, distillation_loss, make_distill_loss
from phishlens.models import StudentCNN, TeacherCNN, TeacherGRU, TeacherTransformer
from phishlens.train import train_model


def test_alpha_zero_is_plain_ce():
    torch.manual_seed(0)
    s, t, y = torch.randn(8, 2), torch.randn(8, 2), torch.randint(0, 2, (8,))
    assert torch.allclose(distillation_loss(s, t, y, 4.0, 0.0), F.cross_entropy(s, y), atol=1e-6)


def test_kl_zero_when_logits_equal():
    s = torch.randn(8, 2)
    y = torch.randint(0, 2, (8,))
    assert torch.allclose(distillation_loss(s, s.clone(), y, 3.0, 1.0), torch.tensor(0.0), atol=1e-6)


def test_t_squared_scaling():
    torch.manual_seed(1)
    s, t, y = torch.randn(16, 2), torch.randn(16, 2), torch.randint(0, 2, (16,))
    T = 2.0
    kl = F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction="batchmean")
    assert torch.allclose(distillation_loss(s, t, y, T, 1.0), T * T * kl, atol=1e-6)


def test_nonnegative_and_differentiable():
    s = torch.randn(8, 2, requires_grad=True)
    loss = distillation_loss(s, torch.randn(8, 2), torch.randint(0, 2, (8,)), 4.0, 0.5)
    assert loss.item() >= 0
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()


def _linears(n, seed=0):
    torch.manual_seed(seed)
    return [nn.Linear(4, 2) for _ in range(n)]


@pytest.mark.parametrize("T", [1.0, 4.0])
def test_ensemble_is_mean_probability(T):
    teachers, x = _linears(3), torch.randn(8, 4)
    out = EnsembleTeacher(teachers, T)(x)
    mean = torch.stack([F.softmax(t(x) / T, 1) for t in teachers]).mean(0)
    assert torch.allclose(F.softmax(out / T, 1), mean, atol=1e-6)


@pytest.mark.parametrize("n", [1, 3])
def test_ensemble_of_same_teacher_equals_single(n):
    t, x, y = _linears(1)[0], torch.randn(8, 4), torch.randint(0, 2, (8,))
    s = torch.randn(8, 2)
    one = distillation_loss(s, t(x), y, 2.0, 0.5)
    assert torch.allclose(distillation_loss(s, EnsembleTeacher([t] * n, 2.0)(x), y, 2.0, 0.5), one, atol=1e-6)


def test_ensemble_finite_with_overconfident_teachers():
    class Fixed(nn.Module):
        def __init__(self, z):
            super().__init__(); self.z = torch.tensor([z])

        def forward(self, x):
            return self.z.expand(len(x), -1)

    out = EnsembleTeacher([Fixed([500.0, -500.0]), Fixed([400.0, -400.0])], 1.0)(torch.zeros(3, 1))
    loss = distillation_loss(torch.randn(3, 2), out, torch.zeros(3, dtype=torch.long), 1.0, 0.5)
    assert torch.isfinite(out).all() and torch.isfinite(loss)


def test_ensemble_rejects_bad_input():
    with pytest.raises(ValueError):
        EnsembleTeacher([], 1.0)
    with pytest.raises(ValueError):
        EnsembleTeacher(_linears(1), 0.0)


def test_ensemble_teachers_stay_frozen_in_training(tmp_path):
    teachers, student = _linears(2), _linears(1, seed=5)[0]
    before = [t.weight.detach().clone() for t in teachers]
    s_before = student.weight.detach().clone()
    x, y = torch.randn(32, 4), torch.randint(0, 2, (32,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    cfg = {"train": {"lr": 0.01, "weight_decay": 0.0, "max_epochs": 2, "patience": 2}}
    train_model(student, loader, loader, cfg, "cpu", tmp_path / "best.pt",
                loss_fn=make_distill_loss(1.0, 0.5), teacher=EnsembleTeacher(teachers, 1.0))
    assert all(torch.equal(b, t.weight) and t.weight.grad is None for b, t in zip(before, teachers))
    assert not torch.equal(s_before, student.weight)


def test_mixed_architecture_ensemble():
    torch.manual_seed(0)
    teachers = [cls(50).eval() for cls in (TeacherCNN, TeacherGRU, TeacherTransformer)]
    x, y = torch.randint(1, 50, (6, 64)), torch.randint(0, 2, (6,))
    x[0, 20:] = 0
    with torch.no_grad():
        out = EnsembleTeacher(teachers, 2.0).eval()(x)
        mean = torch.stack([F.softmax(t(x) / 2.0, 1) for t in teachers]).mean(0)
    assert torch.allclose(F.softmax(out / 2.0, 1), mean, atol=1e-6)
    loss = distillation_loss(StudentCNN(50)(x), out, y, 2.0, 0.5)
    loss.backward()
    assert torch.isfinite(loss)
