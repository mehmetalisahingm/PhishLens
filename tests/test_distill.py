"""U-06 kabul testleri."""
import torch
import torch.nn.functional as F

from phishlens.distill import distillation_loss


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
