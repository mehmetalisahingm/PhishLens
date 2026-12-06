"""U-12 testleri: Layer Integrated Gradients (sentetik, eğitimsiz modelle)."""
import numpy as np
import pytest
import torch

pytest.importorskip("captum")  # CI captum kurmuyor; orada ATLANDI görünür

from phishlens.models import StudentCNN, TeacherCNN
from phishlens.xai import char_attributions_ig


def test_ig_shape_and_pad_zero():
    torch.manual_seed(0)
    for m in (StudentCNN(30), TeacherCNN(30)):
        ids = torch.randint(2, 30, (1, 64))
        ids[0, 40:] = 0                              # sondaki PAD
        a = char_attributions_ig(m, ids, target=1, n_steps=20)
        assert a.shape == (64,) and np.isfinite(a).all()
        assert np.all(a[40:] == 0)                   # PAD = baseline → katkı yok


def test_ig_completeness():
    torch.manual_seed(1)
    m = StudentCNN(30).eval()
    ids = torch.randint(2, 30, (1, 64))
    a = char_attributions_ig(m, ids, target=1, n_steps=200)
    with torch.no_grad():
        diff = (m(ids)[0, 1] - m(torch.zeros_like(ids))[0, 1]).item()
    assert abs(a.sum() - diff) < 1e-2 * max(1.0, abs(diff))


def test_ig_accepts_1d_input():
    m = StudentCNN(30)
    ids = torch.randint(2, 30, (64,))
    assert np.allclose(char_attributions_ig(m, ids, n_steps=10),
                       char_attributions_ig(m, ids.unsqueeze(0), n_steps=10))


# ---- U-13: grad_cam_1d ----
from phishlens.xai import grad_cam_1d  # noqa: E402


def test_gradcam_shape_range_both_models():
    torch.manual_seed(0)
    for m in (StudentCNN(30), TeacherCNN(30)):
        ids = torch.randint(2, 30, (1, 64))
        c = grad_cam_1d(m, ids, target=1)
        assert c.shape == (64,) and np.isfinite(c).all()
        assert c.min() >= 0 and c.max() <= 1 and (c.max() == 1 or c.max() == 0)


def test_gradcam_no_side_effects_on_frozen_model():
    m = TeacherCNN(30)
    m.requires_grad_(False)                          # damıtmadan sonraki donuk öğretmen gibi
    before = {k: v.clone() for k, v in m.state_dict().items()}
    grad_cam_1d(m, torch.randint(2, 30, (64,)))
    assert all(p.grad is None for p in m.parameters())
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items())
    assert not m._forward_hooks and all(not l._forward_hooks for l in m.last_conv_layers())


def test_gradcam_matches_manual_computation():
    torch.manual_seed(2)
    m = StudentCNN(30).eval()
    ids = torch.randint(2, 30, (1, 48))
    h = torch.relu(m.conv1(m.embedding(ids).transpose(1, 2)))
    a = m.conv2(h).detach().requires_grad_(True)
    logit = m.fc2(torch.relu(m.fc1(torch.relu(a).amax(dim=2))))[0, 1]
    g, = torch.autograd.grad(logit, a)
    ref = torch.relu((g.mean(2, keepdim=True) * a).sum(1)).view(-1).detach()
    ref = (ref / ref.max()).numpy() if ref.max() > 0 else ref.numpy()
    assert np.allclose(grad_cam_1d(m, ids), ref, atol=1e-6)
