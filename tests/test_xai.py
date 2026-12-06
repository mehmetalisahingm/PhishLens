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
