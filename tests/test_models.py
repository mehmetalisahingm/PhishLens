"""M-06 ve U-02 kabul testleri. Beklenen sayılar öneri B6'daki hesaptan (vocab = 100)."""
import pytest
import torch

from phishlens.models import (StudentCNN, TeacherCNN, TeacherGRU, TeacherTransformer, build_model,
                              model_kind)
from phishlens.utils import count_parameters, load_config

V, L, B = 100, 256, 4


def test_teacher_shape_and_params():
    m = TeacherCNN(V)
    out = m(torch.randint(0, V, (B, L)))
    assert out.shape == (B, 2)
    assert 110_000 <= count_parameters(m) <= 120_000, count_parameters(m)   # hesap: 115 330


def test_student_shape_and_params():
    m = StudentCNN(V)
    out = m(torch.randint(0, V, (B, L)))
    assert out.shape == (B, 2)
    assert 11_000 <= count_parameters(m) <= 14_000, count_parameters(m)     # hesap: 12 546


def test_student_at_least_70_percent_smaller():
    assert count_parameters(StudentCNN(V)) <= 0.30 * count_parameters(TeacherCNN(V))


def test_padding_embedding_is_zero():
    for m in (TeacherCNN(V), StudentCNN(V)):
        emb = next(x for x in m.modules() if isinstance(x, torch.nn.Embedding))
        assert emb.padding_idx == 0


def test_works_with_short_max_len():
    for m in (TeacherCNN(V), StudentCNN(V)):
        assert m(torch.randint(0, V, (2, 128))).shape == (2, 2)   # E4


@pytest.mark.parametrize("cls", [TeacherGRU, TeacherTransformer])
def test_other_teachers(cls):
    torch.manual_seed(0)
    m = cls(V).eval()
    assert 90_000 <= count_parameters(m) <= 125_000, count_parameters(m)   # CNN öğretmenle aynı mertebe
    x = torch.randint(1, V, (B, L)); x[0, 40:] = 0; x[1, 90:] = 0; x[2] = 0   # farklı uzunluklar + tamamı dolgu
    out = m(x)
    assert out.shape == (B, 2) and torch.isfinite(out).all()
    assert m(x[:, :128]).shape == (B, 2)
    # dolgu miktarı ve batch'teki diğer URL'ler sonucu değiştirmemeli
    assert torch.allclose(m(x[:1, :64]), out[:1], atol=1e-5)
    m.train()(x).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_build_model_and_model_kind():
    cfg = load_config()
    for kind, cls in [("teacher", TeacherCNN), ("teacher_gru", TeacherGRU),
                      ("teacher_transformer", TeacherTransformer), ("student", StudentCNN)]:
        assert model_kind(kind) == kind and type(build_model(kind, V, cfg)) is cls
    assert model_kind("distilled") == "student"
