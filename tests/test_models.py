"""M-06 ve U-02 kabul testleri. Beklenen sayılar öneri B6'daki hesaptan (vocab = 100)."""
import torch

from phishlens.models import StudentCNN, TeacherCNN
from phishlens.utils import count_parameters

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
