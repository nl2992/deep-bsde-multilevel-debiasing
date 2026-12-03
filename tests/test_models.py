import torch

from bsde_ml.models import DeepBSDENet


def test_shapes():
    m = DeepBSDENet(7, 8, 2)
    assert m.z_fn(0.3, torch.randn(5, 7)).shape == (5, 7)
    assert m.y0.shape == ()


def test_milstein_terms_match_jacobian():
    from bsde_ml.estimators import _z_jacobian

    torch.manual_seed(0)
    m = DeepBSDENet(4, 8, 2)
    x, sig, dw = torch.randn(6, 4), torch.rand(6, 4) + 0.5, torch.randn(6, 4)
    a, tr = m.milstein_y_terms(0.3, x, sig, dw)
    J = _z_jacobian(m, 0.3, x)
    assert torch.allclose(a, torch.einsum("nji,ni,ni,nj->n", J, sig, dw, dw), atol=1e-5)
    assert torch.allclose(tr, torch.einsum("nii,ni->n", J, sig), atol=1e-5)
