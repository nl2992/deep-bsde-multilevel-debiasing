"""Sign-convention checks using closed-form solutions: EM residual at the exact (Y0, Z) must
shrink as the grid is refined. Wrong sign of f or wrong Z scaling makes it plateau."""
import math

import torch

from bsde_ml.estimators import em_loss_per_path
from bsde_ml.models import DeepBSDENet
from bsde_ml.problems import BSB, HJB


class ExactBSB(DeepBSDENet):
    def __init__(self, p):
        super().__init__(p.d, 4, 1, y0_init=p.exact_y0())
        self.p = p

    def z_fn(self, t, x):
        return self.p.exact_z(t, x)


def test_bsb_exact_solution_residual_shrinks():
    p = BSB(d=3)
    m = ExactBSB(p)
    gen = torch.Generator().manual_seed(0)
    res = []
    with torch.no_grad():
        for M in (8, 32, 128):
            dw = torch.randn(20000, M, p.d, generator=gen) * (p.T / M) ** 0.5
            res.append(em_loss_per_path(p, m, dw).mean().item())
    assert res[0] > res[1] > res[2]
    assert res[2] < 0.1 * res[0]
    # control: flipping the sign of f breaks it
    p.r = -p.r
    with torch.no_grad():
        dw = torch.randn(20000, 128, p.d, generator=gen) * (p.T / 128) ** 0.5
        assert em_loss_per_path(p, m, dw).mean().item() > 5 * res[2]


def test_hjb_reference_value_and_shapes():
    p = HJB(d=4)
    y0 = p.exact_y0(n=200_000, chunk=100_000)
    assert math.isfinite(y0) and 0 < y0 < 3
    x = torch.randn(5, 4)
    assert p.f(0.0, x, torch.zeros(5), x).shape == (5,) and p.g(x).shape == (5,)
