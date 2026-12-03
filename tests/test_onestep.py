import math

import torch
from torch import nn

from bsde_ml.onestep import onestep_loss
from bsde_ml.problems import BSB


def test_unem_removes_one_step_bias_and_em_bias_does_not_shrink_with_dt():
    p = BSB(d=10)
    c = p.r + p.alpha**2

    class Exact(nn.Module):
        def forward(self, t, x):
            return math.exp(c * (p.T - t)) * (x**2).sum(-1)

    gen = torch.Generator().manual_seed(0)
    em = {N: sum(onestep_loss(p, Exact(), 512, N, "em", gen, lam=0.0).item() for _ in range(3)) / 3 for N in (5, 20)}
    un = sum(onestep_loss(p, Exact(), 512, 10, "unem", gen, lam=0.0).item() for _ in range(3)) / 3
    assert em[5] > 0.02 and em[20] > 0.02          # EM bias present...
    assert abs(em[20] - em[5]) < 0.5 * em[5]       # ...and not decaying with dt
    assert abs(un) < 0.1 * em[5]                   # Un-EM ~ unbiased


def test_heun_and_fspinn_have_small_bias_at_exact_solution():
    from bsde_ml.onestep import fs_pinn_loss, heun_loss

    p = BSB(d=4)
    c = p.r + p.alpha**2

    class Exact(nn.Module):
        def forward(self, t, x):
            return torch.exp(c * (p.T - torch.as_tensor(t, dtype=x.dtype))) * (x**2).sum(-1)

    gen = torch.Generator().manual_seed(0)
    em = onestep_loss(p, Exact(), 256, 10, "em", gen, lam=0.0).item()
    heun = {N: heun_loss(p, Exact(), 256, N, gen).item() for N in (5, 20)}
    fs = fs_pinn_loss(p, Exact(), 64, 5, gen).item()
    assert fs < 1e-8                    # residual of the exact solution is zero
    assert heun[5] < 0.25 * em          # Heun bias well below the EM bias
    assert heun[20] < 0.5 * heun[5]     # and it shrinks as dt -> 0


def test_per_step_shot_allocation_stays_unbiased_at_exact_solution():
    p = BSB(d=6)
    c = p.r + p.alpha**2

    class Exact(nn.Module):
        def forward(self, t, x):
            return torch.exp(c * (p.T - torch.as_tensor(t, dtype=x.dtype))) * (x**2).sum(-1)

    gen = torch.Generator().manual_seed(0)
    ms = [2, 3, 4, 5, 6, 7, 8, 9]
    vals = [onestep_loss(p, Exact(), 256, 8, "unem", gen, lam=0.0, ms=ms).item() for _ in range(6)]
    em = onestep_loss(p, Exact(), 256, 8, "em", gen, lam=0.0).item()
    assert abs(sum(vals) / len(vals)) < 0.1 * em
