import numpy as np
import pytest
import torch

from bsde_ml.estimators import (
    LevelSampler,
    coupled_difference_per_path,
    em_loss_per_path,
    level_loss,
    mlmc_loss,
    mlmc_single_term,
    mlmc_telescoping_sum,
)
from bsde_ml.models import DeepBSDENet
from bsde_ml.problems import Toy1D


def test_sampler_pmf_and_tail():
    s = LevelSampler(5, r=1.3)
    assert s.q.sum() == pytest.approx(1.0)
    assert s.tail[0] == pytest.approx(1.0)
    assert np.allclose(s.tail[:-1] - s.tail[1:], s.q[:-1])


def test_exact_enumeration_unbiasedness_forms():
    """No sampling: expectation computed exactly over N. Both correct forms telescope to L_Lmax;
    the loss formula as printed in the report (indicator / tail) does not."""
    s = LevelSampler(6, r=1.0)
    L = np.array([3.0, 2.1, 1.7, 1.5, 1.42, 1.38, 1.36])  # arbitrary L_0..L_6
    deltas = np.diff(L, prepend=0.0)
    target = L[-1]
    e_sum = sum(s.q[N] * mlmc_telescoping_sum(deltas, N, s.tail) for N in range(7))
    e_single = sum(s.q[N] * mlmc_single_term(deltas, N, s.q) for N in range(7))
    e_report = sum(s.q[N] * (deltas[0] + (deltas[N] / s.tail[N] if N >= 1 else 0.0)) for N in range(7))
    assert e_sum == pytest.approx(target)
    assert e_single == pytest.approx(target)
    assert abs(e_report - target) > 0.1  # biased


def test_coupling_reduces_variance():
    torch.manual_seed(0)
    p, m = Toy1D(), DeepBSDENet(1, 16)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        coupled = coupled_difference_per_path(p, m, 20000, 2, 3, gen)
        ind = em_loss_per_path(p, m, torch.randn(20000, 16, 1, generator=gen) * (1 / 16) ** 0.5) - em_loss_per_path(
            p, m, torch.randn(20000, 8, 1, generator=gen) * (1 / 8) ** 0.5
        )
    assert coupled.var() < 0.5 * ind.var()


@pytest.mark.parametrize("mode", ["sum", "single"])
def test_mlmc_unbiased_for_capped_level_loss_and_grad(mode):
    """E[mlmc estimate] = L_{Lmax}: check loss value and dL/dy0 against a fine-grid reference (4.5 SE)."""
    torch.manual_seed(0)
    p, m = Toy1D(), DeepBSDENet(1, 16, y0_init=1.0)
    base, Lmax = 2, 3
    s = LevelSampler(Lmax, r=1.0)
    rng, gen = np.random.default_rng(0), torch.Generator().manual_seed(0)
    R = 4000
    vals, grads = [], []
    for _ in range(R):
        m.zero_grad()
        loss, _ = mlmc_loss(p, m, s, 128, base, rng, gen, mode)
        loss.backward()
        vals.append(loss.item()), grads.append(m.y0.grad.item())
    vals, grads = np.array(vals), np.array(grads)
    # reference: plain EM at level Lmax, many paths, independent chunks for an SE
    ref_v, ref_g = [], []
    for _ in range(20):
        m.zero_grad()
        loss = level_loss(p, m, 20000, base * 2**Lmax, gen)
        loss.backward()
        ref_v.append(loss.item())
        ref_g.append(m.y0.grad.item())
    for est, ref in ((vals, np.array(ref_v)), (grads, np.array(ref_g))):
        se = np.hypot(est.std(ddof=1) / np.sqrt(len(est)), ref.std(ddof=1) / np.sqrt(len(ref)))
        assert abs(est.mean() - ref.mean()) < 4.5 * se


def test_milstein_raises_variance_decay_on_toy():
    """beta ~ 1 for Euler vs ~ 2 for Milstein (X and Y) on the 1-D toy: compare level-5 variances."""
    torch.manual_seed(0)
    p, m = Toy1D(), DeepBSDENet(1, 16, y0_init=1.0)
    v = {}
    with torch.no_grad():
        for sch in ("euler", "milstein"):
            gen = torch.Generator().manual_seed(2)
            v[sch] = coupled_difference_per_path(p, m, 8000, 2, 5, gen, sch).var().item()
    assert v["milstein"] < 0.05 * v["euler"]
