"""Euler-Maruyama BSDE loss and randomized multilevel (Rhee-Glynn) estimators.

Level l uses base_steps * 2**l time steps. L_l(theta) = E[(Y_T - g(X_T))^2] on that grid.
IMPORTANT: with a capped level distribution (max_level = Lmax) the estimators below are
unbiased for L_{Lmax}, NOT for the continuum loss L_inf. L_inf needs an uncapped tail and
beta > gamma (see docs/NOTES.md).
"""
import numpy as np
import torch


def _z_jacobian(model, t, x):
    """Per-sample J[n, j, i] = d Z_j / d x_i."""
    return torch.func.vmap(torch.func.jacrev(lambda xi: model.z_fn(t, xi[None])[0]))(x)


def em_loss_per_path(problem, model, dw, scheme="euler"):
    """Forward BSDE pass on increments dw of shape (n, M, d). Returns (n,) squared residuals.

    scheme: "euler" (EM); "milstein_x" (Milstein for X, Euler for Y);
    "milstein" (Milstein for X and Y; the Y correction 0.5*sum_ij sigma_i dZ_j/dx_i (dW_i dW_j - delta_ij dt)
    is exact only for commutative noise, e.g. d=1 or Z = sigma^T grad u with diagonal sigma).
    """
    n, M, d = dw.shape
    dt = problem.T / M
    x = problem.x0.to(dw).expand(n, d)
    y = model.y0.expand(n)
    for k in range(M):
        t = k * dt
        z = model.z_fn(t, x)
        dwk = dw[:, k]
        dy = -problem.f(t, x, y, z) * dt + (z * dwk).sum(1)
        dx = problem.mu(t, x) * dt + problem.sigma_dw(t, x, dwk)
        if scheme != "euler":
            dx = dx + 0.5 * problem.sigma_dsigma(t, x) * (dwk**2 - dt)
        if scheme == "milstein":
            sig = problem.sigma_dw(t, x, torch.ones_like(dwk))
            terms = getattr(model, "milstein_y_terms", None)
            terms = terms(t, x, sig, dwk) if terms else None
            if terms is None:  # generic fallback: full Jacobian
                J = _z_jacobian(model, t, x)
                terms = (
                    torch.einsum("nji,ni,ni,nj->n", J, sig, dwk, dwk),
                    torch.einsum("nii,ni->n", J, sig),
                )
            dy = dy + 0.5 * (terms[0] - dt * terms[1])
        y = y + dy
        x = x + dx
    return (y - problem.g(x)) ** 2


def _increments(problem, n, steps, gen, device):
    return torch.randn(n, steps, problem.d, generator=gen, device=device) * (problem.T / steps) ** 0.5


def level_loss(problem, model, n, steps, gen, scheme="euler"):
    """Plain EM loss at a fixed grid (the biased baseline)."""
    dw = _increments(problem, n, steps, gen, model.y0.device)
    return em_loss_per_path(problem, model, dw, scheme).mean()


def coupled_difference_per_path(problem, model, n, base_steps, level, gen, scheme="euler"):
    """Per-path L_l - L_{l-1} on coupled Brownian paths (coarse increments = sums of fine pairs).
    For level 0 returns the plain level-0 loss per path."""
    M = base_steps * 2**level
    dw = _increments(problem, n, M, gen, model.y0.device)
    fine = em_loss_per_path(problem, model, dw, scheme)
    if level == 0:
        return fine
    coarse = em_loss_per_path(problem, model, dw.view(n, M // 2, 2, problem.d).sum(2), scheme)
    return fine - coarse


def level_cost(base_steps, level):
    """Time steps simulated for one coupled pair at `level` (fine + coarse)."""
    M = base_steps * 2**level
    return M if level == 0 else M + M // 2


class LevelSampler:
    """N in {0..max_level} with pmf q_l proportional to 2**(-r l); tail_l = P(N >= l)."""

    def __init__(self, max_level: int, r: float = 1.0):
        q = 2.0 ** (-r * np.arange(max_level + 1))
        self.q = q / q.sum()
        self.tail = np.cumsum(self.q[::-1])[::-1].copy()
        self.max_level = max_level

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.choice(len(self.q), p=self.q))


def mlmc_telescoping_sum(deltas, N, tail):
    """Rhee-Glynn sum form: sum_{l<=N} delta_l / P(N>=l). `deltas[l]` may be floats or tensors."""
    return sum(deltas[l] / tail[l] for l in range(N + 1))


def mlmc_single_term(deltas, N, q):
    """Single-term form: delta_N / P(N=N)."""
    return deltas[N] / q[N]


def mlmc_loss(problem, model, sampler, n, base_steps, rng, gen, mode="sum", scheme="euler"):
    """One randomized estimate of L_{Lmax}(theta). Backprop through it gives an unbiased gradient
    estimate of grad L_{Lmax}. Returns (loss_tensor, cost_in_steps * n)."""
    N = sampler.sample(rng)
    if mode == "sum":
        levels = range(N + 1)
    elif mode == "single":
        levels = [N]
    else:
        raise ValueError(mode)
    total, cost = 0.0, 0
    for l in levels:
        delta = coupled_difference_per_path(problem, model, n, base_steps, l, gen, scheme).mean()
        w = 1.0 / sampler.tail[l] if mode == "sum" else 1.0 / sampler.q[l]
        total = total + w * delta
        cost += n * level_cost(base_steps, l)
    return total, cost
