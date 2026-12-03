"""FBSDE problem definitions.

Convention (matches docs): dX = mu dt + sigma(X) dW,  dY = -f(t,X,Y,Z) dt + Z.dW,  Y_T = g(X_T),
with Z = sigma^T grad u (a d-vector, i.e. sigma is already folded in).
Each problem provides `sigma_dw(t, x, dw)` = sigma(x) dW so diagonal/scalar noise stays cheap.
"""
import math
from dataclasses import dataclass

import torch


@dataclass
class Problem:
    name: str
    d: int
    T: float
    x0: torch.Tensor  # shape (d,)

    def mu(self, t, x):
        return torch.zeros_like(x)

    def sigma_dw(self, t, x, dw):
        raise NotImplementedError

    def sigma_dsigma(self, t, x):
        """sigma_i * d sigma_i / d x_i for diagonal noise (Milstein term). Zero for additive noise."""
        return torch.zeros_like(x)

    def f(self, t, x, y, z):
        raise NotImplementedError

    def g(self, x):
        raise NotImplementedError

    def exact_y0(self):
        return None

    def exact_z(self, t, x):
        """Exact Z_t = sigma^T grad u(t,x) if known (used by sign-convention tests)."""
        return


class Toy1D(Problem):
    """1-D geometric BM with a nonlinear generator. No closed form; used for estimator tests."""

    def __init__(self, T=1.0):
        super().__init__("toy1d", 1, T, torch.ones(1))
        self.m, self.s = 0.05, 0.4

    def mu(self, t, x):
        return self.m * x

    def sigma_dw(self, t, x, dw):
        return self.s * x * dw

    def sigma_dsigma(self, t, x):
        return self.s**2 * x

    def f(self, t, x, y, z):
        return 0.5 * torch.sin(y)

    def g(self, x):
        return x.squeeze(-1)


class BSB(Problem):
    """Black-Scholes-Barenblatt: sigma = alpha diag(x), f = -r (y - sum(z)/alpha), g = |x|^2.
    Exact: u(t,x) = exp((r+alpha^2)(T-t)) |x|^2."""

    def __init__(self, d=100, T=1.0, xi=0.5, alpha=0.4, r=0.05):
        super().__init__("bsb", d, T, torch.full((d,), xi))
        self.alpha, self.r = alpha, r

    def sigma_dw(self, t, x, dw):
        return self.alpha * x * dw

    def sigma_dsigma(self, t, x):
        return self.alpha**2 * x

    def f(self, t, x, y, z):
        return -self.r * (y - z.sum(1) / self.alpha)

    def g(self, x):
        return (x**2).sum(1)

    def exact_y0(self):
        c = self.r + self.alpha**2
        return math.exp(c * self.T) * float((self.x0**2).sum())

    def exact_z(self, t, x):
        c = self.r + self.alpha**2
        return 2 * self.alpha * math.exp(c * (self.T - t)) * x**2


class HJB(Problem):
    """u_t + Lap u - |grad u|^2 = 0, u(T,x) = ln(0.5(1+|x|^2)); sigma = sqrt(2) I, f = -|z|^2/2.
    Reference: u(0,x0) = -ln E exp(-g(x0 + sqrt(2) W_T)) (Monte Carlo, cached)."""

    def __init__(self, d=100, T=1.0):
        super().__init__("hjb", d, T, torch.zeros(d))
        self._ref = None

    def sigma_dw(self, t, x, dw):
        return math.sqrt(2.0) * dw

    def f(self, t, x, y, z):
        return -0.5 * (z**2).sum(1)

    def g(self, x):
        return torch.log(0.5 * (1 + (x**2).sum(1)))

    def exact_y0(self, n=2_000_000, chunk=200_000, seed=0):
        if self._ref is None:
            gen = torch.Generator().manual_seed(seed)
            acc = 0.0
            for _ in range(n // chunk):
                w = torch.randn(chunk, self.d, generator=gen) * math.sqrt(self.T)
                acc += torch.exp(-self.g(self.x0 + math.sqrt(2.0) * w)).sum().item()
            self._ref = -math.log(acc / n)
        return self._ref


def make_problem(name: str, d: int | None = None, **kw) -> Problem:
    name = name.lower()
    if name == "toy1d":
        return Toy1D(**kw)
    if name == "bsb":
        return BSB(d=d or 100, **kw)
    if name == "hjb":
        return HJB(d=d or 100, **kw)
    raise ValueError(f"unknown problem {name!r}")
