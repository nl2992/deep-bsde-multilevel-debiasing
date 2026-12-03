"""One-step (local residual) BSDE losses on a single u(t,x) network, following the construction
described in Seo et al., 'Unbiased and Second-Order-Free Training for High-Dimensional PDEs' (arXiv 2605.14643,
Eq. 17 / Algorithm 1), re-implemented from the paper's description (not from their code).

err_n = [u(t_{n+1}, F_n(x)) - B_n(x; u)] / dt,  F_n(x) = x + mu dt + sigma dW,  B_n = u - f dt + Z.dW,  Z = sigma * grad u.
EM:      mean(err^2) with 1 shot.      Multi-shot EM: mean over M shots of err^2.
Un-EM:   mean( avg_{m in G1} err * avg_{m in G2} err ) over two disjoint groups of M1, M2 shots from the same base point.
The main trajectory advances with shot 0. Soft terminal constraint: lam * (u(T, X_T) - g(X_T))^2.
"""
import math

import torch
from torch import nn


class UNet(nn.Module):
    def __init__(self, d, hidden=64, depth=3):
        super().__init__()
        layers, w = [], d + 1
        for _ in range(depth):
            layers += [nn.Linear(w, hidden), nn.Mish()]
            w = hidden
        layers.append(nn.Linear(w, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, t, x):
        tt = torch.as_tensor(t, dtype=x.dtype, device=x.device)
        if tt.ndim > 0:  # per-sample times (used by FS-PINN to get per-sample u_t)
            tt = tt.unsqueeze(-1)
        tt = tt.expand(*x.shape[:-1], 1)
        return self.net(torch.cat([tt, x], -1)).squeeze(-1)


def onestep_loss(problem, net, B, N, kind, gen, M1=5, M2=5, lam=None, ms=None, return_steps=False):
    dt, d = problem.T / N, problem.d
    x = problem.x0.expand(B, d).clone()
    total, steps_out = 0.0, []
    for n in range(N):
        if ms is not None:  # per-step shot allocation: M1 = M2 = ms[n] (kind must be "unem")
            M1 = M2 = int(ms[n])
        t = n * dt
        xr = x.clone().requires_grad_(True)
        u = net(t, xr)
        gu = torch.autograd.grad(u.sum(), xr, create_graph=True)[0]
        sig = problem.sigma_dw(t, x, torch.ones_like(x))
        z = sig * gu
        shots = {"em": 1, "multishot": M1 + M2, "unem": M1 + M2}[kind]
        dw = torch.randn(shots, B, d, generator=gen, device=x.device) * dt**0.5
        F = x + problem.mu(t, x) * dt + sig * dw
        Bn = (u - problem.f(t, x, u, z) * dt)[None] + (z[None] * dw).sum(-1)
        err = (net(t + dt, F) - Bn) / dt
        if kind == "unem":
            step = (err[:M1].mean(0) * err[M1:].mean(0)).mean()
        else:
            step = (err**2).mean()
        total = total + step
        steps_out.append(step)
        x = F[0].detach()
    if return_steps:
        return steps_out
    lam = lam if lam is not None else 1.0 / dt
    return total / N + lam * ((net(problem.T, x) - problem.g(x)) ** 2).mean()


@torch.no_grad()
def rl2_bsb(problem, net, n=256, steps=20, seed=123):
    """Relative L2 error of u(t, X_t) vs the closed form, on exact GBM test paths."""
    dev = problem.x0.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    dt, c = problem.T / steps, problem.r + problem.alpha**2
    logx = torch.log(problem.x0).expand(n, problem.d).clone()
    num = den = 0.0
    for k in range(steps + 1):
        t = k * dt
        x = logx.exp()
        ref = math.exp(c * (problem.T - t)) * (x**2).sum(1)
        num += ((net(t, x) - ref) ** 2).sum().item()
        den += (ref**2).sum().item()
        logx = logx - 0.5 * problem.alpha**2 * dt + problem.alpha * dt**0.5 * torch.randn(n, problem.d, generator=gen, device=dev)
    return (num / den) ** 0.5


def _diag_jac(v, x, create_graph=True):
    """sum over j of d v_j / d x_j, per sample, for v (B,d) a function of x (B,d)."""
    return sum(torch.autograd.grad(v[:, j].sum(), x, create_graph=create_graph)[0][:, j] for j in range(x.shape[1]))


def _u_z_corr(problem, net, t, x, y_for_f=None):
    """u, Z = sigma*grad u, and corr = sum_j sigma_j d(Z_j)/dx_j (Stratonovich correction; diagonal sigma)."""
    xr = x.detach().requires_grad_(True)
    u = net(t, xr)
    gu = torch.autograd.grad(u.sum(), xr, create_graph=True)[0]
    sig = problem.sigma_dw(t, xr, torch.ones_like(xr))
    z = sig * gu
    corr = sum(
        sig[:, j] * torch.autograd.grad(z[:, j].sum(), xr, create_graph=True)[0][:, j] for j in range(xr.shape[1])
    )
    return u, z, corr, sig


def heun_loss(problem, net, B, N, gen, lam=0.0):
    """One-step Heun-BSDE loss (Park & Tu, arXiv 2505.01078): Stratonovich augmented system (X, Y), stochastic Heun
    predictor-corrector. Written from the paper's description for diagonal-sigma problems; needs d extra backward passes
    per evaluation (the Hessian-diagonal term), i.e. it is NOT second-order-free."""
    dt, d = problem.T / N, problem.d
    x = problem.x0.expand(B, d).clone()
    total = 0.0
    for n in range(N):
        t = n * dt
        w = torch.randn(B, d, generator=gen, device=x.device) * dt**0.5
        u, z, corr, sig = _u_z_corr(problem, net, t, x)
        xd = x.detach()
        a = problem.mu(t, xd) - 0.5 * problem.sigma_dsigma(t, xd)
        b = -problem.f(t, xd, u, z) - 0.5 * corr
        xb = xd + a * dt + sig.detach() * w
        yb = u + b * dt + (z * w).sum(1)
        _, zb, corrb, sigb = _u_z_corr(problem, net, t + dt, xb)
        xbd = xb.detach()
        ab = problem.mu(t + dt, xbd) - 0.5 * problem.sigma_dsigma(t + dt, xbd)
        bb = -problem.f(t + dt, xbd, yb, zb) - 0.5 * corrb
        xh = xd + 0.5 * (a + ab) * dt + 0.5 * (sig.detach() + sigb.detach()) * w
        yh = u + 0.5 * (b + bb) * dt + 0.5 * ((z + zb) * w).sum(1)
        total = total + ((net(t + dt, xh.detach()) - yh) ** 2).mean() / dt**2
        x = xh.detach()
    return total / N + (lam * ((net(problem.T, x) - problem.g(x)) ** 2).mean() if lam else 0.0)


def fs_pinn_loss(problem, net, B, N, gen, lam=0.0):
    """FS-PINN: PDE residual R[u] = u_t + mu.grad u + 0.5 sum_j sigma_j^2 u_jj + f at points of forward-SDE paths
    (diagonal sigma). No time-stepping bias in the residual itself."""
    dt, d = problem.T / N, problem.d
    x = problem.x0.expand(B, d).clone()
    total = 0.0
    for n in range(N):
        t = torch.full((B,), n * dt, requires_grad=True, device=x.device)
        xr = x.detach().requires_grad_(True)
        u = net(t, xr)
        gu, ut = torch.autograd.grad(u.sum(), (xr, t), create_graph=True)
        sig = problem.sigma_dw(t, xr, torch.ones_like(xr))
        lap = sum(torch.autograd.grad(gu[:, j].sum(), xr, create_graph=True)[0][:, j] * sig[:, j] ** 2 for j in range(d))
        z = sig * gu
        r = ut + (problem.mu(t, x) * gu).sum(1) + 0.5 * lap + problem.f(t, x, u, z)
        total = total + (r**2).mean()
        w = torch.randn(B, d, generator=gen, device=x.device) * dt**0.5
        x = (x + problem.mu(t, x) * dt + problem.sigma_dw(t, x, w)).detach()
    return total / N + (lam * ((net(problem.T, x) - problem.g(x)) ** 2).mean() if lam else 0.0)
