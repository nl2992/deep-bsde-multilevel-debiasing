"""Workstream B feasibility: how much could non-uniform allocation of conditional-MC branches help?
MHDBR-style Z-target (J=1): S_z(x) = (1/K) sum_k Y(t_{i+1}, X'_k) dW_k / h, with the exact future Y (isolates conditional-MC noise).
Centered variant subtracts Y(t_{i+1}, x) (a function of x only, E[dW]=0, so still unbiased; uses only the known future function).
Per-state variance v_i(x) = sum_c Var_k[target_c]. Uniform total noise ~ sum_i E v_i / K; optimal allocation K_i(x) ~ sqrt(v_i(x)) gives
(sum_i E sqrt(v_i))^2 / K_tot. Reported: gain = optimal/uniform noise (lower is better) for time-only and time+state allocation.
Usage: python scripts/b_allocation_potential.py [d] [N] [M_states] [K_pilot]"""
import math
import sys

import torch

from bsde_ml.problems import BSB

d = int(sys.argv[1]) if len(sys.argv) > 1 else 5
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
M = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
Kp = int(sys.argv[4]) if len(sys.argv) > 4 else 200
p = BSB(d=d)
h, c = p.T / N, p.r + p.alpha**2
gen = torch.Generator().manual_seed(0)


def u(t, x):
    return math.exp(c * (p.T - t)) * (x**2).sum(-1)


logx = torch.log(p.x0).expand(M, d).clone()
rows = {"raw": [], "centered": []}
for i in range(N):
    t = i * h
    x = logx.exp()
    dw = torch.randn(M, Kp, d, generator=gen) * h**0.5
    xn = x[:, None, :] * torch.exp(-0.5 * p.alpha**2 * h + p.alpha * dw)
    y = u(t + h, xn)  # (M,Kp)
    for name, yy in (("raw", y), ("centered", y - u(t + h, x)[:, None])):
        tgt = yy[..., None] * dw / h  # (M,Kp,d)
        rows[name].append(tgt.var(1).sum(-1))  # v_i(x), (M,)
    logx = logx - 0.5 * p.alpha**2 * h + p.alpha * h**0.5 * torch.randn(M, d, generator=gen)
print(f"BSB d={d} N={N} M={M} states, K_pilot={Kp}")
for name, vs in rows.items():
    V = torch.stack(vs)  # (N,M)
    unif = V.mean(1).sum()
    time_only = V.mean(1).sqrt().sum() ** 2 / N
    full = V.sqrt().mean(1).sum() ** 2 / N
    print(f"{name:9s} mean v={V.mean():.3e}  v spread (p95/p5 over states)={V.quantile(0.95) / V.quantile(0.05):.1f}"
          f"  | noise ratio vs uniform: time-only={time_only / unif:.3f}  time+state={full / unif:.3f}")
