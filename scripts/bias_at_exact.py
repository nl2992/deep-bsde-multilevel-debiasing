"""Evaluate one-step losses AT the exact BSB solution (u*, grad u*): the true residual is 0, so any
positive value is estimator bias. Shows how the EM bias scales with dt (paper Lemma 3.1 says ~ 0.5 Tr[H^2], dt-independent)."""
import math
import sys

import torch
from torch import nn

from bsde_ml.onestep import onestep_loss
from bsde_ml.problems import BSB

d = int(sys.argv[1]) if len(sys.argv) > 1 else 20
p = BSB(d=d)
c = p.r + p.alpha**2


class Exact(nn.Module):
    def forward(self, t, x):
        return math.exp(c * (p.T - t)) * (x**2).sum(-1)


H = (2 * p.alpha**2 * p.x0**2).pow(2).sum() * 0.5  # 0.5 Tr[(sigma^T D2u sigma)^2] at x0, t=0, u=|x|^2*e^{cT}
print(f"BSB d={d}; rough 0.5*Tr[H^2] at (0,x0) ~ {(H * math.exp(2 * c * p.T)).item():.3f} (order of magnitude only)")
gen = torch.Generator().manual_seed(0)
for N in (5, 10, 20, 40, 80):
    row = {}
    for kind in ("em", "unem"):
        vals = [onestep_loss(p, Exact(), 512, N, kind, gen, lam=0.0).item() for _ in range(4)]
        row[kind] = sum(vals) / len(vals)
    print(f"N={N:3d}  EM loss={row['em']:.4f}   Un-EM loss={row['unem']:.4f}")
