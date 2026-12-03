"""Per-step Un-EM shot allocation at the exact BSB solution (model u=(1+theta)u*, true grad 0).
1) measure per-step gradient variance c_n at M1=M2=M0 (var ~ c_n / M^2); 2) allocate M_n ~ c_n^(1/3) at fixed budget
sum_n M_n = N*M_bar; 3) compare total gradient variance and bias of uniform vs optimal allocation (fresh reps).
Usage: python scripts/shot_allocation.py [d] [reps] [M_bar]"""
import sys

import numpy as np
import torch
from torch import nn

from bsde_ml.onestep import onestep_loss
from bsde_ml.problems import BSB

d = int(sys.argv[1]) if len(sys.argv) > 1 else 20
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
Mbar = int(sys.argv[3]) if len(sys.argv) > 3 else 5
p, N, B = BSB(d=d), 20, 64
c = p.r + p.alpha**2


class Scaled(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(()))

    def forward(self, t, x):
        return (1 + self.theta) * torch.exp(c * (p.T - torch.as_tensor(t, dtype=x.dtype))) * (x**2).sum(-1)


def run(ms, seed, **kw):
    net, gen = Scaled(), torch.Generator().manual_seed(seed)
    out = []
    for _ in range(reps):
        net.zero_grad()
        r = onestep_loss(p, net, B, N, "unem", gen, lam=0.0, ms=ms, **kw)
        if kw.get("return_steps"):
            gs = [torch.autograd.grad(s, net.theta, retain_graph=True)[0].item() / N for s in r]
            out.append(gs)
        else:
            r.backward()
            out.append(net.theta.grad.item())
    return np.array(out)


per = run([2] * N, 1, return_steps=True)  # (reps, N) per-step gradient contributions
v = per.var(0)
cn = v * 2**2  # var ~ c/M^2 at M=2
w = cn ** (1 / 3)
ms_opt = np.maximum(1, np.round(w / w.sum() * N * Mbar)).astype(int)
print("per-step c_n (rel.):", np.round(cn / cn.mean(), 2))
print("optimal M_n:", ms_opt.tolist(), "sum", ms_opt.sum(), "budget", N * Mbar)
for name, ms in (("uniform", [Mbar] * N), ("optimal", ms_opt.tolist())):
    g = run(ms, 2)
    print(f"{name:8s} M_total={sum(ms):3d} bias={g.mean(): .2e} (+-{g.std() / reps**0.5:.1e})  std={g.std():.3e}")
