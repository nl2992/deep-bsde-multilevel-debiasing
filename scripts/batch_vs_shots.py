"""Gradient variance x wall-time of Un-EM over (batch B, shots M1=M2=M) at the exact BSB solution (u=(1+theta)u*).
Lower var*time = more efficient. Usage: python scripts/batch_vs_shots.py [d] [reps]"""
import sys
import time

import torch
from torch import nn

from bsde_ml.onestep import onestep_loss
from bsde_ml.problems import BSB

d = int(sys.argv[1]) if len(sys.argv) > 1 else 20
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 150
p, N = BSB(d=d), 20
c = p.r + p.alpha**2


class Scaled(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(()))

    def forward(self, t, x):
        return (1 + self.theta) * torch.exp(c * (p.T - torch.as_tensor(t, dtype=x.dtype))) * (x**2).sum(-1)


print(f"BSB d={d} N={N} reps={reps}; entries: var*time (x1e-9) | time/it ms")
Ms, Bs = (1, 2, 5, 10, 20), (16, 64, 256)
print("M \\ B  " + "".join(f"{b:>20d}" for b in Bs))
best = None
for m in Ms:
    row = []
    for b in Bs:
        net, gen = Scaled(), torch.Generator().manual_seed(0)
        g, t0 = [], time.time()
        for _ in range(reps):
            net.zero_grad()
            onestep_loss(p, net, b, N, "unem", gen, M1=m, M2=m, lam=0.0).backward()
            g.append(net.theta.grad.item())
        tt = (time.time() - t0) / reps
        vt = torch.tensor(g).var().item() * tt
        row.append(f"{vt * 1e9:10.2f} | {tt * 1e3:5.1f}")
        if best is None or vt < best[0]:
            best = (vt, m, b)
    print(f"{m:5d}  " + "".join(f"{r:>20s}" for r in row), flush=True)
print(f"most efficient: M={best[1]}, B={best[2]}  (paper uses M=5, B=64)")
