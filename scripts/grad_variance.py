"""Gradient bias/variance per cost at the exact BSB solution, model u = (1+theta) u*, theta=0 (true gradient = 0).
Usage: python scripts/grad_variance.py [d] [reps]. bias = mean dL/dtheta; var = per-batch variance; K* = batches at which
variance of the K-batch mean equals bias^2 (beyond K*, more data cannot fix the bias)."""
import sys
import time

import torch
from torch import nn

from bsde_ml.onestep import onestep_loss
from bsde_ml.problems import BSB

d = int(sys.argv[1]) if len(sys.argv) > 1 else 20
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
p, N, B = BSB(d=d), 20, 64
c = p.r + p.alpha**2


class Scaled(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(()))

    def forward(self, t, x):
        return (1 + self.theta) * torch.exp(c * (p.T - torch.as_tensor(t, dtype=x.dtype))) * (x**2).sum(-1)


cfgs = [("em", {"kind": "em"}), ("multishot M=2", {"kind": "multishot", "M1": 1, "M2": 1}),
        ("multishot M=10", {"kind": "multishot", "M1": 5, "M2": 5})]
cfgs += [(f"unem M1=M2={m}", {"kind": "unem", "M1": m, "M2": m}) for m in (1, 2, 5, 10)]
print(f"BSB d={d} N={N} B={B} reps={reps}")
print(f"{'method':18s} {'bias':>11s} {'std':>10s} {'time/it':>8s} {'K*':>9s} {'var*time':>10s}")
for name, kw in cfgs:
    net, gen = Scaled(), torch.Generator().manual_seed(0)
    g, t0 = [], time.time()
    for _ in range(reps):
        net.zero_grad()
        onestep_loss(p, net, B, N, gen=gen, lam=0.0, **kw).backward()
        g.append(net.theta.grad.item())
    tt = (time.time() - t0) / reps
    g = torch.tensor(g)
    bias, var = g.mean().item(), g.var().item()
    kstar = var / (bias**2 + 1e-30)
    print(f"{name:18s} {bias:11.3e} {var**0.5:10.3e} {tt:8.3f} {kstar:9.1f} {var * tt:10.3e}")
