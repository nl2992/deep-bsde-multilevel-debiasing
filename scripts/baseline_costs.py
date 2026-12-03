"""Bias at the exact BSB solution and per-iteration cost of every one-step loss (CPU, B=64, N=20). Usage: python scripts/baseline_costs.py [d]"""
import sys
import time

import torch
from torch import nn

from bsde_ml.onestep import UNet, fs_pinn_loss, heun_loss, onestep_loss
from bsde_ml.problems import BSB

d = int(sys.argv[1]) if len(sys.argv) > 1 else 20
p, N, B = BSB(d=d), 20, 64
c = p.r + p.alpha**2


class Exact(nn.Module):
    def forward(self, t, x):
        return torch.exp(c * (p.T - torch.as_tensor(t, dtype=x.dtype))) * (x**2).sum(-1)


losses = {
    "em": lambda n, g: onestep_loss(p, n, B, N, "em", g, lam=0.0),
    "unem": lambda n, g: onestep_loss(p, n, B, N, "unem", g, lam=0.0),
    "heun": lambda n, g: heun_loss(p, n, B, N, g),
    "fspinn": lambda n, g: fs_pinn_loss(p, n, B, N, g),
}
gen = torch.Generator().manual_seed(0)
net, base = UNet(d, 64, 3), None
for k, fn in losses.items():
    bias = sum(fn(Exact(), gen).item() for _ in range(5)) / 5
    fn(net, gen).backward()  # warm-up
    t0 = time.time()
    for _ in range(3):
        net.zero_grad()
        fn(net, gen).backward()
    dt = (time.time() - t0) / 3
    base = base or dt
    print(f"{k:7s} d={d} loss@exact={bias: .3e}  time/iter={dt:.3f}s  ({dt / base:.1f}x EM)")
