"""Variance decay of the GRADIENT corrections grad_theta (L_l - L_{l-1}) (what SGD sees), vs the loss-correction beta of rates.py.
Per-path variance ~ n * E||g - E g||^2 over repetitions of n-path batches, all network parameters.
Usage: python scripts/rates_grad.py [toy1d|bsb] [d] [max_level] [euler|milstein] [n] [reps]"""
import sys

import numpy as np
import torch

from bsde_ml.estimators import coupled_difference_per_path
from bsde_ml.models import DeepBSDENet
from bsde_ml.problems import make_problem

name = sys.argv[1] if len(sys.argv) > 1 else "toy1d"
d = int(sys.argv[2]) if len(sys.argv) > 2 else None
L = int(sys.argv[3]) if len(sys.argv) > 3 else 5
scheme = sys.argv[4] if len(sys.argv) > 4 else "euler"
n = int(sys.argv[5]) if len(sys.argv) > 5 else 256
reps = int(sys.argv[6]) if len(sys.argv) > 6 else 200
torch.manual_seed(0)
gen = torch.Generator().manual_seed(0)
prob = make_problem(name, d)
model = DeepBSDENet(prob.d, hidden=16, y0_init=prob.exact_y0() or 1.0)
params = [p for p in model.parameters()]
lv, var_g, var_l = [], [], []
for l in range(1, L + 1):
    gs, ls = [], []
    for _ in range(reps):
        model.zero_grad()
        dl = coupled_difference_per_path(prob, model, n, 2, l, gen, scheme).mean()
        dl.backward()
        gs.append(torch.cat([p.grad.flatten() for p in params]).numpy())
        ls.append(dl.item())
    gs = np.array(gs)
    lv.append(l)
    var_g.append(n * gs.var(0, ddof=1).sum())
    var_l.append(n * np.var(ls, ddof=1))
    print(f"level {l}: steps={2 * 2**l:4d}  var(loss corr)={var_l[-1]:.3e}  var(grad corr)={var_g[-1]:.3e}", flush=True)
bl = -np.polyfit(lv[1:], np.log2(var_l[1:]), 1)[0]
bg = -np.polyfit(lv[1:], np.log2(var_g[1:]), 1)[0]
print(f"\n{name} d={prob.d} scheme={scheme}: beta_loss~{bl:.2f}  beta_grad~{bg:.2f}  gamma=1  (beta_grad - gamma = {bg - 1:.2f})")
