"""Reduced-scale reproduction of the one-step baselines on BSB (CPU).
Usage: python scripts/repro_baselines.py [em|multishot|unem] [d] [iters] [seed]
Paper scale (GPU, 100-D, N=100, 4x512, 1e5 iters) is not feasible here; compare ordering of errors, not absolute numbers."""
import json
import sys
import time

import torch

from bsde_ml.onestep import UNet, onestep_loss, rl2_bsb
from bsde_ml.problems import BSB

kind = sys.argv[1]
d = int(sys.argv[2]) if len(sys.argv) > 2 else 20
iters = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
torch.manual_seed(seed)
gen = torch.Generator().manual_seed(seed)
p, N = BSB(d=d), 20
net = UNet(d, 64, 3)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
t0 = time.time()
for it in range(1, iters + 1):
    opt.zero_grad()
    loss = onestep_loss(p, net, 64, N, kind, gen)
    loss.backward()
    opt.step()
    sched.step()
    if it % 250 == 0 or it == iters:
        print(json.dumps({"kind": kind, "d": d, "seed": seed, "it": it, "loss": loss.item(), "rl2": rl2_bsb(p, net, steps=N), "time": time.time() - t0}), flush=True)
