"""Equal-compute training comparison. Usage: python scripts/equal_time.py KIND M ITERS SEED [N] [d]
KIND in em|unem. ITERS=0 -> calibrate: print seconds/iteration. Cosine lr 1e-3 over ITERS; prints final RL2 as JSON."""
import json
import sys
import time

import torch

from bsde_ml.onestep import UNet, onestep_loss, rl2_bsb
from bsde_ml.problems import BSB

kind, M, iters, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
N = int(sys.argv[5]) if len(sys.argv) > 5 else 8
d = int(sys.argv[6]) if len(sys.argv) > 6 else 20
torch.manual_seed(seed)
gen = torch.Generator().manual_seed(seed)
p, net = BSB(d=d), UNet(d, 64, 3)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
n_it = iters or 40
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_it)
t0 = time.time()
for it in range(1, n_it + 1):
    opt.zero_grad()
    onestep_loss(p, net, 64, N, kind, gen, M1=M, M2=M).backward()
    opt.step()
    sched.step()
el = time.time() - t0
if iters == 0:
    print(f"{kind} M={M} N={N}: {el / n_it:.4f} s/it")
else:
    print(json.dumps({"kind": kind, "M": M, "seed": seed, "N": N, "iters": iters, "time": el, "rl2": rl2_bsb(p, net, steps=20)}))
