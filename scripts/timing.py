"""Wall-clock of one forward+backward loss evaluation, euler vs milstein, per dimension.
Usage: python scripts/timing.py [bsb|hjb] d [n] [steps]"""
import sys
import time

import torch

from bsde_ml.estimators import level_loss
from bsde_ml.models import DeepBSDENet
from bsde_ml.problems import make_problem

name, d = sys.argv[1], int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 64
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 16
prob = make_problem(name, d)
model = DeepBSDENet(d, 64, 2)
gen = torch.Generator().manual_seed(0)
res = {}
for sch in ("euler", "milstein"):
    level_loss(prob, model, n, steps, gen, sch).backward()  # warm-up
    t0 = time.time()
    for _ in range(3):
        model.zero_grad()
        level_loss(prob, model, n, steps, gen, sch).backward()
    res[sch] = (time.time() - t0) / 3
    print(f"{name} d={d} n={n} steps={steps} {sch}: {res[sch]:.3f}s")
print(f"milstein/euler time ratio = {res['milstein'] / res['euler']:.1f}x")
