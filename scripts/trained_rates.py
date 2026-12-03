"""Measure beta for euler vs milstein at checkpoints along an EM training run.
Usage: python scripts/trained_rates.py [bsb|toy1d] [d] [iters]"""
import sys

import numpy as np
import torch

from bsde_ml.estimators import coupled_difference_per_path, level_loss
from bsde_ml.models import DeepBSDENet
from bsde_ml.problems import make_problem


def beta_of(prob, model, scheme, L=6, n=10000, seed=0):
    gen = torch.Generator().manual_seed(seed)
    var = []
    with torch.no_grad():
        for l in range(1, L + 1):
            var.append(coupled_difference_per_path(prob, model, n, 2, l, gen, scheme).var().item())
    return -np.polyfit(range(2, L + 1), np.log2(var[1:]), 1)[0]


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "bsb"
    d = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    prob = make_problem(name, d)
    ex = prob.exact_y0()
    model = DeepBSDENet(prob.d, 32, 2, y0_init=ex * 0.5 if ex else 0.5)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    marks = {0, iters // 4, iters // 2, iters}
    for it in range(iters + 1):
        if it in marks:
            err = abs(model.y0.item() - ex) / ex if ex else float("nan")
            print(f"it={it:5d} y0={model.y0.item():.4f} relerr={err:.3f}  beta euler={beta_of(prob, model, 'euler'):.2f}"
                  f"  milstein={beta_of(prob, model, 'milstein'):.2f}", flush=True)
        if it < iters:
            opt.zero_grad()
            level_loss(prob, model, 256, 32, gen).backward()
            opt.step()


if __name__ == "__main__":
    main()
