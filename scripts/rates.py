"""Go/no-go gate: estimate variance decay beta and cost growth gamma of coupled EM level differences.

Usage: python scripts/rates.py [toy1d|bsb|hjb] [d] [max_level] [n_paths] [euler|milstein_x|milstein] [exactz|gradz]
gradz: Z is the gradient of a scalar net (symmetric Jacobian, commutative noise for additive-noise problems).
exactz: use the closed-form Y0, Z (BSB only), i.e. the residual is pure discretization error.
Fits Var(L_l - L_{l-1}) ~ C 2^(-beta l) (per-path variance) and cost ~ 2^(gamma l) (gamma = 1 for EM).
Gate from the report: beta - gamma > 0.5. Random (untrained) network weights, fixed seed.
"""
import sys

import numpy as np
import torch

from bsde_ml.estimators import coupled_difference_per_path
from bsde_ml.models import DeepBSDENet, GradZNet
from bsde_ml.problems import make_problem


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "toy1d"
    d = int(sys.argv[2]) if len(sys.argv) > 2 else None
    L = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
    scheme = sys.argv[5] if len(sys.argv) > 5 else "euler"
    exactz = len(sys.argv) > 6 and sys.argv[6] == "exactz"
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    prob = make_problem(name, d)
    gradz = len(sys.argv) > 6 and sys.argv[6] == "gradz"
    model = (GradZNet if gradz else DeepBSDENet)(prob.d, hidden=32, y0_init=prob.exact_y0() or 1.0)
    if exactz:
        model.z_fn = lambda t, x: prob.exact_z(t, x)
    base = 2
    lv, var, mean = [], [], []
    with torch.no_grad():
        for l in range(1, L + 1):
            dl = coupled_difference_per_path(prob, model, n, base, l, gen, scheme)
            lv.append(l), var.append(dl.var().item()), mean.append(dl.mean().item())
            print(f"level {l}: steps={base * 2**l:5d}  mean(dL)={mean[-1]: .3e}  var(dL)={var[-1]:.3e}")
    beta = -np.polyfit(lv[1:], np.log2(var[1:]), 1)[0]  # skip level 1 (pre-asymptotic)
    gamma = 1.0
    print(f"\nproblem={name} d={prob.d} scheme={scheme} exactz={exactz} gradz={gradz}  beta~{beta:.2f}  gamma={gamma:.1f}  beta-gamma={beta - gamma:.2f}")
    print("GATE (beta-gamma > 0.5):", "PASS" if beta - gamma > 0.5 else "FAIL -> biased MLMC / control-variate fallback")


if __name__ == "__main__":
    main()
