"""Raw vs function-of-x centring vs branch-sample-mean centring of the J=1 Z-target E[Y(t+h, X') dW]/h (BSB, exact future Y).
Reference: centred estimator with K=100000 (unbiased, tiny variance). For each K: relative bias |E est - ref|/|ref| and relative MSE.
Sample-mean centring should shrink the target by (K-1)/K (algebra), i.e. relative bias ~ 1/K. Usage: python scripts/b_centering_bias.py [d] [N]"""
import math
import sys

import torch

from bsde_ml.problems import BSB

d = int(sys.argv[1]) if len(sys.argv) > 1 else 5
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
S, R, i = 100, 300, N // 2
p = BSB(d=d)
h, c, t = p.T / N, p.r + p.alpha**2, (N // 2) * (p.T / N)
gen = torch.Generator().manual_seed(0)


def u(tt, x):
    return math.exp(c * (p.T - tt)) * (x**2).sum(-1)


x = p.x0.expand(S, d) * torch.exp(0.3 * torch.randn(S, d, generator=gen))  # spread of outer states


def est(K, mode, reps):
    dw = torch.randn(reps, S, K, d, generator=gen) * h**0.5
    y = u(t + h, x[None, :, None, :] * torch.exp(-0.5 * p.alpha**2 * h + p.alpha * dw))  # (reps,S,K)
    if mode == "exact_centred":
        y = y - u(t + h, x)[None, :, None]
    elif mode == "mean_centred":
        y = y - y.mean(2, keepdim=True)
    elif mode == "mean_corrected":  # same centring, rescaled by K/(K-1) (unbiased covariance)
        y = y - y.mean(2, keepdim=True)
    out = (y[..., None] * dw).mean(2) / h  # (reps,S,d)
    return out * K / (K - 1) if mode == "mean_corrected" else out


ref = torch.cat([est(2000, "exact_centred", 1)[0:1] for _ in range(50)]).mean(0)  # (S,d), K_ref=100000
rn = (ref**2).sum(-1)
print(f"BSB d={d} N={N} step i={i}; rel bias = |E est - ref|/|ref|, rel MSE = E|est-ref|^2/|ref|^2 (mean over {S} states, {R} reps)")
print(f"{'K':>4} | " + " | ".join(f"{m:^22s}" for m in ("raw", "exact_centred", "mean_centred", "mean_corrected")))
for K in (2, 4, 8, 16, 64):
    out = []
    for mode in ("raw", "exact_centred", "mean_centred", "mean_corrected"):
        e = est(K, mode, R)
        rb = ((e.mean(0) - ref) ** 2).sum(-1).sqrt() / rn.sqrt()
        mse = ((e - ref[None]) ** 2).sum(-1).mean(0) / rn
        out.append(f"bias {rb.mean():5.3f} mse {mse.mean():8.3f}")
    print(f"{K:4d} | " + " | ".join(f"{o:^22s}" for o in out))
