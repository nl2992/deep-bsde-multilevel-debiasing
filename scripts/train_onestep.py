"""Config-driven runner for the one-step losses (em, multishot, unem, heun, fspinn) on BSB, device auto-selected.
Usage: python scripts/train_onestep.py configs/paper_regime_bsb100.yaml [key=value ...]
Smoke test (CPU): ... d=10 N=5 hidden=16 depth=2 iters=20 eval_every=10 test_paths=32"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

from bsde_ml.onestep import UNet, fs_pinn_loss, heun_loss, onestep_loss, rl2_bsb
from bsde_ml.problems import BSB

cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    cfg[k] = yaml.safe_load(v)
import os

dev = os.environ.get("BSDE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
seed, d, N, B = cfg.get("seed", 0), cfg["d"], cfg["N"], cfg["batch"]
torch.manual_seed(seed)
gen = torch.Generator(device=dev).manual_seed(seed)
prob = BSB(d=d)
if cfg.get("x0") == "alternating":
    prob.x0 = torch.tensor([1.0, 0.5] * (d // 2) + [1.0] * (d % 2))
prob.x0 = prob.x0.to(dev)
net = UNet(d, cfg["hidden"], cfg["depth"]).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["iters"])
loss_kind, lam = cfg["loss"], cfg.get("lam")
if lam is None:
    lam = N / prob.T


def loss_fn():
    if loss_kind in ("em", "multishot", "unem"):
        return onestep_loss(prob, net, B, N, loss_kind, gen, M1=cfg.get("M1", 5), M2=cfg.get("M2", 5), lam=lam)
    if loss_kind == "heun":
        return heun_loss(prob, net, B, N, gen, lam=lam)
    if loss_kind == "fspinn":
        return fs_pinn_loss(prob, net, B, N, gen, lam=lam)
    raise ValueError(loss_kind)


log = Path(cfg.get("log", f"logs/onestep_{loss_kind}_s{seed}.jsonl"))
log.parent.mkdir(parents=True, exist_ok=True)
def _git():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


meta = {"meta": {"commit": _git(), "torch": torch.__version__, "device": dev, "platform": platform.platform(),
                 "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "config": cfg}}
rows, t0 = [meta], time.time()
print(f"device={dev} loss={loss_kind} d={d} N={N} iters={cfg['iters']}", flush=True)
for it in range(1, cfg["iters"] + 1):
    opt.zero_grad()
    loss = loss_fn()
    loss.backward()
    opt.step()
    sched.step()
    if it % cfg.get("eval_every", 1000) == 0 or it == cfg["iters"]:
        row = {"it": it, "loss": loss.item(), "rl2": rl2_bsb(prob, net, n=cfg.get("test_paths", 256), steps=N), "time": time.time() - t0}
        row["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None
        rows.append(row)
        print(json.dumps(row), flush=True)
log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
