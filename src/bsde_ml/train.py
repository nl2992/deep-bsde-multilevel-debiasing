"""Training loop. Usage: python -m bsde_ml.train --config configs/toy_mlmc.yaml [key=value ...]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .estimators import LevelSampler, level_loss, mlmc_loss
from .models import DeepBSDENet
from .problems import make_problem


def run(cfg: dict) -> dict:
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=device).manual_seed(seed)

    problem = make_problem(cfg["problem"], cfg.get("d"))
    problem.x0 = problem.x0.to(device)
    model = DeepBSDENet(problem.d, cfg.get("hidden", 64), cfg.get("depth", 2), cfg.get("y0_init", 0.0)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-2))
    method, n, base = cfg["method"], cfg["batch"], cfg["base_steps"]
    sampler = LevelSampler(cfg.get("max_level", 3), cfg.get("r", 1.0)) if method == "mlmc" else None
    exact = problem.exact_y0()

    log_path = Path(cfg.get("log", f"logs/{cfg['problem']}_{method}_s{seed}.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0, cost, rows = time.time(), 0, []
    for it in range(1, cfg["iters"] + 1):
        opt.zero_grad()
        if method == "em":
            steps = base * 2 ** cfg.get("max_level", 0)
            loss = level_loss(problem, model, n, steps, gen, cfg.get("scheme", "euler"))
            cost += n * steps
        elif method == "mlmc":
            loss, c = mlmc_loss(problem, model, sampler, n, base, rng, gen, cfg.get("mode", "sum"), cfg.get("scheme", "euler"))
            cost += c
        else:
            raise NotImplementedError(f"method {method!r} (use scripts/train_onestep.py for the one-step EM, Un-EM, Heun and FS-PINN losses)")
        loss.backward()
        opt.step()
        if it % cfg.get("eval_every", 50) == 0 or it == cfg["iters"]:
            y0 = model.y0.item()
            row = {"it": it, "loss": loss.item(), "y0": y0, "cost_steps": cost, "time": time.time() - t0}
            if exact is not None:
                row["rel_err_y0"] = abs(y0 - exact) / abs(exact)
            rows.append(row)
            print(json.dumps(row))
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return rows[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key=value overrides (YAML-parsed values)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    for kv in a.overrides:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    print("config:", cfg)
    run(cfg)


if __name__ == "__main__":
    main()
