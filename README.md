# Randomized multilevel debiasing for deep BSDE training

Research code for the plan in `docs/research_report.md`. **Read `docs/RECOMMENDATION.md` first**: the measurements say the original idea (telescoping over time-step levels) cannot debias the one-step BSDE loss that current baselines use. `docs/NOTES.md` has every experiment and the departures from the report; `docs/TODO.md` is the running log.

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python -m pytest -q          # ~25 s, 14 tests
```

## Layout

- `src/bsde_ml/problems.py` Toy1D, BSB, HJB (convention `dY = -f dt + Z dW`, `Z = sigma^T grad u`)
- `src/bsde_ml/estimators.py` terminal-loss (Han-style) EM / Milstein BSDE loss, coupled level differences, Rhee-Glynn sum and single-term estimators
- `src/bsde_ml/models.py` Y0 + Z-network (with closed-form Milstein terms), `GradZNet`
- `src/bsde_ml/onestep.py` one-step losses on a u(t,x) network: EM, multi-shot EM, Un-EM (Seo et al.), Heun-BSDE and FS-PINN (Park & Tu), written from the papers' descriptions, not their code
- `src/bsde_ml/train.py` training loop for the terminal-loss estimators (`em`, `mlmc`)
- `configs/` YAML configs (`paper_regime_bsb100.yaml` needs a GPU and has not been run here)
- `tests/` unit and statistical tests

## Scripts

| script | purpose | NOTES |
|---|---|---|
| `scripts/rates.py`, `trained_rates.py` | variance decay beta vs cost gamma (go/no-go gate) | 6-8 |
| `scripts/timing.py` | Milstein vs Euler cost | 9 |
| `scripts/bias_at_exact.py`, `baseline_costs.py` | one-step loss bias at the exact solution, cost per loss | 10, 12 |
| `scripts/repro_baselines.py`, `equal_time.py` | reduced-scale training comparisons | 12, 15 |
| `scripts/grad_variance.py`, `shot_allocation.py`, `batch_vs_shots.py` | Un-EM gradient variance studies | 13, 14 |
| `scripts/train_onestep.py` | config-driven runner for em / multishot / unem / heun / fspinn (auto GPU; `BSDE_DEVICE=mps` for Apple GPU) | 24 |
| `scripts/b_allocation_potential.py`, `b_centering_bias.py` | Workstream B: branch allocation and target centring | 19-22 |

```bash
.venv/bin/python scripts/rates.py toy1d 1 6 20000 milstein
.venv/bin/python scripts/baseline_costs.py 20
.venv/bin/python scripts/train_onestep.py configs/paper_regime_bsb100.yaml d=10 N=5 hidden=16 iters=20   # CPU smoke test
```

Seeds are set from configs/arguments; logs go to `logs/` (git-ignored). No author names or paper prose are included (double-blind submission, IJCAI AI-writing policy).
