# Implementation notes and report discrepancies

Source plan: `docs/research_report.md` (deep-research report, 2026-12-03). Read these before building on the report's text.

## 1. The report's loss formula in Section B is biased

Section B prints

    L_hat = L_0 + sum_l  Delta_l / P(N>=l) * 1{N = l}

Its expectation is `L_0 + sum_l Delta_l * P(N=l) / P(N>=l)`, which is not `sum_l Delta_l`. The correct Rhee-Glynn forms are:

- **sum form:** `sum_{l=0}^{N} Delta_l / P(N>=l)` (this is what the report's gradient formula says, and what `mlmc_telescoping_sum` implements)
- **single-term form:** `Delta_N / P(N=N)` (`mlmc_single_term`)

`tests/test_estimators.py::test_exact_enumeration_unbiasedness_forms` checks this by exact enumeration over N (no sampling): both correct forms hit the target, the printed formula misses it.

## 2. Capped levels debias to L_Lmax, not L_inf

`LevelSampler(max_level, r)` has finite support, so the estimators are unbiased for `L_{Lmax}`. An `L_inf` claim needs an uncapped tail with finite variance and finite expected cost, i.e. `beta > gamma` (variance decay exponent vs cost exponent). The report notes plain coupled EM is borderline (`beta ~ gamma ~ 1`). `scripts/rates.py` measures this; treat its output as the project's first go/no-go gate.

## 3. Not implemented on purpose

(Superseded: `baselines.py` was removed; Un-EM, Heun and FS-PINN are implemented in `onestep.py`, see section 12.) It originally held stubs for Un-EM-BSDE, Heun-BSDE and FS-PINN. The report describes Un-EM in one sentence ("product of two independent EM residuals"), and read literally that has expectation `(E r)^2`, so the construction has to come from the paper itself.

## 4. Not verified yet

- HJB reference value for d=100 against the Han-Jentzen-E paper (the code computes `-ln E exp(-g(x0 + sqrt2 W_T))` by Monte Carlo; compare to the published number).
- Page limit: the report says "9+2" in the checklist and "7(+2)" in Section G. Check the official IJCAI 2027 call for papers.
- Deadlines quoted in the report (abstract Jan 4, paper Jan 11) are the report's claim, also unverified here.

## 5. Deviations from the report's layout

- `src/bsde_ml/` package (install with `pip install -e .`), run as `python -m bsde_ml.train --config ...`.
- `ruff` instead of black + flake8.
- No `CITATION.cff` and an anonymous LICENSE holder, for double-blind submission. No drafted paper text in `paper/` (IJCAI AI-writing policy per the report).
- No W&B hook yet; runs write JSONL to `logs/`.

## 6. First go/no-go result (scripts/rates.py, random-weight net, 20k paths, base 2 steps, levels 1-6)

| problem | beta | gamma | beta - gamma |
|---|---|---|---|
| toy1d | 0.96 | 1 | -0.04 |
| bsb (d=5) | 0.98 | 1 | -0.02 |
| hjb (d=5) | 1.01 | 1 | 0.01 |

Plain coupled EM is borderline (beta ~ gamma ~ 1), so the report's gate (beta - gamma > 0.5) fails. An uncapped unbiased-for-L_inf estimator is not viable with plain EM. The report's fallback branch applies (higher-order steps to raise beta, or capped/biased MLMC). Single seed, untrained weights, low d: indicative only.

## 7. Higher-order fallback: does Milstein raise beta? (scripts/rates.py, same setup as section 6, d=5)

Schemes: `euler`; `milstein_x` (Milstein for X only); `milstein` (Milstein for X and Y; the Y correction `0.5 * sum_ij sigma_i dZ_j/dx_i (dW_i dW_j - delta_ij dt)` uses the Jacobian of Z).

| problem / Z | euler | milstein_x | milstein |
|---|---|---|---|
| toy1d, random net | 0.96 | 1.33 | **2.02** |
| bsb, random net | 0.98 | - | **1.81** |
| bsb, exact Z | 2.02 | - | 4.28 |
| hjb, random net | 1.01 | 1.01 | 1.06 (fails) |
| hjb, Z = grad of scalar net | 1.04 | - | **2.00** |

Reading:
- Y needs the higher-order step too: Milstein for X alone only reaches 1.33 on the toy.
- The Y correction is exact only for commutative noise. HJB with an arbitrary Z net fails because dZ/dx is not symmetric (missing Levy areas). With Z a gradient field, which is what Z = sigma^T grad u is for the true solution, it works.
- **Cost caveat (the main one):** the correction needs dZ/dx, which is a Hessian of u. This is the same second-order term Park & Tu pay for and that the plan wanted to avoid. Here it is a Jacobian per step (d forward-mode passes for the trace term as written), so gamma stays 1 but the constant grows with d. At d=100 this has not been measured and may erase the gain. The "second-order-free" claim in the report does not hold for this fallback.
- Near the exact solution (bsb, exact Z) even Euler gives beta ~ 2, so beta depends on where training is. The rate relevant to the method is the one along the training trajectory, not at random init. Measure it on a partly trained net before deciding.
- All numbers: one seed, 20k paths, levels 1-6, d=5; indicative only.

## 8. Follow-up: beta along training, and cost at d=100 (scripts/trained_rates.py, scripts/timing.py)

Beta measured at checkpoints of an Euler training run (generic MLP Z net, 10k paths, levels 1-6, one seed):

| problem | iter | rel. err y0 | beta euler | beta milstein |
|---|---|---|---|---|
| bsb d=5 | 0 | 0.50 | 0.97 | 1.69 |
| bsb d=5 | 150 | 0.13 | 1.00 | 1.81 |
| bsb d=5 | 300 | 0.014 | 1.01 | 2.18 |
| bsb d=5 | 600 | 0.001 | 0.94 | 2.17 |
| toy1d | 0 / 150 / 300 / 600 | n/a | 0.92 / 1.44 / 0.87 / 0.90 | 1.97 / 2.07 / 2.08 / 2.21 |

- Euler stays at beta ~ 1 (borderline) all the way to a converged network, so the plain-Euler gate failure is not an initialisation artefact. (The toy's 1.44 at iter 150 is a single noisy fit.)
- Milstein keeps beta ~ 2 on trained nets, including a generic MLP Z on BSB, so the commutativity worry did not bite here at d=5.

Cost of one forward+backward loss evaluation, BSB, n=64, 16 steps, 2x64 MLP, CPU:

| d | milstein / euler time |
|---|---|
| 5 | 5.1x |
| 25 | 7.9x |
| 100 | 20.7x |

Milstein buys beta ~ 2 (so an unbiased, finite-cost estimator becomes possible) but costs ~21x per evaluation at d=100 as currently written (full Jacobian via jacrev for the trace term). Park & Tu report Heun-BSDE ~43x EM, so this is the same order of overhead the plan wanted to avoid. Untested ways to cut it: Hutchinson/stochastic trace estimate, jvp-only formulation, applying the Y correction only at the finer levels.

Open decision: whether to optimise the correction (target well under 5x at d=100) or drop the Milstein-Y route and treat the project as the report's biased/variance-reduction fallback.

## 9. Cost-cutting attempt for the Milstein Y correction (result: not achieved)

Replaced the per-step `jacrev` Jacobian with closed-form matmul terms for the depth-2 tanh MLP (`DeepBSDENet.milstein_y_terms`, tested against the Jacobian). Milstein/Euler time, BSB, 16 steps, CPU:

| n \ d | 5 | 100 |
|---|---|---|
| 64 | 12x | 12x (was 21x with jacrev) |
| 256 | 35x | 25x |
| 1024 | 58x | 26x |

The exact trace term sum_i sigma_i J_ii is O(n d h^2) for a generic MLP (h = hidden width), versus O(n(dh + h^2)) for Euler, so ~d*h/(d+h) overhead is inherent; the small-batch 12x was launch-overhead-bound. A Hutchinson trace would be cheap but changes the limiting objective (the extra term does not vanish as dt -> 0), so it is rejected. Conclusion: exact Milstein-Y costs ~25x at d=100 for this architecture. Remaining unexplored: a structured Z net whose trace is cheap, or smaller h.


## 10. Baseline reproduction (reduced scale) and the dt-bias finding (round 1-2)

Sources: Un-EM-BSDE = arXiv 2605.14643 (Seo, Lee, Lee; ICML 2026), loss re-implemented in `src/bsde_ml/onestep.py` from the paper's description. Paper setting: 100-D, N=100 steps, batch 64, M1=M2=5, 4x512 Mish, Adam 1e5 its, GPU. Reported RL2 (x1e-2, soft/hard BSB): EM 0.348/0.346, Un-EM 0.081/0.012, Heun 0.103/0.020. Relative training time vs EM: Un-EM 1.79x, Heun 42.9x, FS-PINN 32.1x.

**Reduced-scale run** (BSB d=20, N=20, batch 64, 3x64 Mish, 1500 its, one seed, CPU): final RL2 = EM 0.0333, multi-shot EM 0.0330, Un-EM 0.0330. Ordering NOT reproduced: at this scale optimisation error dominates and hides the EM bias. Not a faithful reproduction; do not cite as one.

**Direct bias test** (`scripts/bias_at_exact.py`, `tests/test_onestep.py`): loss evaluated at the exact BSB solution, where the true residual is 0.

| N | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|
| EM one-step loss | 0.123 | 0.122 | 0.127 | 0.127 | 0.129 |
| Un-EM loss | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

The EM one-step bias (~0.5 Tr[H^2]) is **independent of dt**, and Un-EM removes it. Consequence: halving the time step (the multilevel axis in the report) does not reduce this bias, so a Rhee-Glynn telescoping over dt cannot debias the one-step loss. The exact fix is already published (Un-EM). The report's premise ("EM bias O(sqrt dt), vanishing with refinement") applies only to the terminal-loss (Han-style) formulation, where we measured the level difference shrinking ~2^-l; no baseline in the Un-EM paper uses that formulation.

Novelty audit so far: the Un-EM paper text never mentions multilevel or Rhee-Glynn (one paper, not an exhaustive search).

## 11. Novelty audit, Park & Tu details, IJCAI facts (round 3; fetched via sub-agents, reading only)

**Novelty (arXiv search, 9 queries readable; Semantic Scholar rate-limited).** No paper found that applies MLMC / Rhee-Glynn / randomized truncation to the deep-BSDE loss or gradient. Closest: Gerstner et al. 2021 "Multilevel Monte Carlo learning" (arXiv 2102.08734; MLMC to generate training data for SDE-functional nets, not randomized/unbiased, not BSDE loss); multilevel Picard papers (Hutzenthaler-Nguyen arXiv 2204.08511 etc.; not neural training). Negative for what was surfaced, not proof of absence. Un-EM text never mentions multilevel.

**Park & Tu** = arXiv 2505.01078, code github.com/sungje-park/heunbsde. Their Lemma 4.1: EM one-step loss / tau^2 = R^2 + 0.5 tr[(H grad^2 u)^2] + O(tau^{1/2}); Thm 4.2 says this bias "cannot be resolved by simply reducing the step-size", which matches our measurement (NOTES 10). The report's "O(sqrt dt) bias" misreads the O(tau^{1/2}) remainder as the main bias. Heun-BSDE: Stratonovich form, drift h* = h - 0.5 tr(H grad^2 u), predictor-corrector step (their eqs 4.6-4.8); ~2x EM compute in the batched variant, 36x in the full one. 100-D RL2 (N=50, T=1, 3 seeds): HJB EM .363, Heun .049, FS-PINN .074; BSB EM .374, Heun .054, FS-PINN .050. Appendix G hyperparameters not read.

**IJCAI 2027 (read from 2027.ijcai.org main-track CFP):** abstract Jan 4, 2027; full paper + author info Jan 11, 2027 (23:59 AoE). Limit: 9 pages = 7 body + 2 references (this reconciles the report's "9+2" vs "7(+2)": it is 7+2). Double-blind incl. code/supplement (50MB). AI may polish own text, not generate initial text; AI-assisted math/experiments/analysis must be labelled in the paper. One reciprocal reviewer per submission required. $100 fee waived for primary papers. AI4Science track CFP details were "to be published".

## 12. 3-seed baselines, Heun-BSDE and FS-PINN (round 4)

Reduced-scale training (BSB d=20, N=20, batch 64, 3x64 Mish, 1500 its, seeds 0-2): RL2 EM 0.0334 +- 0.0006 (73 s), Un-EM 0.0335 +- 0.0005 (143 s). Indistinguishable: optimisation error dominates at this scale, so this does not reproduce the paper's accuracy gap.

Implemented from the paper descriptions (`src/bsde_ml/onestep.py`; tests in `tests/test_onestep.py`, 12 tests pass): Heun-BSDE (Stratonovich predictor-corrector, diagonal sigma, Hessian-diagonal via d backward passes) and FS-PINN (residual on forward-SDE points, per-sample u_t). Bug found and fixed along the way: u_t was a batch-summed scalar until t was made per-sample.

`scripts/baseline_costs.py 20` (CPU, B=64, N=20): loss at the exact solution (pure bias) and cost per iteration:

| loss | loss @ exact | time vs EM | paper's reported time vs EM |
|---|---|---|---|
| EM | 1.20e-1 | 1.0x | 1x |
| Un-EM (M1=M2=5) | -5e-6 | 2.0x | 1.79x |
| Heun | 1.9e-4 | 34x | 42.9x |
| FS-PINN | 2e-14 | 15.9x | 32.07x |

So the bias elimination and the qualitative cost ordering of the paper reproduce; the accuracy ordering does not at this scale. Un-EM gives unbiasedness at ~2x EM, which is the bar any new method must beat.

## 13. Gradient bias and variance per cost (round 5; scripts/grad_variance.py, BSB d=20, N=20, B=64, 300 reps, CPU)

Model u = (1+theta) u*, at theta=0 the true gradient is 0, so the mean of dL/dtheta is pure estimator bias.

| method | bias | std (per batch) | time/it | var x time |
|---|---|---|---|---|
| EM | 2.5e-1 | 1.8e-2 | 7 ms | 2.3e-6 |
| multishot M=2 / M=10 | 2.5e-1 / 2.6e-1 | 1.5e-2 / 1.0e-2 | 7 / 11 ms | 1.6e-6 / 1.1e-6 |
| Un-EM M1=M2=1 | 6e-4 (noise level) | 8.4e-3 | 8 ms | 5.7e-7 |
| Un-EM M1=M2=2 | -6e-5 | 4.1e-3 | 9 ms | 1.6e-7 |
| Un-EM M1=M2=5 | -1e-4 | 1.6e-3 | 11 ms | 2.7e-8 |
| Un-EM M1=M2=10 | 9e-6 | 7.7e-4 | 15 ms | 9.0e-9 |

- EM and multi-shot EM: bias is ~14x their per-batch std, so no amount of extra data fixes the gradient. Multi-shot only cuts variance, not bias (same as the paper's claim).
- Un-EM: bias consistent with 0 (|bias| <= std/sqrt(300)); std falls roughly as 1/M (variance ~ 1/M^2, as expected for a product of two M-shot averages), and variance x time keeps improving up to M=10 on CPU at this size. Even M1=M2=1 beats EM on variance.
- (The K* column printed by the script is meaningless for Un-EM: its bias estimate is below the sampling noise.)
- Implication for the project: the bias problem is already solved by Un-EM at ~2x cost with variance below EM; a new estimator has to beat Un-EM's variance-per-cost, not EM's bias. Candidate gaps (not yet tested): adaptive/optimal shot allocation across time steps or training stages, cost reduction of Un-EM at large M (shots share the base point), and the terminal-loss/Milstein route (NOTES 7-9).

HJB d=100 reference: Monte Carlo with 4M samples gives u(0,0) = 4.5901 for two seeds, which matches the value I recall from Han-Jentzen-E (4.59). That recollection is from memory, not re-read from the paper.

## 14. Shot allocation and batch-vs-shots (round 6)

**Per-step shot allocation (negative).** `scripts/shot_allocation.py` (BSB d=20, N=20, 300 reps): per-step gradient-variance constants c_n (var ~ c_n/M^2) vary only 0.52-1.94 of the mean (monotone increasing in t), so the optimal M_n ~ c_n^(1/3) is 4..6 around the uniform 5. Theory: variance ratio optimal/uniform = 0.95 (best case 5%). Measured at equal budget (100 shots): uniform std 1.57e-3, optimal 1.59e-3; both unbiased (|bias| < 2 SE). No gain; `onestep_loss(..., ms=[...])` kept (tested).

**Batch B vs shots M (`scripts/batch_vs_shots.py`, var x time, x1e-9, lower is better; BSB d=20 at the exact solution):**

| M \ B | 16 | 64 | 256 |
|---|---|---|---|
| 1 | 1820 | 597 | 172 |
| 2 | 397 | 142 | 48 |
| 5 | 83 | 26.6 | 17.4 |
| 10 | 24.5 | 7.9 | 7.2 |
| 20 | 6.9 | 3.6 | 2.9 |

Gradient variance x wall time keeps falling with M up to the largest value tried: the paper's setting (M=5, B=64) is ~7.5x less efficient than M=20, B=64 by this metric, because variance falls ~1/M^2 while time grows far slower than M on CPU at this size. Caveats: measured at the exact solution (residual noise only; away from it the signal dominates), CPU timings with small nets, and the paper's own ablation (M up to 50) shows little RL2 change for soft BSB, so lower gradient variance may not translate into better RL2. An equal-wall-time training comparison is needed, but at our CPU scale training RL2 is optimisation-limited (EM = Un-EM, NOTES 12), so it would likely show nothing; needs the GPU-scale setting.

Status: no candidate yet beats Un-EM in a way that could carry a paper. Honest summary for the user: the research premise is largely pre-empted by Un-EM-BSDE and Park & Tu.

## 15. Equal-compute training, BSB d=20, N=8 (round 7; scripts/equal_time.py, 3 seeds, cosine lr 1e-3, 3x64 Mish, batch 64)

Compute matched by calibrated seconds/iteration (em 0.0188, unem M=5 0.0340, unem M=20 0.0578; CPU, single run each): EM 6000 its, Un-EM M=5 3300 its, Un-EM M=20 1950 its. (The 9 runs shared the machine, so the logged elapsed times (119 / 179 / 316 s) are inflated unevenly; the match is by iterations x calibrated s/it, not by those times.)

| method | iterations | final RL2 (mean +- sd, 3 seeds) |
|---|---|---|
| EM | 6000 | **0.0251 +- 0.0010** |
| Un-EM M=5 | 3300 | 0.0308 +- 0.0007 |
| Un-EM M=20 | 1950 | 0.0323 +- 0.0005 |

Plain EM is best at equal compute and the ordering is outside seed noise. This is the opposite of the paper's headline (Un-EM beats EM), and also differs from NOTES 12 (a tie at equal iterations): when compute rather than iterations is matched, the cheaper loss wins. Reading: at this scale RL2 (~0.03) is limited by optimisation (number of Adam steps), not by the one-step bias (NOTES 10: ~0.12 loss at the exact solution, NOTES 13: gradient bias 14x batch std), so cheaper iterations win. Lower gradient variance at M=20 (NOTES 14) did not turn into lower RL2. The paper's regime (4x512 net, 1e5 its, GPU, RL2 ~ 1e-3 to 1e-2) is where the bias floor is reached; we cannot reach it on this CPU. Untested explanation, not a finding.

## 16. Long equal-compute run: the bias floor appears (scripts/long_run.sh, BSB d=20, N=8, 2 seeds)

Same setup as section 15 but 6.7x longer: EM 40000 its vs Un-EM (M1=M2=5) 22000 its (compute matched by the calibrated s/it of section 15; the 4 runs shared the CPU).

| method | iterations | RL2 seed 0 | RL2 seed 1 |
|---|---|---|---|
| EM | 40000 | 0.00814 | 0.00836 |
| Un-EM M=5 | 22000 | 0.00246 | 0.00222 |

Un-EM is ~3.5x more accurate at equal compute. **This reverses section 15**, where EM won at 6000 vs 3300 iterations (0.0251 vs 0.0308): there training was optimisation-limited; by 40000 iterations EM has reached a bias floor (~0.008) that Un-EM, being unbiased (NOTES 10, 13), keeps going below. Direction and rough size match the paper (EM 3.5e-3 vs Un-EM 0.8e-3 at 100-D); absolute values differ (different d, N, net, training length). Only 2 seeds, one configuration, and the Un-EM logs show the short-run EM-wins result was a regime effect, not a property of the methods. This is the first result in this repo that reproduces the paper's accuracy ordering.

## 17. Full re-run from scratch (scripts/reproduce_all.sh; outputs in results/repro/, git-ignored)

Every experiment of sections 1-15 was re-run end to end (seeds fixed). Result: all reproduce; only one discrepancy, which was a bug.

| item | original | re-run |
|---|---|---|
| tests | 13 pass | 13 pass (now 14 with the regression test below) |
| beta toy1d euler / milstein_x / milstein | 0.96 / 1.33 / 2.02 | 0.96 / 1.33 / 2.02 |
| beta bsb euler / milstein / euler exactz | 0.98 / 1.81 / 2.02 | 0.98 / 1.81 / 2.02 |
| beta hjb euler / milstein / milstein_x | 1.01 / 1.06 / 1.01 | 1.01 / 1.06 / 1.01 |
| beta hjb gradz euler / milstein | 1.04 / 2.00 | 1.04 / 2.00 |
| beta bsb **milstein exactz** | 4.28 | **2.08 (bug)** -> 4.28 after fix |
| beta along training (bsb, toy) | 0.97..1.01 / 1.69..2.18 | identical |
| Milstein/Euler time, d=100, n=64 / 256 / 1024 | 12 / 25 / 26x | 10.3 / 22.6 / 27.2x (timing noise) |
| loss at exact: EM / Un-EM / Heun / FS-PINN | 0.120 / -5e-6 / 1.9e-4 / 2e-14 | same |
| cost vs EM: Un-EM / Heun / FS-PINN | 2.0 / 34 / 15.9x | 2.1 / 35.2 / 16.6x |
| grad variance, shot allocation, batch-vs-shots | NOTES 13-14 | identical biases and stds; times within ~10% |
| HJB d=100 reference | 4.5901 | 4.5901 |
| 3-seed repro RL2: EM / multishot / Un-EM | 0.0334 / 0.0335 / 0.0335 | same |
| equal-compute RL2: EM / Un-EM5 / Un-EM20 | 0.0251 / 0.0308 / 0.0323 | same |

**Bug found by the re-run:** the closed-form Milstein terms (added when optimising cost, NOTES 9) ignored a `z_fn` replaced on the model instance, so the exact-Z study silently used the MLP's own Jacobian (beta 2.08 instead of 4.28). Fixed in `DeepBSDENet.milstein_y_terms` (returns None when `z_fn` is overridden) with a regression test. The training runs and every other study were unaffected, since they use the network's own Z.

The long run of section 16 was run once (2 seeds, ~30 min); it was not repeated.

## 18. Gradient-correction variance rate, literature check, AI-policy check (round 25)

**Gradient vs loss beta** (`scripts/rates_grad.py`: variance of grad_theta (L_l - L_{l-1}) over all network parameters, per path, levels 1-5, n=256, 150-200 reps, one seed; indicative):

| problem | scheme | beta_loss | beta_grad | beta_grad - gamma |
|---|---|---|---|---|
| toy1d | euler | 1.13 | 1.13 | 0.13 |
| toy1d | milstein | 2.17 | 1.99 | 0.99 |
| bsb d=5 | euler | 0.98 | 1.03 | 0.03 |
| bsb d=5 | milstein | 1.89 | 1.35 | 0.35 (below the 0.5 gate) |

Euler: gradient and loss rates agree (~1, no go). Milstein: the gradient rate is lower than the loss rate on BSB (1.35 vs 1.89), so the loss-rate gate of NOTES 7-8 overstates what SGD gets there. An unbiased finite-variance gradient claim would need the gradient rate, and on BSB it does not clear the gate even with Milstein.

**Literature check (see docs/LITERATURE.md).** MHDBR (arXiv 2611.10570) exists and matches the external summary (Han, Ji, Xv, 7 Nov 2026; theory assumes exact minimisation; quantitative result needs z-independent generator; RTX 4090, 10 runs). Heun repo and its run command verified. "Han & Ji 2023 multi-step + MLMC" could NOT be found on arXiv: unverified, do not cite.

**IJCAI generative-AI policy (read directly from ijcai.org/generative_ai_policy, last updated 11 Nov 2026):** "AI tools must not be used to generate new content, such as text, ideas, arguments, analyses or references"; authors may use AI only to polish text they wrote; AI research outputs must be labelled; the page does not address AI for coding/experiments; sanctions are under the Authors' Code of Conduct (not read). The main-track CFP separately says AI "can be used in the research". Consequence for this project: the research ideas, analyses and write-ups in docs/ were AI-generated, so none of that text/analysis may be reused as the authors' own content in a submission. Authors would need to originate their own ideas and analysis (the code and measurements are reproducible artefacts; whether AI-assisted experiments need labelling is a question for the programme chairs).

## 19. Workstream B feasibility: adaptive conditional-MC branch allocation (round 26; scripts/b_allocation_potential.py)

Setting: MHDBR-style J=1 Z-target S_z(x) = (1/K) sum_k Y(t_{i+1}, X'_k) dW_k / h (arXiv 2611.10570, eq. 3.4 / Algorithm 1 as read by a fetch agent), exact future Y so only conditional-MC noise is measured; BSB. Per-state variance v_i(x) = sum_c Var_k[target_c] from K_pilot=200 branches. Noise ratio = (noise with optimal allocation K_i(x) ~ sqrt(v_i(x))) / (uniform allocation, same total branches); lower is better.

| setting | target | p95/p5 spread of v over states | time-only allocation | time + state allocation |
|---|---|---|---|---|
| d=5, N=10 | raw | 5.6 | 1.000 | 0.933 |
| d=5, N=10 | centered | 7.1 | 0.995 | 0.895 |
| d=20, N=20 | raw | 2.5 | 1.000 | 0.982 |
| d=20, N=20 | centered | 3.4 | 0.995 | 0.960 |

- **Adaptive allocation is a weak lever**: at most ~10% less target noise (d=5), ~4% (d=20); allocation over time alone gains nothing. Needs integer K_i(x) >= 1, pilot samples and per-state bookkeeping, so the practical gain is smaller still. As stated ("allocate branches across time steps and states") the Workstream B hypothesis is not supported by this measurement.
- **Centering is a strong lever**: using Y(t_{i+1}, X') - Y(t_{i+1}, x) instead of Y(t_{i+1}, X') (still unbiased since E[dW] = 0; uses only the already-known future function at the outer state) cuts mean target variance from 125 to 2.6 (d=5, ~48x) and 1.5e4 to 35 (d=20, ~420x). Reduces the C/(hK) conditional-MC term of MHDBR's error bound accordingly. This is a textbook control variate, not a new idea, and arXiv 2608.27369 (Deep-Control BSDE; "frozen linear-response baseline", antithetic pairing) appears to use something similar (abstract level only). Whether MHDBR itself centres is unknown (code not opened).
- Caveats: exact future Y (no network error), BSB only (multiplicative noise; HJB not tested), one seed, J=1 only, no training run. Variance of the target is not the same as final accuracy: MHDBR's own paper notes conditional variance reduction need not improve SGD variance or generalisation.
- Novelty audit (abstract-level, arXiv search only, NOTES 18 style): no hit proposing pilot-variance non-uniform allocation of branches; nearest: 2603.14721 (local multi-path MC averages in DBDP), 2608.27369 (finite branches with variance reduction), Becherer-Turkedjiev 1412.3140 (multilevel BSDE sample allocation), nested-simulation allocation papers outside BSDE.

## 20. Workstream B close-out: centring is already used; branch-mean centring biases the target (round 27)

**Fetch-agent reading (read-only; parts unread, see below):**
- arXiv 2608.27369 (Deep-Control BSDE): Z-label subtracts a baseline and uses antithetic pairing (T^cv = B_n + [Psi - b_n - B_n^T w] w / h; baselines from a frozen linear response or the future Z at the noise-free point). Y-target not centred. Branches uniform per state; variance estimate used only for monitoring/gating; adaptive allocation listed as future work.
- arXiv 2603.14721 (Han, Ji, Li): plain conditional averages, no baseline, no allocation rule.
- MHDBR repo (`mhdbr/euler_startup.py`, agent read the full file): the Z-target subtracts the **sample mean across branches** from Y_{i+1} before multiplying by dW/h (the paper's Algorithm 1 as read has no such term); Y-target uncentred; K_batch and M_branch are constants for every level. Examples folder, `__init__.py` and the actual K/N values were not read. Tail of both papers (experiments) summary-only.
- I did not run or clone any third-party code.

**Numerical check on my own implementation (scripts/b_centering_bias.py; BSB d=5, N=10, step 5, 100 states x 300 reps; reference = centred estimator with K=100000):**

| K | raw: rel MSE | function-of-x centring: rel MSE | branch-mean centring: rel bias (1/K prediction) | branch-mean: rel MSE |
|---|---|---|---|---|
| 2 | 164.8 | 3.38 | 0.498 (0.500) | 1.86 |
| 4 | 82.0 | 1.68 | 0.252 (0.250) | 1.26 |
| 8 | 41.3 | 0.83 | 0.131 (0.125) | 0.71 |
| 16 | 20.5 | 0.41 | 0.068 (0.0625) | 0.38 |
| 64 | 5.1 | 0.10 | 0.025 (0.016) | 0.10 |

Branch-mean centring shrinks the J=1 target by exactly (K-1)/K (an algebraic fact for i.i.d. branches), matching the measured relative bias to within sampling noise (noise floor of the bias column ~ sqrt(MSE/300); for raw and function-of-x centring the "bias" column is at that floor, so those are unbiased). At small K it trades bias for lower variance, and the two centred versions have equal MSE by K=16. If the repo's Z-target really is mean-centred as the agent read it, the learned Z is biased low by about 1/K (12.5% at K=8, 1.6% at K=64) relative to the paper's formula; whether this matters for the paper's reported errors is untested and would be for the authors to check.

**Workstream B conclusion (B5):** both candidate levers are already covered by existing work or weak: adaptive allocation gains <=10% (NOTES 19) and has no prior art found, but is too small; centring (large gain, 50-400x target variance) is a known control variate used by Deep-Control BSDE and, in a biased form, by the MHDBR repo. No publishable novelty established; B4 (centred-vs-raw regression test) was not run since centring is not new. Workstream B closed.

Policy reminder (NOTES 18): IJCAI forbids AI-generated ideas/analyses in submissions; everything in these notes is AI-generated and must not be the basis of an authors' contribution without their own work.

## 21. Review of external status report "deep-research-report (7)" (2026-12-03)

The report concludes: pause the BSDE debiasing line, write at most a negative-results note, and consider a pivot (POMDP off-policy evaluation with belief-state control variates). Checked against this repo:

**Consistent with our measurements:** Euler beta~1 = gamma (NOTES 6-8); Milstein beta~2 at 22-27x cost (NOTES 9); gradient-correction beta 1.35 (NOTES 18); Un-EM vs EM RL2 ~0.0023 vs ~0.0083 at equal compute, 2 seeds, d=20 (NOTES 16); centring variance cuts 48x at d=5 and 420x at d=20, (K-1)/K shrinkage (NOTES 19-20).

**Not supported by this repo, do not repeat:**
- "Milstein gamma ~ 4 (Hessian cost ~ N^2)": we measured a constant-factor cost increase (~25x at d=100), not a changed exponent in the number of time steps.
- "Correcting the bias (x K/(K-1)) only yields minute improvement in final PDE error in our tests": that test was NOT run (NOTES 20, B4 skipped). The shrinkage is verified on our own implementation only; the effect on MHDBR's reported errors is unmeasured, and the MHDBR repo was read by a fetch agent, not run.
- "No unbiased gradient estimator with finite variance can be constructed": we showed the multilevel-over-dt construction fails; Un-EM and Heun are unbiased alternatives. The statement is too broad.
- Citations (Shi & Cornish AISTATS'21, Gerstner et al. 2021) and the claim that no POMDP-OPE belief-state control-variate work exists are unverified here.
- "Allocation gain 6-10%": ours is <=10% in the best case, negligible at higher d; fine.

**Policy (NOTES 18):** the pivot suggestion is itself an AI-generated idea; under the IJCAI 2027 AI policy it cannot serve as the authors' contribution. Choosing a direction is the authors' decision. The repo stays as a reproducible negative-results record.

## 22. Target venue switched to ICML 2027; C1 centring-correction test (2026-12-03)

**Venue facts** (read by a fetch agent from icml.cc CFP/author pages; the homepage blog post and the quotas page were not read): 44th ICML, Rio de Janeiro, Jul 31-Aug 6 2027. Submission site opens Jan 8 2027; abstract Jan 14; full paper Jan 22 (AOE, no extensions). 8 pages body, references/impact statement/appendix unlimited. Double-blind (anonymous code zip or frozen anonymous link). Reciprocal-reviewer rule, max 20 submissions per author, desk rejection for non-compliance. A submission-process update was promised by Dec 15 2026: recheck then.

**AI policy (replaces the IJCAI caveat of NOTES 18 for this target):** AI use is permitted if disclosed and authors stay fully responsible; an AI Disclosure Statement is required for substantive use (ideas, hypotheses, proofs, experimental design, substantial code, analysis, literature review, drafting). So the AI-generated work in this repo is usable only with such a statement and with the authors verifying it. Undisclosed substantive use risks desk rejection. This does not change the novelty problem: every candidate so far is closed or known (NOTES 20, 21).

**C1 (scripts/b_centering_bias.py, own implementation, BSB J=1 Z-target, exact future Y, 300 reps, 100 states; "bias" column of raw/exact-centred is at the sampling-noise floor):** adding the K/(K-1)-corrected branch-mean estimator.

| d | K | exact-centred mse | mean-centred bias / mse | corrected bias / mse |
|---|---|---|---|---|
| 5 | 4 | 1.66 | 0.249 / 1.27 | 0.077 / 2.11 |
| 5 | 16 | 0.42 | 0.069 / 0.38 | 0.035 / 0.43 |
| 20 | 8 | 2.95 | 0.154 / 2.40 | 0.104 / 3.12 |
| 20 | 64 | 0.37 | 0.039 / 0.34 | 0.038 / 0.35 |

The correction removes the (K-1)/K shrinkage (bias falls to the noise floor) and its MSE matches function-of-x centring. At small K the uncorrected estimator has lower MSE (bias-variance trade); by K>=16 they are equal. This is a target-level test only: the end-to-end effect on a trained Z-network (the report's claim of "minute improvement") is still not measured. C2 (novelty audit of the POMDP-OPE pivot, citation verification) remains open in the loop.

## 23. Citation verification, pivot novelty audit, BSDE gap scan, recommendation (round C2/C3, 2026-12-03)

Source: one read-only fetch agent (arXiv listing/search pages, PMLR, icml.cc). arXiv keyword search matches titles/abstracts only, so "not found" is not proof of absence; Semantic Scholar rate-limited, OpenReview not searched; full texts not read.

**Citations in report (7):**
- Shi & Cornish, AISTATS 2021 (PMLR 130:3925-3933, "On Multilevel Monte Carlo Unbiased Gradient Estimation for Deep Latent Variable Models"): exists; MLMC debiasing of ELBO/IWAE gradients. Fine as a citation for MLMC gradient debiasing, but the report's paraphrase "only if beta>gamma" was not checked against the text.
- Gerstner et al. 2021 = arXiv 2102.08734 "Multilevel Monte Carlo learning": exists but it is about training networks to replace MC estimates of SDE functionals with multilevel estimators. It is NOT about unbiasing gradients; the report's description is wrong.
- "Reward-shaping control variates for OPE, ICML 2026": not found. Do not cite.
- "Off-policy confidence sequence by Shi et al.": attribution appears wrong (Karampatziakis et al. 2102.09540; Waudby-Smith et al. 2210.10768; neither is POMDP).

**Pivot (belief-state control variates for POMDP OPE):** no paper found in abstracts using a belief/posterior control variate for IS/DR estimators; nearest: Tennenholtz et al. 1909.03739, Nair & Jiang 2109.10502, Bennett & Kallus 2110.15332. This is absence in an abstract-level search, not evidence of novelty. Doing it properly needs theory plus experiments in a new field, from a standing start, in 5-6 weeks, and nothing in this repo supports it.

**BSDE gap scan (2026):** nothing found on Un-EM follow-ups, adaptive inner shots M, or bias-floor-aware/scheduled training (search limited; not exhaustive). Closest: Park & Tu 2505.01078 (Heun, NeurIPS 2025), Takahashi et al. control-variate Deep BSDE (JCP 2022), Würschmidt 2508.14215, Gnoatto et al. 2501.09727.

**ICML 2027:** blog (24 Nov) confirms two-stage review, contribution-type selection, mandatory AI disclosure, 20-submission cap. Nothing dated after Dec 1 yet; the Dec 15 submission-process update is still pending, recheck then.

**Recommendation (main track).** Do not submit the multilevel-debiasing paper: it is a negative result and the debiasing problem is solved by Un-EM/Heun. The only direction the repo's own measurements point to is *efficiency of Un-EM*: NOTES 14 measured ~7.5x lower gradient-variance x wall-time at M=20 vs the paper's M=5 (CPU, exact-solution residual only), and NOTES 15-16 showed the EM-vs-Un-EM ordering depends on training length (bias floor). A paper would need a GPU-scale equal-compute study at 100-D showing that a changed M (or an M schedule) improves final RL2, plus a principled rule for choosing M. That is untested, the gap scan was shallow, and it is an engineering-flavoured contribution that may be judged incremental. Probability of a main-track-quality result by Jan 22 is low; a decision should be made after one GPU run of `configs/paper_regime_bsb100.yaml` with M in {5, 20}. If that shows no RL2 gain, stop and write the reproducibility/negative-results note (workshop/arXiv). Choosing the direction is the authors' call.

**Draft AI Disclosure Statement (ICML 2027; edit to match what is actually used).** "An AI coding assistant (Claude, Anthropic) was used to write the experimental code, run the experiments, and perform literature searches (via fetch sub-agents); it also proposed the research questions investigated in the early stages of this work (randomized multilevel debiasing, adaptive branch allocation) and drafted the analysis notes. The authors reviewed the code and results, [state what you verified, e.g. re-ran key experiments, read the cited papers]. All citations were checked by the authors against the sources. AI was not used for [list]." Items the authors must verify before signing: every number in NOTES 6-22, unit tests (14), citations (LITERATURE.md), and the MHDBR repo claim (read by an agent, never run).

## 24. Scaled 100-D run on the Apple GPU (MPS): the guide's "full-scale run" gate (2026-12-03)

Setting (all three jobs ran concurrently on one Apple-silicon GPU, so times are shared-device and only roughly comparable): BSB d=100, N=50, batch 64, 3x128 Mish, 20000 Adam its, cosine lr 1e-3, soft terminal weight lam=1/dt (our choice), x0 alternating 1/0.5, 256 test paths, seed 0 only. Paper regime (4x512, N=100, 1e5 its) measured at ~0.7-0.85 s/it on MPS (~22 h per run), so it was not run. `scripts/train_onestep.py` now accepts `BSDE_DEVICE=mps` (correctness of the losses on MPS is supported only by the runs below matching the CPU RL2 scale at it 10/20; not independently tested).

| it | EM | Un-EM M=5 | Un-EM M=20 |
|---|---|---|---|
| 1000 | 0.0315 | 0.0446 | 0.0316 |
| 5000 | 0.0187 | 0.0150 | 0.0182 |
| 10000 | 0.0107 | 0.0112 | 0.0103 |
| 15000 | 0.0098 | 0.0088 | 0.0117 |
| 20000 | 0.00911 | 0.00913 | 0.00914 |
| wall time (s) | 3945 | 4094 | 4302 |

**Result: no separation.** All three end at RL2 ~0.0091; wall times are within 9% of each other, so equal-iterations is nearly equal-compute here (the GPU hides the extra shots). Un-EM does not beat EM at this scale, and M=20 gives no gain over M=5, so the NOTES 14 variance-times-time advantage of M=20 did not translate into lower RL2 (consistent with the paper's own M ablation as noted in NOTES 14). One seed, so differences below ~0.001 are not resolvable. The curves fluctuate (e.g. Un-EM M=20 rose from 0.0103 to 0.0117 between its 10000 and 15000), which is evaluation/optimisation noise.

Caveat on interpretation: the shared plateau ~0.009 also appeared for EM at d=20 (NOTES 16), where Un-EM went below it; here none escaped it in 20000 its. We did not test whether the plateau is optimisation, network capacity (3x128), or N=50 discretisation; any such explanation is untested. This does NOT reproduce the paper's 100-D gap (EM 3.5e-3 vs Un-EM 0.8e-3), and does not contradict it either, since our network, N and training length are far smaller.

## Guide decision-tree status (docs/research_report.md section F)

| node | status |
|---|---|
| Novelty gap? | No for the one-step loss (NOTES 11, 21, 23): Un-EM and Heun already remove the bias |
| Baseline reproduction (gate: within 1.5x of reported) | d=20: ordering reproduced after long training (NOTES 16). 100-D: scaled run only, ordering NOT reproduced (NOTES 24); paper-size run not done (needs ~22 h/run) |
| Estimator unbiased? | Yes for capped levels (tests); dt-levels cannot remove the one-step bias (NOTES 10) |
| Feasible beta>gamma? | Euler no (beta~1=gamma); Milstein beta~2 but ~25x cost, gradient beta 1.35 (NOTES 6-9, 18) |
| Fallback: biased MLMC / control variates | Milstein route measured; control-variate centring known (NOTES 20); allocation <=10% (NOTES 19) |
| Improvement on toy PDE / error-time benefit at 100-D | Not observed (NOTES 15, 24) |
| Terminal node | Stop: "No effective win" (P). Only a negative-results/reproducibility note remains |
