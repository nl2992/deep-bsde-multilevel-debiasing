# Go / no-go: randomized multilevel debiasing for deep BSDE training

> **Status: original hypothesis CLOSED (no-go); Workstream B CLOSED; line paused (NOTES 21).** Historical note, resolved: whether to start Workstream B (adaptive conditional-MC allocation for multistep regression, cf. MHDBR in docs/LITERATURE.md). That is a hypothesis, not an evaluated idea; it needs its own novelty audit. **Venue now ICML 2027 (NOTES 22; abstract Jan 14, paper Jan 22, AI use allowed with a disclosure statement).** Older IJCAI note: (NOTES 18): IJCAI forbids AI-generated ideas, analyses and text in submissions; the ideas and analysis in these docs were AI-generated and cannot be the basis of the authors' contribution without the authors' own work.

Status as of 2026-12-03 evening. Every claim links to a section of `docs/NOTES.md` (numbers there; none here are new). This is an assessment from CPU-scale experiments (d <= 100 timing only, d=20 training) and literature reading by fetch agents; it is not a final verdict on a GPU-scale study.

## Verdict: NO-GO on the idea as specified; conditional GO on a narrow pivot only if a GPU-scale test supports it

The central premise is that halving the time step (multilevel levels) lets a Rhee-Glynn telescoping sum remove the discretisation bias of the deep-BSDE training loss. The evidence says this holds only for a formulation nobody benchmarks against, and fails for the one that matters.

## What the measurements show

1. **Report formula error.** The loss formula printed in the report is biased; correct forms are the sum and single-term Rhee-Glynn estimators (NOTES 1, tested).
2. **Terminal-loss formulation (Han-style), plain Euler: gate fails.** Variance decay beta ~ 1 = cost exponent gamma on three problems, and it stays ~1 through training (NOTES 6, 8). An uncapped unbiased estimator has infinite expected cost or variance; capped versions debias only to the level Lmax (NOTES 2).
3. **Milstein fixes the rate but not the cost.** beta ~ 2 (toy, BSB, HJB with gradient-field Z), kept along training (NOTES 7, 8); but the correction needs a Hessian-type Jacobian term, ~25x Euler cost at d=100, not removable by a closed form or a Hutchinson trace without changing the objective (NOTES 9). It gives up the "second-order-free" claim, the same kind of overhead Park & Tu pay for Heun.
4. **One-step formulation (the one SOTA uses): the bias does not depend on dt.** At the exact solution the EM loss is ~0.12 for N = 5 to 80 while Un-EM is ~0 (NOTES 10). Park & Tu state the same (NOTES 11). Therefore telescoping over time-step levels cannot debias it. This is the decisive finding.
5. **Pre-emption.** Un-EM-BSDE (Seo et al., ICML 2026, arXiv 2605.14643) already removes the one-step bias at ~2x EM cost with no Hessians (NOTES 11, 12). Park & Tu (arXiv 2505.01078) cover the Stratonovich/Heun route. No paper found that applies multilevel/Rhee-Glynn to deep-BSDE losses (NOTES 11), but that search was arXiv-only and not exhaustive.
6. **No obvious improvement over Un-EM found.** Per-step shot allocation: at most 5% variance gain, none measured (NOTES 14). Gradient variance x time improves up to M=20 vs the paper's M=5 (NOTES 14), and at equal compute the ordering depends on training length: EM wins when training is short (NOTES 15: 0.025 vs 0.031 / 0.032, 6000 vs 3300 its) but Un-EM wins ~3.5x once EM reaches its bias floor (NOTES 16: 0.0083 vs 0.0023, 40000 vs 22000 its, 2 seeds). So the paper's accuracy claim for Un-EM does reproduce at d=20 given enough training; it also means Un-EM is the bar a new method must beat, not a weak baseline.

## Narrow niches that remain (none validated)

- **Terminal-loss Milstein variance-reduction note.** Real beta ~ 2, but 25x cost and no strong baseline in that formulation; weak for IJCAI.
- **Shot-count / batch trade-off for Un-EM (M >> 5).** Lower gradient variance per unit time (NOTES 14); needs a GPU-scale test to see whether RL2 improves. Incremental over the Un-EM paper, which already ablates M.
- **A different multilevel axis**: shots, not dt (e.g. randomised M with Rhee-Glynn weights over the number of shots). Un-EM is already unbiased for any fixed M, so multilevel would only target variance, which falls ~1/M^2 anyway. Not promising.

## Options for IJCAI 2027 (abstract Jan 4, full paper Jan 11, 23:59 AoE; 7 pages body + 2 references; double-blind) (NOTES 11)

- **A. Stop this paper; pick a different idea.** Most likely the highest-expected-value choice given ~5 weeks left and the pre-emption above. Use the existing scaffold, tests and baseline code for the next idea.
- **B. Negative/analysis paper**: "Why multilevel time-step debiasing cannot fix one-step BSDE losses": bias independent of dt (NOTES 10), beta/gamma analysis for terminal loss (NOTES 6-9). Honest and fast, but a negative result with a known theoretical explanation (Park & Tu already say the bias does not vanish with tau) is hard to place at IJCAI main track.
- **C. GPU-scale study of Un-EM shots/batch** (niche above). Needs GPU access we do not have in this setup; incremental.

## Risks

- Training results are CPU-scale (d=20, 3x64 nets, <= 40000 iterations). Short runs are optimisation-limited and mask the bias (NOTES 12, 15); the long run reproduces the paper's ordering at d=20 with 2 seeds (NOTES 16); 100-D and the paper's network size are untested. Conclusions about accuracy at scale are untested.
- Literature coverage: fetched via agents; Semantic Scholar was rate-limited; some paper appendices (Park & Tu hyperparameters) unread (NOTES 11). Novelty "negative" results may miss a relevant paper.
- Implementations of Un-EM, Heun and FS-PINN were written from paper descriptions, not from the authors' code; losses at the exact solution behave as the papers state (NOTES 12), but training behaviour is not validated against their numbers.
- IJCAI policy: AI may polish authors' own text only; AI-assisted math/experiments/analysis must be labelled in the paper (NOTES 11). Any paper from this project must be drafted by the authors.
- Time: the Jan 4 abstract is ~4.5 weeks away.

## Suggested next step

Treat the multilevel idea as closed unless a GPU run in the paper's regime (BSB/HJB d=100, N=100, 4x512, long training) shows a measurable gain from a new variant. Otherwise start a fresh idea evaluation (the report's own fallback is "pivot to a different strong idea"). This is a recommendation for the authors to decide; the code, tests and baselines remain reusable.
