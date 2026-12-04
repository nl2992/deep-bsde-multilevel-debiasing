# Project TODO / loop state

Rule (borrowed in spirit from ARIS acceptance-gate idea): a loop may drive work but cannot declare success; a gate passes only with a logged number. After 2 rounds with no new evidence, change direction; after 4, stop and report.

## Done
- [x] Scaffold, tests (10), CI file, configs, README, NOTES
- [x] Terminal-loss multilevel estimators (sum / single-term), unbiasedness tests, rate script
- [x] Milstein fallback: beta ~2 (docs/NOTES 7-8); cost ~25x at d=100 (NOTES 9)
- [x] Located primary sources: Un-EM-BSDE = arXiv 2605.14643 (repo seojaemin22/Un-EM-BSDE); Park & Tu = "Integration Matters for Learning PDEs with Backwards SDEs", NeurIPS 2025
- [x] One-step EM / multi-shot / Un-EM losses implemented (src/bsde_ml/onestep.py)

## Open (in order)
- [x] 1. (inconclusive; see NOTES 10) Reduced-scale baseline reproduction on BSB d=20 (logs/repro_{em,multishot,unem}.out): check ordering EM > Un-EM error; 3 seeds
- [x] 2. (resolved: dt-multilevel cannot debias the one-step loss; bias is dt-independent) Decide formulation: multilevel debiasing must target the ONE-STEP loss bias (Tr[H^2]/2 term, Lemma 3.1), not only the terminal loss, to compete with Un-EM. Derive what "level" means there (e.g. dt halving of the one-step residual) and test beta
- [x] 3. (done, negative result; NOTES 11) Novelty audit vs Un-EM paper related work (Hu et al. 2025 randomized smoothing) + search Rhee-Glynn + PINN/BSDE
- [ ] 4. (blocked: 2 says no) If 2 gives beta > gamma: implement MLMC one-step loss, compare error-vs-time with Un-EM on BSB d=20
- [x] 5. (done, NOTES 12) Implement Heun-BSDE (spec in NOTES 11) and FS-PINN in onestep.py; compare at exact solution (bias) and reduced-scale RL2
- [x] 7. (done: negative; NOTES 13-15, RECOMMENDATION.md) (started: gradient variance/cost study done, NOTES 13; next: test adaptive shot allocation across time steps) Pivot study (new direction chosen by agent): terminal-loss formulation variance-reduction / Milstein cost; or Un-EM shot-allocation (variance) study. Decide after 5.
- [x] 6. IJCAI facts verified (NOTES 11); HJB d=100 ref = 4.5901 (matches recalled published value, NOTES 13)

## Log
- round 1: baselines running; sources found.
- round 2: reduced-scale ordering not reproduced (optimisation-dominated). Direct test at exact solution: EM one-step bias ~0.12, dt-independent; Un-EM ~0. Core premise fails for one-step loss. DECISION: stop expanding; report pivot to user. Items 3-6 remain open but depend on a new direction.
- round 3 (user: keep looping until told to stop): launched seeds 1,2 for em/unem; novelty + Park&Tu + IJCAI agents dispatched.

- round 3: novelty audit negative-for-overlap; IJCAI facts verified; Heun spec obtained. Next: seeds 1-2 results, implement Heun/FS-PINN bias test.
- round 4: 3-seed EM vs Un-EM RL2 tied (0.0334 vs 0.0335); Heun + FS-PINN implemented, tests pass (12); bias/cost table reproduces paper's qualitative ordering. Next: item 7 pivot study (Un-EM variance/shot allocation; terminal-loss Milstein cost) and HJB d=100 reference.
- round 5: grad_variance study: EM gradient bias 14x its std; Un-EM unbiased with std ~1/M. HJB ref 4.5901. Next: adaptive shot allocation study; Un-EM large-M cost.
- round 6: per-step shot allocation = negative (max 5% variance gain, none measured). Batch-vs-shots: var*time improves up to M=20 (7.5x vs paper's M=5), unverified for RL2. Next: decide terminal-loss Milstein route as a standalone variance-reduction note vs write final recommendation; test equal-time training at harder setting (small N, bigger d) if feasible.
- round 7: equal-compute training (N=8,d=20,3 seeds) launched: em 6000 its, unem5 3300, unem20 1950 -> logs/eqt_*.out
- round 8: equal-compute training: EM 0.0251+-0.0010 beats Un-EM M=5 0.0308 and M=20 0.0323 (NOTES 15). Wrote docs/RECOMMENDATION.md (verdict: no-go on dt-multilevel; narrow niches unvalidated). All TODO items closed or blocked on GPU/new-direction decision.
- round 9 (upkeep): removed stale baselines.py stubs; made onestep.py device-safe (CUDA untested); added scripts/train_onestep.py + configs/paper_regime_bsb100.yaml (CPU smoke test passes for em/unem/heun/fspinn); README refreshed; 13 tests + ruff pass. Remaining: nothing actionable without GPU or a direction decision.
- round 10 (no-op): no new files, no user notes, nothing running; waiting on GPU or a direction decision from the user.
- round 11 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 12 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 13 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 14 (no-op): nothing changed; still waiting on GPU or a direction decision. (2 matching processes seen were an unrelated project, hk-property-scanner; none are ICJAI runs).
- round 15 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 16 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 17 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 18 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 19 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 20 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 21 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 22 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 23 (no-op): nothing changed; still waiting on GPU or a direction decision.
- round 24: long equal-compute run (NOTES 16): Un-EM 0.0023 vs EM 0.0083 RL2 (2 seeds) -> reproduces paper ordering at d=20; section 15's EM-wins was a short-training regime effect. Full reproduction (scripts/reproduce_all.sh) running in background -> results/repro/. Repos pushed (private + public).
- round 25: gradient-vs-loss beta measured (NOTES 18); literature verified (docs/LITERATURE.md; Han&Ji 2023 unverified); IJCAI AI policy read; deps pinned (requirements-lock.txt); run metadata added to train_onestep; hypothesis marked closed. No new loop started.

## Workstream B (user-approved, round 26)
- [x] B1. MHDBR method extracted (K_i branches per outer state, error term C/(h K_i)); novelty search abstract-level (NOTES 19)
- [x] B2. Allocation potential measured: <=10% noise gain (NOTES 19) -> adaptive allocation as stated is weak
- [x] B3 (done, NOTES 20). Read full text of arXiv 2608.27369 and 2603.14721: do they centre the target / allocate branches? (decides novelty of centering)
- [x] B4 (not run: centring is not new). If centering is not already in MHDBR/2603.14721: test centred vs raw target inside an actual regression (network error included) on BSB d=5-20, J=1; measure error vs branches K
- [x] B5 (done: Workstream B closed, NOTES 20). Otherwise close B as 'known technique' and report
- round 26: B1, B2 done.
- round 27: B3-B5 done. Centring already used (Deep-Control BSDE; MHDBR repo with branch-mean centring -> (K-1)/K bias, verified on own implementation). Allocation gain <=10%. Workstream B closed. Loop stopped.

- round 28 (user: continue to completion): ICML target; C1 done; C2/C3 done (NOTES 22-23); scaled 100-D MPS run done (NOTES 24): EM = Un-EM5 = Un-EM20 = 0.0091 RL2. Guide decision tree reaches terminal node P (no effective win). Remaining only with a full GPU: paper-size run of configs/paper_regime_bsb100.yaml.
