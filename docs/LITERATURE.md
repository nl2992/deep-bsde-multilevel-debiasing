# Literature inventory (what was actually read; see NOTES 11, 18)

| work | status | relevance |
|---|---|---|
| Park & Tu, "Integration Matters for Learning PDEs with Backward SDEs", NeurIPS 2025, arXiv 2505.01078; code github.com/sungje-park/heunbsde (Apache-2.0; documented: `python -m examples.runfile -c hjb -l bsdeheun`) | read (main text; appendix hyperparameters not) | one-step EM bias (dt-independent), Heun-BSDE, FS-PINN |
| Seo, Lee, Lee, "Unbiased and Second-Order-Free Training for High-Dimensional PDEs", ICML 2026, arXiv 2605.14643; code github.com/seojaemin22/Un-EM-BSDE (JAX; `python execute.py --problem BSB --loss UnEMBSDE --no-wandb`) | read (HTML; last ~9k chars summarised) | Un-EM-BSDE: strongest unbiased competitor |
| Han, Ji, Xv, "Deep backward multistep high-order regression methods ...", arXiv 2611.10570 (7 Nov 2026), code github.com/22w2e/MHDBR-for-high-dimensional-nonlinear-parabolic-PDEs | abstract + first ~40k chars read; experiments from a summary; repo not opened | multistep regression with conditional MC; theory assumes exact minimisation, quantitative result needs generator independent of z; experiments on an RTX 4090, 10 runs |
| Gerstner et al., "Multilevel Monte Carlo learning", arXiv 2102.08734 | abstract level | MLMC to generate neural-net training data for SDE functionals |
| Hutzenthaler & Nguyen, multilevel Picard for decoupled FBSDEs, arXiv 2204.08511 | abstract level | not neural training |
| Han & Ji 2023, "Solving BSDEs Based on Novel Multi-Step Schemes and Multilevel Monte Carlo" | **NOT VERIFIED**: two arXiv searches found nothing; cited in an external note only | would matter for "MLMC for BSDEs is not new" |
| Hu et al. 2025 (randomized smoothing, bias-variance), cited by Un-EM | not read | motivation of Un-EM |

Searches covered arXiv only (Semantic Scholar rate-limited). No paper found that applies randomized multilevel / Rhee-Glynn to the deep-BSDE training loss or gradient. Not proof of absence.
