#!/bin/bash
# Re-runs every experiment behind docs/NOTES.md sections 1-15 from scratch. Outputs: results/repro/*.txt
# Timing-sensitive scripts run one at a time first; training runs go in parallel afterwards. ~30-40 min on a laptop CPU.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
OUT=results/repro; mkdir -p "$OUT"
while pgrep -f "scripts/equal_time.py" > /dev/null; do sleep 20; done   # don't skew timings
r() { name=$1; shift; echo "== $name"; "$PY" "$@" > "$OUT/$name.txt" 2>&1; }

r tests -m pytest -q
# NOTES 1-5: estimator unbiasedness is covered by the tests above.
# NOTES 6-7: variance decay beta
for s in euler milstein_x milstein; do r rates_toy1d_$s scripts/rates.py toy1d 1 6 20000 $s; done
for s in euler milstein; do r rates_bsb5_$s scripts/rates.py bsb 5 6 20000 $s; done
r rates_bsb5_euler_exactz   scripts/rates.py bsb 5 6 20000 euler exactz
r rates_bsb5_milstein_exactz scripts/rates.py bsb 5 6 20000 milstein exactz
for s in euler milstein_x milstein; do r rates_hjb5_$s scripts/rates.py hjb 5 6 20000 $s; done
for s in euler milstein; do r rates_hjb5_${s}_gradz scripts/rates.py hjb 5 6 20000 $s gradz; done
# NOTES 8: beta along training
r trained_rates_bsb5  scripts/trained_rates.py bsb 5 600
r trained_rates_toy1d scripts/trained_rates.py toy1d 1 600
# NOTES 9: Milstein cost
for n in 64 256 1024; do for d in 5 25 100; do r timing_bsb_d${d}_n$n scripts/timing.py bsb $d $n 16; done; done
# NOTES 10, 12: one-step bias and cost
r bias_at_exact_d20   scripts/bias_at_exact.py 20
r baseline_costs_d20  scripts/baseline_costs.py 20
# NOTES 13-14: gradient variance studies
r grad_variance       scripts/grad_variance.py 20 300
r shot_allocation     scripts/shot_allocation.py 20 300 5
r batch_vs_shots      scripts/batch_vs_shots.py 20 150
# NOTES 15 calibration
for a in "em 1" "unem 5" "unem 20"; do set -- $a; r calib_$1_$2 scripts/equal_time.py $1 $2 0 0 8 20; done
# NOTES 11: HJB d=100 reference
r hjb_reference -c "from bsde_ml.problems import HJB; print(HJB(d=100).exact_y0(n=4_000_000, chunk=200_000, seed=0))"
# NOTES 12 + 15: parallel training runs (accuracy only, not timing)
for s in 0 1 2; do
  for k in em multishot unem; do OMP_NUM_THREADS=1 "$PY" scripts/repro_baselines.py $k 20 1500 $s > "$OUT/repro_${k}_s$s.txt" 2>&1 & done
done; wait
for s in 0 1 2; do
  OMP_NUM_THREADS=1 "$PY" scripts/equal_time.py em 1 6000 $s 8 20 > "$OUT/eqt_em_s$s.txt" 2>&1 &
  OMP_NUM_THREADS=1 "$PY" scripts/equal_time.py unem 5 3300 $s 8 20 > "$OUT/eqt_unem5_s$s.txt" 2>&1 &
  OMP_NUM_THREADS=1 "$PY" scripts/equal_time.py unem 20 1950 $s 8 20 > "$OUT/eqt_unem20_s$s.txt" 2>&1 &
done; wait
echo "ALL DONE" > "$OUT/DONE"
