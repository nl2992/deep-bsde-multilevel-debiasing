#!/bin/bash
# Long equal-compute run (EM 40000 its ~ Un-EM M=5 22000 its), BSB d=20 N=8, 2 seeds, single-threaded each.
cd "$(dirname "$0")/.." || exit 1
for s in 0 1; do
  OMP_NUM_THREADS=1 .venv/bin/python scripts/equal_time.py em 1 40000 $s 8 20 > logs/long_em_s$s.out 2>&1 &
  OMP_NUM_THREADS=1 .venv/bin/python scripts/equal_time.py unem 5 22000 $s 8 20 > logs/long_unem5_s$s.out 2>&1 &
done
wait
for f in logs/long_*.out; do echo "$f: $(tail -n1 $f)"; done
