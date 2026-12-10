#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V5=results/snv_p132_t3/last.pt
for k in 1 2; do
  uv run --no-sync python snv_ch16.py workers=12 k=$k > ../data/snv_ch16k$k.log 2>&1 || { tail -5 ../data/snv_ch16k$k.log; exit 1; }
  tail -1 ../data/snv_ch16k$k.log
done
