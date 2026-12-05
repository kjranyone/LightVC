#!/usr/bin/env bash
set -euo pipefail
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_GUARD=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_KS=0,12
O=results/snv_p133
sys_of() { echo "ens:snv_${1}a_c+mask:snv_p126_gate_i80+fb:anch|snv_${1}b_c+mask:snv_p126_gate_i80+fb:anch|snv_${1}e_c+mask:snv_p126_gate_i80+fb:anch"; }
if [ ! -f ../$O/swap_rows_xfront.json ]; then
  echo "=== xfront $(date -u +%T) ==="
  SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5 uv run --no-sync python snv_dev_eval.py "$(sys_of p125)" set=devA n=158 out=$O/swap_rows_xfront.json prereg=$O/prereg.yaml > ../$O/swap_xfront.log 2>&1 || { tail -20 ../$O/swap_xfront.log; exit 1; }
  tail -n 1 ../$O/swap_xfront.log | cut -c1-400
fi
if [ ! -f ../$O/swap_rows_xcirc.json ]; then
  echo "=== xcirc $(date -u +%T) ==="
  env -u SNV_F0V5 -u SNV_GATE_IF0 SNV_FEAT=data/snv_p_feat_v4 uv run --no-sync python snv_dev_eval.py "$(sys_of p133)" set=devA n=158 out=$O/swap_rows_xcirc.json prereg=$O/prereg.yaml > ../$O/swap_xcirc.log 2>&1 || { tail -20 ../$O/swap_xcirc.log; exit 1; }
  tail -n 1 ../$O/swap_xcirc.log | cut -c1-400
fi
uv run --no-sync python snv_diag/p133_swap.py
echo ALL_DONE $(date -u +%T)
