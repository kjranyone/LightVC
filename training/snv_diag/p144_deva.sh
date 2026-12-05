#!/usr/bin/env bash
set -uo pipefail
O=results/snv_p144
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_GUARD=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_KS=0,7
sys_of() { echo "ens:snv_${1}a_c+mask:snv_p126_gate_i80+fb:anch|snv_${1}b_c+mask:snv_p126_gate_i80+fb:anch|snv_${1}e_c+mask:snv_p126_gate_i80+fb:anch"; }
for pair in "c5f:p133" "c5fk64:p144"; do
  n=${pair%%:*}; c=${pair##*:}
  [ -f ../$O/deva_rows_$n.json ] || uv run --no-sync python snv_dev_eval.py "$(sys_of $c)" set=devA n=158 out=$O/deva_rows_$n.json prereg=$O/prereg.yaml > ../$O/deva_$n.log 2>&1; echo DEVA_$n $?
done
uv run --no-sync python snv_diag/p144_pool.py > ../$O/pool.log 2>&1; echo POOL $?
