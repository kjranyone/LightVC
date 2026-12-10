#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p169
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1
G="+mask:snv_p126_gate_i80+fb:anch"
P="ens:snv_p144a_c$G|snv_p144b_c$G|snv_p144e_c$G"
KE="ens:snv_p154a_k$G|snv_p154b_k$G|snv_p154e_k$G"
TT="ens:diag_p161_j$G|diag_p164_jb$G|diag_p167_je$G"
TF="ens:diag_p165_jf$G|diag_p168_jbf$G|diag_p168_jef$G"
TZ="ens:diag_p169_jf_fz$G|diag_p169_jbf_fz$G|diag_p169_jef_fz$G"
echo "=== ff432 product renderer $(date -u +%T) ==="
uv run --no-sync python snv_diag/p3_ff_probe.py copy ceil "$P" "$KE" js=3,4,5,6,7,8 out=$O/ff432_ra.json > ../$O/ff432_ra.log 2>&1 &
A=$!
uv run --no-sync python snv_diag/p3_ff_probe.py "$TT" "$TF" js=3,4,5,6,7,8 out=$O/ff432_rb.json > ../$O/ff432_rb.log 2>&1 &
B=$!
uv run --no-sync python snv_diag/p3_ff_probe.py "$TZ" js=3,4,5,6,7,8 out=$O/ff432_rc.json > ../$O/ff432_rc.log 2>&1 &
C=$!
wait $A; echo "ra $?"; wait $B; echo "rb $?"; wait $C; echo "rc $?"
echo "=== DONE $(date -u +%T) ==="
