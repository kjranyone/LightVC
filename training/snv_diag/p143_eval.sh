#!/usr/bin/env bash
set -uo pipefail
O=results/diag_p143_k64a
G='+mask:snv_p126_gate_i80+fb:anch'
A="ens:snv_p133a_c$G"
K="ens:diag_p143_k64a_c$G"
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_GUARD=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none
uv run --no-sync python snv_diag/p134_make.py arm=k143_k64a > ../$O/make.log 2>&1; echo MAKE $?
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K142_A,K143_K64A P139_CLOSE_OUT=$O/close.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close.log 2>&1; echo CLOSE $?
for t in a k64a; do
  S=$A; [ $t = k64a ] && S=$K
  uv run --no-sync python snv_diag/p3_ff_probe.py "$S" js=3,4,5,6,7,8 out=$O/ff216_$t.json > ../$O/ff216_$t.log 2>&1; echo FF_$t $?
  SNV_KS=0,7 uv run --no-sync python snv_dev_eval.py "$S" set=devB n=81 out=$O/devb_rows_$t.json prereg=$O/prereg.yaml > ../$O/devb_$t.log 2>&1; echo DEVB_$t $?
done
uv run --no-sync python snv_diag/p96_pair_diff.py ../$O/devb_rows_a.json ../$O/devb_rows_k64a.json ../$O/pair_devb_k64a_vs_a.json devB > ../$O/pair.log 2>&1; echo PAIR $?
