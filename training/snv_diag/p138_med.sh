#!/usr/bin/env bash
set -uo pipefail
O=../results/diag_p138_med
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_F0V5_MED3=1 SNV_GATE_IF0=none HF_HUB_DISABLE_IMPLICIT_TOKEN=1
SNV_FEAT_VER=v5t5fm uv run --no-sync python snv_p125_feat.py only=cv,a0 workers=16 > $O/feat.log 2>&1; echo FEAT_EXIT $?
OMP_NUM_THREADS=4 SNV_DEV=cuda SNV_GUARD=1 P137_ARM=cand5fm uv run --no-sync python snv_diag/p137_out.py > ../results/snv_p137/out_cand5fm.log 2>&1; echo DEV_EXIT $?
env -u SNV_F0V5 -u SNV_F0V5_VETO -u SNV_F0V5_MED3 uv run --no-sync python snv_diag/p137_out.py sel cand5fm > $O/sel.log 2>&1; echo SEL_EXIT $?
F='ens:snv_p133a_c+mask:snv_p126_gate_i80+fb:anch|snv_p133b_c+mask:snv_p126_gate_i80+fb:anch|snv_p133e_c+mask:snv_p126_gate_i80+fb:anch'
OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda SNV_FEAT=data/snv_p_feat_v5t5fm SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_KS=0,7 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$F" set=devB n=81 out=results/diag_p138_med/devb_rows_cand5fm.json prereg=results/snv_p138/prereg.yaml > $O/devb.log 2>&1; echo DEVB_EXIT $?
uv run --no-sync python snv_diag/p96_pair_diff.py ../results/snv_p138f/devb_rows_cand5f.json $O/devb_rows_cand5fm.json $O/pair_devb_vs_c5f.json devB > $O/pair.log 2>&1; echo PAIR_EXIT $?
