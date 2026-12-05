#!/usr/bin/env bash
set -uo pipefail
O=results/snv_p138
P='ens:snv_p125a_c+mask:snv_p126_gate_i80+fb:anch|snv_p125b_c+mask:snv_p126_gate_i80+fb:anch|snv_p125e_c+mask:snv_p126_gate_i80+fb:anch'
F='ens:snv_p133a_c+mask:snv_p126_gate_i80+fb:anch|snv_p133b_c+mask:snv_p126_gate_i80+fb:anch|snv_p133e_c+mask:snv_p126_gate_i80+fb:anch'
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_GUARD=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1
V5="SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none"
R=results/snv_p133/devb_rows_product.json
env SNV_FEAT=data/snv_p_feat_v4 uv run --no-sync python snv_diag/p37_cv_music.py "$P" set=devB n=24 ref=$R conds=clean,mus10,mus0,clap0 out=$O/cvm_product.json > ../$O/cvm_product.log 2>&1; echo CVM_P $?
env $V5 uv run --no-sync python snv_diag/p37_cv_music.py "$F" set=devB n=24 ref=$R conds=clean,mus10,mus0,clap0 out=$O/cvm_cand5f.json > ../$O/cvm_cand5f.log 2>&1; echo CVM_F $?
env SNV_FEAT=data/snv_p_feat_v4 uv run --no-sync python snv_diag/p56_yodas.py run "$P" out=$O/yodas_product.json > ../$O/yodas_product.log 2>&1; echo YD_P $?
env $V5 uv run --no-sync python snv_diag/p56_yodas.py run "$F" out=$O/yodas_cand5f.json > ../$O/yodas_cand5f.log 2>&1; echo YD_F $?
