#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
G='+mask:snv_p126_gate_i80+fb:anch'
mk() { echo "ens:snv_p$1a_c$G|snv_p$1b_c$G|snv_p$1e_c$G"; }
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1
uv run --no-sync python snv_diag/i13_bgm_dev_probe.py "$(mk 133)" "$(mk 144)" "$(mk 145)" n=30 pool=dev mix=0 conds=lead0,claplead15 out=results/snv_p147/bgm3.json > ../results/snv_p147/bgm3.log 2>&1
echo "BGM $?" >> ../results/snv_p147/run.log
