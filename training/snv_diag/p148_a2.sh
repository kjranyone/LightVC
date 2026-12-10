#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
P=$(cat ../results/snv_p148/run.pid)
while kill -0 "$P" 2>/dev/null; do sleep 30; done
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1
uv run --no-sync python snv_diag/p148_where.py arm=run2 > ../results/snv_p148/a2.log 2>&1
echo "RUN2 $?" >> ../results/snv_p148/a2.log
uv run --no-sync python snv_diag/p148_where.py arm=judge2 > ../results/snv_p148/a2_judge.log 2>&1
echo "JUDGE2 $?" >> ../results/snv_p148/a2.log
