#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1
echo "=== h_jnv $(date -u +%T) ==="
SNV_SWLOG=results/snv_p149/swlog_h.jsonl uv run --no-sync python snv_diag/p149_h.py
echo "=== done $(date -u +%T) ==="
