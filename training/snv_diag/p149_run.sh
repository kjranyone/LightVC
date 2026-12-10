#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p149
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1
F() { echo "ens:snv_p$1a_c+mask:snv_p126_gate_i80+fb:$2|snv_p$1b_c+mask:snv_p126_gate_i80+fb:$2|snv_p$1e_c+mask:snv_p126_gate_i80+fb:$2"; }
echo "=== bgm4 $(date -u +%T) ==="
[ -f ../$O/bgm4.json ] || uv run --no-sync python snv_diag/i13_bgm_dev_probe.py "$(F 144 anch)" "$(F 144 anchmu)" "$(F 145 anch)" "$(F 145 anchmu)" n=30 pool=dev mix=0 conds=lead0,claplead15 out=$O/bgm4.json > ../$O/bgm4.log 2>&1 || { tail -30 ../$O/bgm4.log; exit 1; }
uv run --no-sync python snv_diag/p149_pair.py > ../$O/pair.log 2>&1 || { tail -20 ../$O/pair.log; exit 1; }
grep -E '"branch"' ../$O/pair.json
echo "=== P149 DONE $(date -u +%T) ==="
