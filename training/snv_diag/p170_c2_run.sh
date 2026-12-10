#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p170
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_ESM=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
T03="ens:diag_p170_jf_xz03$G|diag_p170_jbf_xz03$G|diag_p170_jef_xz03$G"
for p in "$@"; do while kill -0 $p 2>/dev/null; do sleep 60; done; done
echo "=== step c (amend) xz03 eval $(date -u +%T) ==="
for t in jf jbf jef; do grep "^eval" ../results/diag_p170_${t}_xz03.train.log | tail -1 | cut -c1-300; [ -f ../results/diag_p170_${t}_xz03/last.pt ] || { echo "学習が失敗 $t"; exit 14; }; done
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "$T03" js=3,4,5,6,7,8 out=$O/ff432_c.json > ../$O/ff432_c.log 2>&1 &
A=$!
env $EV uv run --no-sync python snv_diag/p171_xdist.py jTf_xz03 memfrac=0.15 out=results/snv_p171/xd_c.json > ../results/snv_p171/xd_c.log 2>&1 || echo "xfd が失敗"
wait $A || echo "ff が失敗"
uv run --no-sync python ../$O/summary_c.py
uv run --no-sync python ../results/snv_p171/summary.py
echo "=== DONE $(date -u +%T) ==="
