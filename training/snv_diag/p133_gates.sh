#!/usr/bin/env bash
set -euo pipefail
P133='ens:snv_p133a_c+mask:snv_p126_gate_i80+fb:anch|snv_p133b_c+mask:snv_p126_gate_i80+fb:anch|snv_p133e_c+mask:snv_p126_gate_i80+fb:anch'
O=results/snv_p133
P126_JSON=../results/snv_p126/dev_rows_devA_P126.json
P126_K12_JSON=../results/snv_p126/dev_rows_devA_k12_P126.json
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none

echo "=== [1/6] new gates (conv_unvoiced・kdom) $(date -u +%T) ==="
P133_ARMS=cand SNV_GUARD=1 uv run --no-sync python snv_diag/p133_new.py > ../$O/new.log 2>&1 || { tail -30 ../$O/new.log; exit 1; }
tail -n 30 ../$O/new.log

echo "=== [2/6] P120 & probe4 $(date -u +%T) ==="
SNV_GUARD=1 uv run --no-sync python snv_diag/p133_eval.py

echo "=== [3/6] bgm_dev_probe (mus10,lead0,claplead15) $(date -u +%T) ==="
uv run --no-sync python snv_diag/i13_bgm_dev_probe.py "$P133" n=6 pool=dev mix=0 conds=mus10,lead0,claplead15 out=$O/bgm_P133.json > ../$O/bgm_P133.log 2>&1
tail -n 45 ../$O/bgm_P133.log

echo "=== [4/6] ff216 $(date -u +%T) ==="
uv run --no-sync python snv_diag/p3_ff_probe.py "$P133" js=3,4,5 out=$O/ff216a_P133.json
uv run --no-sync python snv_diag/p3_ff_probe.py "$P133" js=6,7,8 out=$O/ff216b_P133.json

echo "=== [5/6] devA (k=0,7) $(date -u +%T) ==="
SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$P133" set=devA n=64 out=$O/dev_rows_devA_P133.json prereg=$O/prereg.yaml > ../$O/dev_P133.log 2>&1
tail -n 5 ../$O/dev_P133.log
uv run --no-sync python snv_diag/p96_pair_diff.py $P126_JSON ../$O/dev_rows_devA_P133.json ../$O/pair_devA_P133_vs_P126.json

echo "=== [6/6] devA (k=12) $(date -u +%T) ==="
SNV_KS=12 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$P133" set=devA n=64 out=$O/dev_rows_devA_k12_P133.json prereg=$O/prereg.yaml > ../$O/dev_k12_P133.log 2>&1
tail -n 5 ../$O/dev_k12_P133.log
uv run --no-sync python snv_diag/p96_pair_diff.py $P126_K12_JSON ../$O/dev_rows_devA_k12_P133.json ../$O/pair_devA_k12_P133_vs_P126.json
echo "=== ALL STAGE P133 GATES DONE $(date -u +%T) ==="
