#!/usr/bin/env bash
set -euo pipefail
X='ens:snv_p125a_c+mask:snv_p126_gate_i80+fb:anch|snv_p125b_c+mask:snv_p126_gate_i80+fb:anch|snv_p125e_c+mask:snv_p126_gate_i80+fb:anch'
O=results/snv_p133
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1
V5="SNV_FEAT=data/snv_p_feat_v5 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none"
V4="SNV_FEAT=data/snv_p_feat_v4"

echo "=== [1/5] new gates $(date -u +%T) ==="
env $V5 P133_ARMS=xfront SNV_GUARD=1 uv run --no-sync python snv_diag/p133_new.py > ../$O/new_x.log 2>&1 || { tail -30 ../$O/new_x.log; exit 1; }
tail -n 1 ../$O/new_x.log

echo "=== [2/5] P120 & probe4 $(date -u +%T) ==="
env $V5 P133_CIRC=p125 SNV_GUARD=1 uv run --no-sync python snv_diag/p133_eval.py

echo "=== [3/5] bgm $(date -u +%T) ==="
env $V5 uv run --no-sync python snv_diag/i13_bgm_dev_probe.py "$X" n=6 pool=dev mix=0 conds=mus10,lead0,claplead15 out=$O/bgm_X.json > ../$O/bgm_X.log 2>&1
tail -n 45 ../$O/bgm_X.log

echo "=== [4/5] ff216 $(date -u +%T) ==="
env $V5 uv run --no-sync python snv_diag/p3_ff_probe.py "$X" js=3,4,5 out=$O/ff216a_X.json
env $V5 uv run --no-sync python snv_diag/p3_ff_probe.py "$X" js=6,7,8 out=$O/ff216b_X.json

echo "=== [5/5] devB $(date -u +%T) ==="
for part in "0,7:" "12:_k12"; do
  ks=${part%%:*}; sfx=${part##*:}
  [ -f ../$O/devb_rows${sfx}_product.json ] || env -u SNV_F0V5 -u SNV_GATE_IF0 $V4 SNV_KS=$ks SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$X" set=devB n=81 out=$O/devb_rows${sfx}_product.json prereg=$O/prereg.yaml > ../$O/devb${sfx}_product.log 2>&1 || { tail -20 ../$O/devb${sfx}_product.log; exit 1; }
  tail -n 1 ../$O/devb${sfx}_product.log | cut -c1-300
  [ -f ../$O/devb_rows${sfx}_x.json ] || env $V5 SNV_KS=$ks SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$X" set=devB n=81 out=$O/devb_rows${sfx}_x.json prereg=$O/prereg.yaml > ../$O/devb${sfx}_x.log 2>&1 || { tail -20 ../$O/devb${sfx}_x.log; exit 1; }
  tail -n 1 ../$O/devb${sfx}_x.log | cut -c1-300
  uv run --no-sync python snv_diag/p96_pair_diff.py ../$O/devb_rows${sfx}_product.json ../$O/devb_rows${sfx}_x.json ../$O/pair_devb${sfx}.json devB
done
echo "=== ALL STEP E GATES DONE $(date -u +%T) ==="
