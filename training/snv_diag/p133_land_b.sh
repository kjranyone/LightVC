#!/usr/bin/env bash
set -euo pipefail
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_GUARD=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt
O=results/snv_p133
V5="SNV_FEAT=data/snv_p_feat_v5 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none"
for arm in product x cand; do
  [ -f ../$O/land_devB_$arm.json ] && continue
  echo "=== $arm $(date -u +%T) ==="
  if [ $arm = product ]; then
    env -u SNV_F0V5 -u SNV_GATE_IF0 SNV_FEAT=data/snv_p_feat_v4 uv run --no-sync python snv_diag/p133_land.py arm=$arm set=devB n=81 > ../$O/land_devB_$arm.log 2>&1 || { tail -20 ../$O/land_devB_$arm.log; exit 1; }
  else
    env $V5 uv run --no-sync python snv_diag/p133_land.py arm=$arm set=devB n=81 > ../$O/land_devB_$arm.log 2>&1 || { tail -20 ../$O/land_devB_$arm.log; exit 1; }
  fi
  tail -n 1 ../$O/land_devB_$arm.log
done
uv run --no-sync python snv_diag/p133_land.py arm=sum set=devB
echo "=== cand devB CER / M (k=0,7 と 12) $(date -u +%T) ==="
C='ens:snv_p133a_c+mask:snv_p126_gate_i80+fb:anch|snv_p133b_c+mask:snv_p126_gate_i80+fb:anch|snv_p133e_c+mask:snv_p126_gate_i80+fb:anch'
for part in "0,7:" "12:_k12"; do
  ks=${part%%:*}; sfx=${part##*:}
  [ -f ../$O/devb_rows${sfx}_cand.json ] || env $V5 SNV_KS=$ks uv run --no-sync python snv_dev_eval.py "$C" set=devB n=81 out=$O/devb_rows${sfx}_cand.json prereg=$O/prereg.yaml > ../$O/devb${sfx}_cand.log 2>&1 || { tail -20 ../$O/devb${sfx}_cand.log; exit 1; }
  uv run --no-sync python snv_diag/p96_pair_diff.py ../$O/devb_rows${sfx}_product.json ../$O/devb_rows${sfx}_cand.json ../$O/pair_devb${sfx}_cand.json devB
done
echo ALL_DONE $(date -u +%T)
