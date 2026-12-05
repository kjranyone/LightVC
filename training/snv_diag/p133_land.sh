#!/usr/bin/env bash
set -euo pipefail
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_GUARD=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt
O=results/snv_p133
V5="SNV_FEAT=data/snv_p_feat_v5 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none"
for arm in product x cand xh; do
  [ -f ../$O/land_$arm.json ] && continue
  echo "=== $arm $(date -u +%T) ==="
  if [ $arm = product ]; then
    env -u SNV_F0V5 -u SNV_GATE_IF0 SNV_FEAT=data/snv_p_feat_v4 uv run --no-sync python snv_diag/p133_land.py arm=$arm > ../$O/land_$arm.log 2>&1 || { tail -20 ../$O/land_$arm.log; exit 1; }
  else
    env $V5 uv run --no-sync python snv_diag/p133_land.py arm=$arm > ../$O/land_$arm.log 2>&1 || { tail -20 ../$O/land_$arm.log; exit 1; }
  fi
  tail -n 1 ../$O/land_$arm.log
done
uv run --no-sync python snv_diag/p133_land.py arm=sum
echo ALL_DONE $(date -u +%T)
