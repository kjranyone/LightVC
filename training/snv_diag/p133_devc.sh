#!/usr/bin/env bash
set -euo pipefail
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_GUARD=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt
O=results/snv_p133
sys_of() { echo "ens:snv_${1}a_c+mask:snv_p126_gate_i80+fb:anch|snv_${1}b_c+mask:snv_p126_gate_i80+fb:anch|snv_${1}e_c+mask:snv_p126_gate_i80+fb:anch"; }
run() {
  local name=$1 ks=$2 sfx=$3
  [ -f ../$O/devc_rows${sfx}_${name}.json ] && return 0
  echo "=== $name ks=$ks $(date -u +%T) ==="
  if [ "$name" = product ]; then
    env -u SNV_F0V5 -u SNV_GATE_IF0 SNV_FEAT=data/snv_p_feat_v4 SNV_KS=$ks uv run --no-sync python snv_dev_eval.py "$(sys_of p125)" set=devA skip=64 n=158 out=$O/devc_rows${sfx}_${name}.json prereg=$O/prereg.yaml > ../$O/devc${sfx}_${name}.log 2>&1 || { tail -20 ../$O/devc${sfx}_${name}.log; exit 1; }
  else
    SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5 SNV_KS=$ks uv run --no-sync python snv_dev_eval.py "$(sys_of p133)" set=devA skip=64 n=158 out=$O/devc_rows${sfx}_${name}.json prereg=$O/prereg.yaml > ../$O/devc${sfx}_${name}.log 2>&1 || { tail -20 ../$O/devc${sfx}_${name}.log; exit 1; }
  fi
  tail -n 1 ../$O/devc${sfx}_${name}.log | cut -c1-400
}
for part in "0,7:" "12:_k12"; do
  ks=${part%%:*}; sfx=${part##*:}
  run product "$ks" "$sfx"
  run cand "$ks" "$sfx"
  uv run --no-sync python snv_diag/p96_pair_diff.py ../$O/devc_rows${sfx}_product.json ../$O/devc_rows${sfx}_cand.json ../$O/pair_devc${sfx}.json
done
uv run --no-sync python snv_diag/p133_pool.py
echo ALL_DONE $(date -u +%T)
