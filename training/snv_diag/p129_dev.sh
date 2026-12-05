#!/usr/bin/env bash
set -euo pipefail
export SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda SNV_FEAT=data/snv_p_feat_v4 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_GUARD=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
SYS='ens:snv_p125a_c+mask:snv_p126_gate_i80+fb:anch|snv_p125b_c+mask:snv_p126_gate_i80+fb:anch|snv_p125e_c+mask:snv_p126_gate_i80+fb:anch'
O=results/snv_p129_dev
mkdir -p ../$O
if [ -d /content/LightVC ] && [ ! -e /home/kojirotanaka/kjranyone/LightVC ]; then mkdir -p /home/kojirotanaka/kjranyone && ln -s /content/LightVC /home/kojirotanaka/kjranyone/LightVC; fi
run() {
  local name=$1 ks=$2 rck=$3 gv=$4 sfx=$5
  if [ -f ../$O/dev_rows_devA${sfx}_${name}.json ]; then return 0; fi
  echo "=== $name ks=$ks $(date -u +%T) ==="
  SNV_RCK=$rck SNV_YGV=$gv SNV_KS=$ks uv run --no-sync python snv_dev_eval.py "$SYS" set=devA n=64 out=$O/dev_rows_devA${sfx}_${name}.json prereg=results/snv_p129/prereg.yaml > ../$O/dev${sfx}_${name}.log 2>&1 || { tail -20 ../$O/dev${sfx}_${name}.log; exit 1; }
  tail -1 ../$O/dev${sfx}_${name}.log | cut -c1-400
}
for part in "0,7:" "12:_k12"; do
  ks=${part%%:*}; sfx=${part##*:}
  run product "$ks" results/snv_p123_s/snap/ema_20k.pt "" "$sfx"
  run cand "$ks" results/snv_p128_y/snap/ema_20k.pt results/snv_p128/gv_gain.npy "$sfx"
  uv run --no-sync python snv_diag/p96_pair_diff.py ../$O/dev_rows_devA${sfx}_product.json ../$O/dev_rows_devA${sfx}_cand.json ../$O/pair_devA${sfx}_cand_vs_product.json
done
echo ALL_DONE $(date -u +%T)
