#!/usr/bin/env bash
set -euo pipefail
export SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda SNV_FEAT=data/snv_p_feat_v4 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_GUARD=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
SYS='ens:snv_p125a_c+mask:snv_p126_gate_i80+fb:anch|snv_p125b_c+mask:snv_p126_gate_i80+fb:anch|snv_p125e_c+mask:snv_p126_gate_i80+fb:anch'
O=results/snv_p129_devc
OLD=results/snv_p123_s/snap/ema_20k.pt
NEW=results/snv_p128_y/snap/ema_20k.pt
mkdir -p ../$O
if [ -d /content/LightVC ] && [ ! -e /home/kojirotanaka/kjranyone/LightVC ]; then mkdir -p /home/kojirotanaka/kjranyone && ln -s /content/LightVC /home/kojirotanaka/kjranyone/LightVC; fi
run() {
  local name=$1 rck=$2 gv=$3
  if [ -f ../$O/dev_rows_devA_${name}.json ]; then return 0; fi
  echo "=== $name $(date -u +%T) ==="
  SNV_RCK=$rck SNV_YGV=$gv SNV_KS=0,7 uv run --no-sync python snv_dev_eval.py "$SYS" set=devA n=64 out=$O/dev_rows_devA_${name}.json prereg=results/snv_p129/prereg.yaml > ../$O/dev_${name}.log 2>&1 || { tail -20 ../$O/dev_${name}.log; exit 1; }
  tail -1 ../$O/dev_${name}.log | cut -c1-400
}
run product $OLD ""
run A $NEW ""
run B $OLD results/snv_p128/gv_gain.npy
run R $NEW results/snv_p129/gv_gain_G7.npy
for a in A B R; do
  echo "--- $a vs product"
  uv run --no-sync python snv_diag/p96_pair_diff.py ../$O/dev_rows_devA_product.json ../$O/dev_rows_devA_${a}.json ../$O/pair_devA_${a}_vs_product.json
done
echo ALL_DONE $(date -u +%T)
