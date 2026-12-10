#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p177
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_GUARD=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_KS=0,7,12
P="ens:snv_p144a_c+mask:snv_p126_gate_i80+fb:anch|snv_p144b_c+mask:snv_p126_gate_i80+fb:anch|snv_p144e_c+mask:snv_p126_gate_i80+fb:anch"
for arm in "$@"; do
  case $arm in
    base) R=results/snv_p123_s/snap/ema_20k.pt; S=0 ;;
    sync) R=results/snv_p123_s/snap/ema_20k.pt; S=1 ;;
    r240) R=results/snv_p176_r240/snap/ema_20k.pt; S=0 ;;
    r240y) R=results/snv_p176_r240y/snap/ema_20k.pt; S=0 ;;
    h360y) R=results/snv_p176_h360y/snap/ema_20k.pt; S=0 ;;
    p178y) R=results/snv_p178_y/snap/ema_20k.pt; S=0 ;;
  esac
  echo "=== $arm $(date -u +%T) ==="
  [ -f ../$O/deva_rows_$arm.json ] || SNV_RCK=$R SNV_F0SYNC=$S uv run --no-sync python snv_dev_eval.py "$P" set=devA n=158 out=$O/deva_rows_$arm.json prereg=$O/prereg.yaml > ../$O/deva_$arm.log 2>&1
  echo "DEVA_$arm $? $(date -u +%T)"
done
