#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p159
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for k in "$@"; do
  case $k in a) S=snv_p144a_c;; kn) S=snv_p154a_k;; sn) S=diag_p159_sn;; sw) S=diag_p159_sw;; kw) S=diag_p159_kw;; esac
  uv run --no-sync python snv_diag/p3_ff_probe.py "$S+mask:snv_p126_gate_i80+fb:anch" js=3,4,5 out=$O/ff216_$k.json > ../$O/ff216_$k.log 2>&1 || { echo "ff216 $k が失敗"; tail -5 ../$O/ff216_$k.log; exit 1; }
  tail -n 2 ../$O/ff216_$k.log | head -1
done
