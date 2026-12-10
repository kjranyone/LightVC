#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/diag_p151_px1a
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f
echo "=== parts $(date -u +%T)"
OMP_NUM_THREADS=1 uv run --no-sync python snv_diag/p151_parts.py CHn,CHr,CHc > ../$O/parts_d.log 2>&1 || { tail -20 ../$O/parts_d.log; exit 1; }
tail -1 ../$O/parts_d.log
for v in CHn CHr CHc; do
  echo "=== make $v $(date -u +%T)"
  P134_SRC=$O/parts/$v P134_SUF=_${v^^} uv run --no-sync python snv_diag/p134_make.py arm=k144 > ../$O/make_$v.log 2>&1 || { tail -20 ../$O/make_$v.log; exit 1; }
done
echo "=== swap $(date -u +%T)"
uv run --no-sync python snv_diag/p151_swap.py > ../$O/swap.log 2>&1 || { tail -20 ../$O/swap.log; exit 1; }
echo "=== close $(date -u +%T)"
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K144,K144_SELF,K144_CH,K144_CHN,K144_CHR,K144_CHC,K144_CHF,K144_CHE P139_PAIR_REF=K144_SELF P139_CLOSE_OUT=$O/close_d.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close_d.log 2>&1 || { tail -20 ../$O/close_d.log; exit 1; }
echo "=== D DONE $(date -u +%T)"
