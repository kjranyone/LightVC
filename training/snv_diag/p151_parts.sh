#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/diag_p151_px1a
for v in W0 WR WRA CH; do
  SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f P134_SRC=$O/parts/$v P134_SUF=_$v uv run --no-sync python snv_diag/p134_make.py arm=k144 > ../$O/make_$v.log 2>&1 || { tail -20 ../$O/make_$v.log; exit 1; }
done
env -u SNV_F0V5 -u SNV_F0V5_VETO HF_HUB_DISABLE_IMPLICIT_TOKEN=1 P142_ARMS=N,K,T,K144,K144_SELF,K144_W0,K144_WR,K144_WRA,K144_CH P139_PAIR_REF=K144_SELF P139_CLOSE_OUT=$O/close_parts.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close_parts.log 2>&1 || { tail -20 ../$O/close_parts.log; exit 1; }
echo done
