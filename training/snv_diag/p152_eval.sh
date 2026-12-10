#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p152
echo "=== eval $(date -u +%T)"
SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f uv run --no-sync python snv_diag/p152_eval.py nets=C:results/snv_p152_c/last.pt,U:results/snv_p152_u/last.pt > ../$O/eval.log 2>&1 || { tail -20 ../$O/eval.log; exit 1; }
echo "=== close $(date -u +%T)"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 P142_ARMS=N,K,T,K144,K144_SELF,K144_CH,K152C_X,K152U_X,K152C_CH,K152U_CH,K152C_SELF,K152U_SELF P139_PAIR_REF=K144 P139_PAIRS=K152C_CH:K144_CH,K152U_CH:K144_CH,K152C_SELF:K144_SELF,K152U_SELF:K144_SELF,K152C_CH:K152U_CH,K152C_X:K152U_X P139_CLOSE_OUT=$O/close.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close.log 2>&1 || { tail -20 ../$O/close.log; exit 1; }
echo "=== P152 DONE $(date -u +%T)"
