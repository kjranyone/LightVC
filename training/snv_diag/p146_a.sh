#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=../results/snv_p146
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f
for r in r3 r2c r6 r9; do
  uv run --no-sync python snv_diag/p134_make.py arm=k146_$r > $O/make_$r.log 2>&1; echo "MAKE $r $?" >> $O/a.log
done
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K144,K146_R3,K146_R2C,K146_R6,K146_R9 P139_PAIR_REF=K146_R3 P139_CLOSE_OUT=results/snv_p146/close_a.json uv run --no-sync python snv_diag/p139_close.py > $O/close_a.log 2>&1; echo "CLOSE $?" >> $O/a.log
