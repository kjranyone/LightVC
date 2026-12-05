#!/usr/bin/env bash
set -uo pipefail
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f
for m in a b e ae ab be abe; do
  [ -d ../results/snv_p134/wav/K142_$(echo $m | tr a-z A-Z) ] || uv run --no-sync python snv_diag/p134_make.py arm=k142_$m > ../results/snv_p142/make_$m.log 2>&1; echo MAKE_$m $?
done
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K138F,K142_A,K142_B,K142_E,K142_AE,K142_AB,K142_BE,K142_ABE P139_CLOSE_OUT=results/snv_p142/close.json uv run --no-sync python snv_diag/p139_close.py > ../results/snv_p142/close.log 2>&1; echo CLOSE $?
