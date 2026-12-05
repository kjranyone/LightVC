#!/usr/bin/env bash
set -uo pipefail
O=../results/snv_p144
for m in a b e; do
  until [ -f ../results/snv_p144${m}_c/train_log.json ] && grep -q '"step": 40000' ../results/snv_p144${m}.train.log; do sleep 60; done
done
sleep 60
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f
uv run --no-sync python snv_diag/p134_make.py arm=k144 > $O/make.log 2>&1; echo MAKE $?
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K138F,K144 P139_PAIR_REF=K138F P139_CLOSE_OUT=results/snv_p144/close.json uv run --no-sync python snv_diag/p139_close.py > $O/close.log 2>&1; echo CLOSE $?
bash snv_diag/p144_gates.sh > $O/gates.log 2>&1; echo CHAIN $?
