#!/usr/bin/env bash
set -uo pipefail
O=../results/snv_p145
for m in a b e; do
  until [ -f ../results/snv_p145${m}_c/train_log.json ] && grep -q '"step": 40000' ../results/snv_p145${m}.train.log; do sleep 60; done
done
sleep 60
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f
uv run --no-sync python snv_diag/p134_make.py arm=k145 > $O/make.log 2>&1; echo MAKE $?
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K144,K145 P139_PAIR_REF=K144 P139_CLOSE_OUT=results/snv_p145/close.json uv run --no-sync python snv_diag/p139_close.py > $O/close.log 2>&1; echo CLOSE $?
bash snv_diag/p145_gates.sh > $O/gates.log 2>&1; echo CHAIN $?
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_KS=0,7
F='ens:snv_p145a_c+mask:snv_p126_gate_i80+fb:anch|snv_p145b_c+mask:snv_p126_gate_i80+fb:anch|snv_p145e_c+mask:snv_p126_gate_i80+fb:anch'
[ -f $O/deva_rows_c5fk128.json ] || uv run --no-sync python snv_dev_eval.py "$F" set=devA n=158 out=results/snv_p145/deva_rows_c5fk128.json prereg=results/snv_p145/prereg.yaml > $O/deva_c5fk128.log 2>&1; echo DEVA $?
uv run --no-sync python snv_diag/p145_pool.py > $O/pool.log 2>&1; echo POOL $?
