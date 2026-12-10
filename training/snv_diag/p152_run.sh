#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p152
P=$(cat ../data/snv_ch16.pid)
while kill -0 $P 2>/dev/null; do sleep 60; done
grep -q "不一致 0" ../data/snv_ch16.log || { echo "ch16 failed"; tail -5 ../data/snv_ch16.log; exit 1; }
echo "=== train $(date -u +%T)"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for c in 1 0; do
  t=$([ $c = 1 ] && echo snv_p152_c || echo snv_p152_u)
  SNV_FEAT=data/snv_p_feat_v5 SNV_ENVC=1 uv run --no-sync python train_snv_p152_inv.py --tag $t --cond $c --prereg $O/prereg.yaml > ../results/$t.train.log 2>&1 &
  echo $! > ../results/$t.pid
done
wait
for t in snv_p152_c snv_p152_u; do grep -q '"step": 20000' ../results/$t.train.log || { echo "$t failed"; tail -5 ../results/$t.train.log; exit 1; }; tail -2 ../results/$t.train.log; done
D=$(ps -eo pid,args | grep "p151_d.sh" | grep -v grep | awk '{print $1}' | head -1)
[ -n "$D" ] && while kill -0 $D 2>/dev/null; do sleep 60; done
echo "=== eval $(date -u +%T)"
SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f uv run --no-sync python snv_diag/p152_eval.py nets=C:results/snv_p152_c/last.pt,U:results/snv_p152_u/last.pt > ../$O/eval.log 2>&1 || { tail -20 ../$O/eval.log; exit 1; }
echo "=== close $(date -u +%T)"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 P142_ARMS=N,K,T,K144,K144_SELF,K144_CH,K152C_X,K152U_X,K152C_CH,K152U_CH,K152C_SELF,K152U_SELF P139_PAIR_REF=K144 P139_PAIRS=K152C_CH:K144_CH,K152U_CH:K144_CH,K152C_SELF:K144_SELF,K152U_SELF:K144_SELF,K152C_CH:K152U_CH,K152C_X:K152U_X P139_CLOSE_OUT=$O/close.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close.log 2>&1 || { tail -20 ../$O/close.log; exit 1; }
echo "=== P152 DONE $(date -u +%T)"
