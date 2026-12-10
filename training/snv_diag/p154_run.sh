#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p154
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
FP=$(cat ../$O/feat.pid)
wait_feat() { while kill -0 "$FP" 2>/dev/null; do sleep 60; done; grep -q '^done .* bad 0$' ../$O/feat.log || { echo "特徴の抽出が失敗"; tail -5 ../$O/feat.log; return 1; }; }
train() { [ -f ../results/snv_p154$1_$2/last.pt ] && grep -q '"step": 8000' ../results/snv_p154$1_$2.train.log 2>/dev/null && return 0; bash snv_diag/p154_train.sh $1 $2 8000 > ../results/snv_p154$1_$2.train.log 2>&1 || { echo "学習 $1 $2 が失敗"; tail -5 ../results/snv_p154$1_$2.train.log; return 1; }; }
lane() { train $1 k && wait_feat && train $1 c; }
echo "=== train $(date -u +%T) ==="
lane a & L1=$!
lane b & L2=$!
lane e & L3=$!
wait $L1 || exit 1
wait $L2 || exit 1
wait $L3 || exit 1
echo "=== convert $(date -u +%T) ==="
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f
unset OMP_NUM_THREADS MKL_NUM_THREADS
P134_SUF=_X uv run --no-sync python snv_diag/p134_make.py arm=k154c > ../$O/make_c_x.log 2>&1 & C1=$!
P134_SUF=_X uv run --no-sync python snv_diag/p134_make.py arm=k154k > ../$O/make_k_x.log 2>&1 & C2=$!
P134_SELF=1 uv run --no-sync python snv_diag/p134_make.py arm=k154c > ../$O/make_c_self.log 2>&1 & C3=$!
wait $C1 || { tail -5 ../$O/make_c_x.log; exit 1; }
wait $C2 || { tail -5 ../$O/make_k_x.log; exit 1; }
wait $C3 || { tail -5 ../$O/make_c_self.log; exit 1; }
echo "=== ruler $(date -u +%T) ==="
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K144,K144_SELF,K154C_X,K154K_X,K154C_SELF P139_PAIR_REF=K144 P139_PAIRS=K154C_X:K154K_X,K154C_SELF:K144_SELF,K154K_X:K144 P139_CLOSE_OUT=$O/close.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close.log 2>&1 || { tail -20 ../$O/close.log; exit 1; }
python3 -c "
import json; d=json.load(open('../$O/close.json'))
print(json.dumps(d['ssl12_paired']))
for k,v in d.items():
    if k.startswith('paired'): print(k, json.dumps(v))"
echo "=== DONE $(date -u +%T) ==="
