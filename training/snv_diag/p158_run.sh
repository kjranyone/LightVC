#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p158
W=results/snv_p158/wav
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "=== filter $(date -u +%T) ==="
SNV_DEV=cuda uv run --no-sync python snv_diag/p158_causal.py arms=QU,QUs,QO srcs=X,CH,SELF s_srcs=X,SELF oracle=X,CH > ../$O/filter.log 2>&1 || { echo "フィルタが失敗"; tail -5 ../$O/filter.log; exit 1; }
tail -n 1 ../$O/filter.log
echo "=== convert $(date -u +%T) ==="
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f
mk() { P134_SRC=$1 P134_SUF=$2 uv run --no-sync python snv_diag/p134_make.py arm=k144 > ../$O/make$2.log 2>&1 || { echo "変換 $2 が失敗"; tail -5 ../$O/make$2.log; return 1; }; }
lane1() { mk $W/QU_X _158QU_X && mk $W/QUs_X _158QUs_X && mk $W/QO_CH _158QO_CH; }
lane2() { mk $W/QU_SELF _158QU_SELF && mk $W/QUs_SELF _158QUs_SELF && mk results/snv_p153/wav/U_CH _153U_CH; }
lane3() { mk $W/QO_X _158QO_X && mk $W/QU_CH _158QU_CH; }
lane1 & L1=$!
lane2 & L2=$!
lane3 & L3=$!
wait $L1 || exit 1
wait $L2 || exit 1
wait $L3 || exit 1
echo "=== ruler $(date -u +%T) ==="
A=N,K,T,K144,K144_SELF,K144_CH,K144_153UF_X,K144_153U_X,K144_153O_X,K144_153C_CH,K144_153U_CH,K144_158QU_X,K144_158QUs_X,K144_158QO_X,K144_158QU_SELF,K144_158QUs_SELF,K144_158QU_CH,K144_158QO_CH
PR=K144_158QU_SELF:K144_SELF,K144_158QUs_SELF:K144_SELF,K144_158QU_CH:K144_CH,K144_158QO_CH:K144_CH,K144_153U_CH:K144_CH,K144_158QU_X:K144_153UF_X,K144_158QUs_X:K144_153UF_X,K144_158QU_X:K144_153U_X,K144_158QUs_X:K144_153U_X,K144_158QO_X:K144_153O_X,K144_158QU_CH:K144_153U_CH
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=$A P139_PAIR_REF=K144 P139_PAIRS=$PR P139_CLOSE_OUT=$O/close.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close.log 2>&1 || { echo "物差しが失敗"; tail -20 ../$O/close.log; exit 1; }
python3 - <<'EOF'
import json
d = json.load(open("../results/snv_p158/close.json"))
print(json.dumps(d["ssl12_paired"]))
for k, v in d.items():
    if k.startswith("paired"):
        print(k, json.dumps(v))
EOF
echo "=== DONE $(date -u +%T) ==="
