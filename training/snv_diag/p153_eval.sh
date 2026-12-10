#!/bin/bash
cd /home/kojirotanaka/kjranyone/LightVC/training
RP=$(cat ../results/snv_p153_run.pid)
while kill -0 $RP 2>/dev/null; do sleep 30; done
test -f ../results/snv_p153_c/last.pt && test -f ../results/snv_p153_u/last.pt || { echo "重みが無い"; exit 1; }
grep -q '"step": 20000' ../results/snv_p153_c.train.log && grep -q '"step": 20000' ../results/snv_p153_u.train.log || { echo "学習が 20000 歩に届いていない"; exit 1; }
date -u +%FT%TZ
SNV_DEV=cuda uv run --no-sync python snv_diag/p153_eval.py nets=C:results/snv_p153_c/last.pt,U:results/snv_p153_u/last.pt srcs=X,CH,SELF > ../results/snv_p153/eval_mask.log 2>&1 || { tail -5 ../results/snv_p153/eval_mask.log; exit 1; }
tail -n 1 ../results/snv_p153/eval_mask.log
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f
lane() { for v in "$@"; do P134_SRC=results/snv_p153/wav/$v P134_SUF=_153$v uv run --no-sync python snv_diag/p134_make.py arm=k144 > ../results/snv_p153/make_$v.log 2>&1 || { tail -5 ../results/snv_p153/make_$v.log; return 1; }; done; }
lane C_X U_X & L1=$!
lane C_CH C_SELF & L2=$!
wait $L1 || exit 1
wait $L2 || exit 1
date -u +%FT%TZ
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K144,K144_CH,K144_SELF,K144_153C_X,K144_153U_X,K144_153C_CH,K144_153C_SELF,K144_153O_X,K144_153O_CH P139_PAIR_REF=K144 P139_PAIRS=K144_153C_CH:K144_CH,K144_153C_SELF:K144_SELF,K144_153C_X:K144_153U_X,K144_153C_X:K144_153O_X,K144_153O_CH:K144_CH P139_CLOSE_OUT=results/snv_p153/close.json uv run --no-sync python snv_diag/p139_close.py > ../results/snv_p153/close.log 2>&1 || { tail -5 ../results/snv_p153/close.log; exit 1; }
date -u +%FT%TZ
python3 -c "
import json; d=json.load(open('../results/snv_p153/close.json'))
print(json.dumps(d['ssl12_paired']))
for k,v in d.items():
    if k.startswith('paired'): print(k, json.dumps(v))
print('fd_close', {k:v['value'] for k,v in d['fd_close'].items()})
print('fd12', d['fd12'])"
