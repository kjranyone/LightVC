#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p157
D=results/snv_p144
CT=1.0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
train() {
  M=$1
  [ -f ../results/snv_p157${M}_k/last.pt ] && grep -q '"step": 8000' ../results/snv_p157${M}_k.train.log 2>/dev/null && return 0
  (
    export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
    EX=; [ "$M" = e ] && export SNV_ENVC=1
    SNV_FEAT=data/snv_p_feat_v5 exec uv run --no-sync python train_snv_p16.py --tag snv_p157${M}_k --init results/snv_p144${M}_c/last.pt --cpc results/snv_p133${M}_cpc/last.pt --pca $D/pca_c64_$M.npy --cb $D/codebook_k128_$M.npz --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --sdir data/snv_p_feat_ch16_v5 --p_s 0.5 --train_cpc --lr_cpc 1e-4 --anchor 0.1 --ct $CT --no_rend $EX --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json
  ) > ../results/snv_p157${M}_k.train.log 2>&1 || { echo "学習 $M が失敗"; tail -5 ../results/snv_p157${M}_k.train.log; return 1; }
}
echo "=== train $(date -u +%T) ==="
train a & L1=$!
train b & L2=$!
train e & L3=$!
wait $L1 || exit 1
wait $L2 || exit 1
wait $L3 || exit 1
echo "=== convert $(date -u +%T) ==="
unset OMP_NUM_THREADS MKL_NUM_THREADS
export SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f
P134_SUF=_X uv run --no-sync python snv_diag/p134_make.py arm=k157k > ../$O/make_kx.log 2>&1 & C1=$!
P134_SELF=1 uv run --no-sync python snv_diag/p134_make.py arm=k157k > ../$O/make_kself.log 2>&1 & C2=$!
P134_SRC=results/diag_p151_px1a/parts/CH P134_SUF=_CH uv run --no-sync python snv_diag/p134_make.py arm=k157k > ../$O/make_kch.log 2>&1 & C3=$!
wait $C1 || { tail -5 ../$O/make_kx.log; exit 1; }
wait $C2 || { tail -5 ../$O/make_kself.log; exit 1; }
wait $C3 || { tail -5 ../$O/make_kch.log; exit 1; }
echo "=== ruler $(date -u +%T) ==="
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K144,K144_SELF,K144_CH,K157_X,K157_SELF,K157_CH,K157K_X,K157K_SELF,K157K_CH P139_PAIR_REF=K144 P139_PAIRS=K157_SELF:K144_SELF,K157_CH:K144_CH,K157_X:K157K_X,K157_CH:K157K_CH,K157K_CH:K144_CH P139_CLOSE_OUT=$O/close_k.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close_k.log 2>&1 || { tail -20 ../$O/close_k.log; exit 1; }
python3 -c "
import json; d=json.load(open('../$O/close_k.json'))
print(json.dumps(d['ssl12_paired']))
for k,v in d.items():
    if k.startswith('paired'): print(k, json.dumps(v))"
echo "=== DONE $(date -u +%T) ==="
