#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
M=$1; KIND=$2; ST=${3:-8000}
D=results/snv_p144
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
F=data/snv_p_feat_v5; EX=
if [ "$KIND" = c ]; then X=data/snv_p_feat_x16_v5cm; else X=data/snv_p_feat_x16_v5; fi
[ "$M" = e ] && { EX=--no_rend; export SNV_ENVC=1; }
SM=; [ "$ST" -lt 1000 ] && SM=--smoke
TAG=snv_p154${M}_${KIND}; [ -n "$SM" ] && TAG=${TAG}_smoke
SNV_FEAT=$F exec uv run --no-sync python train_snv_p16.py --tag $TAG --init results/snv_p144${M}_c/last.pt --cpc results/snv_p133${M}_cpc/last.pt --pca $D/pca_c64_$M.npy --cb $D/codebook_k128_$M.npz --circ x --lags 0 --shrink 0.6 --steps $ST --seed 0 --xdir $X $EX --prereg results/snv_p154/prereg.yaml --ship results/snv_p133/ship/ship.json $SM
