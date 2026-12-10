#!/usr/bin/env bash
set -uo pipefail
M=$1; ST=${2:-40000}; TAG=${3:-snv_p145${M}_c}
D=results/snv_p145
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
F=data/snv_p_feat_v5; X=data/snv_p_feat_x16_v5; CF=$F; EX=
[ "$M" = e ] && { CF=data/snv_p_feat_st_v5; EX=--no_rend; export SNV_ENVC=1; }
SM=; [ "$ST" -lt 1000 ] && SM=--smoke
SNV_FEAT=$CF OMP_NUM_THREADS=1 uv run --no-sync python snv_cmn.py fit K=128 lags=0 shrink=0.6 cpc=results/snv_p133${M}_cpc/last.pt pca=$D/pca_c128_$M.npy out=$D/codebook_k128_$M.npz || exit 13
SNV_FEAT=$F OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 exec uv run --no-sync python train_snv_p16.py --tag $TAG --cpc results/snv_p133${M}_cpc/last.pt --pca $D/pca_c128_$M.npy --cb $D/codebook_k128_$M.npz --circ x --lags 0 --shrink 0.6 --steps $ST --seed 0 --xdir $X $EX --prereg $D/prereg.yaml --ship results/snv_p133/ship/ship.json $SM
