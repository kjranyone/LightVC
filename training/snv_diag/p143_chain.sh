#!/usr/bin/env bash
set -uo pipefail
D=results/diag_p143_k64a
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
SM=; ST=${1:-40000}; [ "$ST" -lt 1000 ] && SM=--smoke
TAG=${2:-diag_p143_k64a_c}
SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=1 uv run --no-sync python snv_cmn.py fit K=128 lags=0 shrink=0.6 cpc=results/snv_p133a_cpc/last.pt pca=$D/pca_c64.npy out=$D/codebook_k128.npz || exit 13
SNV_FEAT=data/snv_p_feat_v5 exec uv run --no-sync python train_snv_p16.py --tag $TAG --cpc results/snv_p133a_cpc/last.pt --pca $D/pca_c64.npy --cb $D/codebook_k128.npz --circ x --lags 0 --shrink 0.6 --steps $ST --seed 0 --xdir data/snv_p_feat_x16_v5 --prereg $D/prereg.yaml --ship results/snv_p133/ship/ship.json $SM
