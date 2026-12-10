#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-diag_p151_px1a_c}; ST=${2:-40000}
D=results/diag_p151_px1a; SM=; [ "$ST" -lt 1000 ] && SM=--smoke
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
SNV_FEAT=data/snv_p_feat_v5 exec uv run --no-sync python train_snv_p16.py --tag $TAG --cpc results/snv_p133a_cpc/last.pt --pca results/snv_p144/pca_c64_a.npy --cb results/snv_p144/codebook_k128_a.npz --circ x --lags 0 --shrink 0.6 --steps $ST --seed 0 --xdir data/snv_p_feat_x16_v5 --p_x 1.0 --prereg $D/prereg.yaml --ship results/snv_p133/ship/ship.json $SM
