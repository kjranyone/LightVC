#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
NM=${1:-snv_p150b}; SC=${2:-30000}; SK=${3:-40000}
R=results/snv_p150; D=results/${NM}_cpc
PR=$R/prereg.yaml; SH=results/snv_p133/ship/ship.json
F=data/snv_p_feat_v5; X=data/snv_p_feat_x16_v5
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
SM=; [ "$SC" -lt 1000 ] && SM=--smoke
echo "=== cpc $(date -u +%T) ==="
[ -f ../$D/last.pt ] && [ -z "$SM" ] || SNV_FEAT=$F SNV_XFEAT=$X uv run --no-sync python train_snv_p2_cpc.py --tag ${NM}_cpc --aug --xview --seed 1 --steps $SC --prereg $PR $SM || exit 11
echo "=== pca $(date -u +%T) ==="
SNV_FEAT=$F uv run --no-sync python snv_diag/p8b_pca.py cpc=$D/last.pt out=$D/pca_c.npy || exit 12
uv run --no-sync python -c "import numpy as np; P = np.load('../$D/pca_c.npy'); [np.save('../$D/pca_c%d.npy' % k, np.ascontiguousarray(P[:, :k])) for k in (64, 128)]; print(P.shape)" || exit 12
for k in 64 128; do
  SNV_FEAT=$F OMP_NUM_THREADS=1 uv run --no-sync python snv_cmn.py fit K=128 lags=0 shrink=0.6 cpc=$D/last.pt pca=$D/pca_c$k.npy out=$D/codebook_k128_c$k.npz || exit 13
done
echo "=== circuits $(date -u +%T) ==="
SNV_FEAT=$F OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --no-sync python train_snv_p16.py --tag ${NM}_c --cpc $D/last.pt --pca $D/pca_c64.npy --cb $D/codebook_k128_c64.npz --circ x --lags 0 --shrink 0.6 --steps $SK --seed 0 --xdir $X --prereg $PR --ship $SH $SM > ../results/${NM}.train.log 2>&1 &
P1=$!
SNV_FEAT=$F OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --no-sync python train_snv_p16.py --tag ${NM}128_c --cpc $D/last.pt --pca $D/pca_c128.npy --cb $D/codebook_k128_c128.npz --circ x --lags 0 --shrink 0.6 --steps $SK --seed 0 --xdir $X --prereg $PR --ship $SH $SM > ../results/${NM}128.train.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo "=== done $(date -u +%T) c64 $R1 c128 $R2 ==="
[ $R1 = 0 ] && [ $R2 = 0 ]
