#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p173
L1=$1; L2=$2; S1=$3; S2=$4
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_ESM=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
C="--init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca results/snv_p144/pca_c64_a.npy --cb results/snv_p144/codebook_k128_a.npz --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json"
tr() { ( export SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; exec uv run --no-sync python train_snv_p16.py --tag "$@" $C ) > ../results/$1.train.log 2>&1; }
echo "=== P173 train $(date -u +%T) λ $L1 $L2 ==="
tr diag_p173_a_ctl &
A=$!
tr diag_p173_a_xm$S1 --xm $L1 &
B=$!
tr diag_p173_a_xm$S2 --xm $L2 &
D=$!
RC=0
for p in $A $B $D; do wait $p || RC=1; done
for t in ctl xm$S1 xm$S2; do grep "^eval" ../results/diag_p173_a_$t.train.log | tail -1 | cut -c1-400; done
[ $RC -eq 0 ] || { echo "学習が失敗"; for t in ctl xm$S1 xm$S2; do tail -n 3 ../results/diag_p173_a_$t.train.log; done; exit 14; }
echo "=== P173 eval $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "snv_p144a_c$G" "diag_p173_a_ctl$G" "diag_p173_a_xm$S1$G" "diag_p173_a_xm$S2$G" js=3,4,5,6,7,8 out=$O/ff432.json > ../$O/ff432.log 2>&1 &
F=$!
env $EV uv run --no-sync python snv_diag/p171_xdist.py snv_p144a_c diag_p173_a_ctl diag_p173_a_xm$S1 diag_p173_a_xm$S2 out=$O/xd.json > ../$O/xd.log 2>&1 || echo "xfd が失敗"
wait $F || echo "ff が失敗"
uv run --no-sync python ../$O/summary.py
echo "=== DONE $(date -u +%T) ==="
