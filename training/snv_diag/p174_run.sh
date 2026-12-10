#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p174
LA=$1; MU=$2; WARM=$3; W=$4
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_ESM=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
C="--init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca results/snv_p144/pca_c64_a.npy --cb results/snv_p144/codebook_k128_a.npz --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --adv_warm $WARM --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json"
tr() { ( export SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; exec uv run --no-sync python train_snv_p16.py --tag "$@" $C ) > ../results/$1.train.log 2>&1; }
echo "=== P174 train $(date -u +%T) xadv $LA xcyc $MU warm $WARM wave $W ==="
PS=()
if [ "$W" = 1 ]; then
  TS="cyc adv2"
  tr diag_p174_a_cyc --xcyc $MU &
  PS+=($!)
  tr diag_p174_a_adv2 --xcyc $MU --xadv $LA &
  PS+=($!)
else
  TS="adv"
  tr diag_p174_a_adv --xcyc $MU --xadv $LA &
  PS+=($!)
fi
RC=0
for p in "${PS[@]}"; do wait $p || RC=1; done
for t in $TS; do grep "^eval" ../results/diag_p174_a_$t.train.log | tail -1 | cut -c1-500; done
[ $RC -eq 0 ] || { echo "学習が失敗"; for t in $TS; do tail -n 3 ../results/diag_p174_a_$t.train.log; done; exit 14; }
SY=""; for t in $TS; do SY="$SY diag_p174_a_$t"; done
[ "$W" = 1 ] && SY="snv_p144a_c$SY"
echo "=== P174 eval $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py $(for q in $SY; do echo "$q$G"; done) js=3,4,5,6,7,8 out=$O/ff432_w$W.json > ../$O/ff432_w$W.log 2>&1 &
F=$!
env $EV uv run --no-sync python snv_diag/p171_xdist.py $SY memfrac=0.3 out=$O/xd_w$W.json > ../$O/xd_w$W.log 2>&1 &
X=$!
PSYS=$( [ "$W" = 1 ] && echo a1,a_cyc,a_adv2 || echo a_adv ); PPR=$( [ "$W" = 1 ] && echo a_adv2:a_cyc,a_cyc:a1,a_adv2:a1 || echo a_adv:a_adv ); env $EV P161_SYS=$PSYS P161_PAIRS=$PPR P161_OUT=$O/eval_w$W.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval_w$W.log 2>&1 || echo "評価が失敗"
wait $F || echo "ff が失敗"; wait $X || echo "xfd が失敗"
uv run --no-sync python ../$O/summary.py
echo "=== DONE $(date -u +%T) ==="
