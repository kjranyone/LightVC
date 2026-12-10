#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p170
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_ESM=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
C="--joint --freeze_c --joint_x results/diag_p165f_cpc --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json"
T03="ens:diag_p170_jf_xz03$G|diag_p170_jbf_xz03$G|diag_p170_jef_xz03$G"
T01="ens:diag_p170_jf_xz01$G|diag_p170_jbf_xz01$G|diag_p170_jef_xz01$G"
echo "=== step c train xz03 xz01 $(date -u +%T) ==="
tr() { ( export SNV_ENVC=1 SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; exec uv run --no-sync python train_snv_p16.py --tag "$@" $C ) > ../results/$1.train.log 2>&1; }
RC=0
for s in 03 01; do
  PS=()
  l=0.${s#0}
  echo "=== wave xz$s $(date -u +%T) ==="
  tr diag_p170_jf_xz$s --xz $l --init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca results/snv_p144/pca_c64_a.npy --cb results/snv_p144/codebook_k128_a.npz &
  PS+=($!)
  tr diag_p170_jbf_xz$s --xz $l --init results/snv_p144b_c/last.pt --cpc results/snv_p133b_cpc/last.pt --pca results/snv_p144/pca_c64_b.npy --cb results/snv_p144/codebook_k128_b.npz --joint_b results/snv_p144a_c/last.pt &
  PS+=($!)
  tr diag_p170_jef_xz$s --xz $l --init results/snv_p144e_c/last.pt --cpc results/snv_p133e_cpc/last.pt --pca results/snv_p144/pca_c64_e.npy --cb results/snv_p144/codebook_k128_e.npz --joint_b results/snv_p144a_c/last.pt --joint_e results/snv_p144b_c/last.pt --no_rend &
  PS+=($!)
  for p in "${PS[@]}"; do wait $p || RC=1; done
  for t in jf jbf jef; do grep "^eval" ../results/diag_p170_${t}_xz$s.train.log | tail -1 | cut -c1-300; done
  [ $RC -eq 0 ] || { echo "学習が失敗"; for f in ../results/diag_p170_*_xz$s.train.log; do tail -n 3 $f; done; exit 14; }
done
echo "=== step c ff432 + gz432 + eval $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "$T03" "$T01" js=3,4,5,6,7,8 out=$O/ff432_c.json > ../$O/ff432_c.log 2>&1 &
A=$!
env $EV uv run --no-sync python snv_diag/p170_gz_probe.py "$T03" "$T01" js=3,4,5,6,7,8 out=$O/gz432_c.json > ../$O/gz432_c.log 2>&1 &
B=$!
env $EV P161_SYS=jf_xz03,jbf_xz03,jef_xz03,jTf_xz03,jf_xz01,jbf_xz01,jef_xz01,jTf_xz01 P161_PAIRS=jTf_xz03:jf_xz03 P161_OUT=$O/eval_c.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval_c.log 2>&1 || echo "評価が失敗"
wait $A || echo "ff が失敗"; wait $B || echo "gz が失敗"
uv run --no-sync python ../$O/summary_c.py
echo "=== DONE $(date -u +%T) ==="
