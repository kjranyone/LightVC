#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/diag_p151_px1a
P=$(cat ../$O/train.pid)
while kill -0 $P 2>/dev/null; do sleep 120; done
[ -f ../results/diag_p151_px1a_c/last.pt ] && grep -q '"step": 40000' ../results/diag_p151_px1a.train.log || { echo "train failed"; tail -5 ../results/diag_p151_px1a.train.log; exit 1; }
G='+mask:snv_p126_gate_i80+fb:anch'
A="ens:snv_p144a_c$G"
X="ens:diag_p151_px1a_c$G"
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_GUARD=1
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none
echo "=== make $(date -u +%T)"
for a in k151_a k151_px1a; do uv run --no-sync python snv_diag/p134_make.py arm=$a > ../$O/make_$a.log 2>&1 || { tail -20 ../$O/make_$a.log; exit 1; }; done
env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K151_A,K151_PX1A P139_PAIR_REF=K151_A P139_CLOSE_OUT=$O/close.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close.log 2>&1 || { tail -20 ../$O/close.log; exit 1; }
grep -A3 paired ../$O/close.json
for t in a px1a; do
  S=$A; [ $t = px1a ] && S=$X
  echo "=== $t ff216 / devB $(date -u +%T)"
  for h in a b; do J=3,4,5; [ $h = b ] && J=6,7,8
    [ -f ../$O/ff216${h}_$t.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$S" js=$J out=$O/ff216${h}_$t.json > ../$O/ff216${h}_$t.log 2>&1 || { tail -20 ../$O/ff216${h}_$t.log; exit 1; }
  done
  [ -f ../$O/devb_rows_$t.json ] || SNV_KS=0,7 uv run --no-sync python snv_dev_eval.py "$S" set=devB n=81 out=$O/devb_rows_$t.json prereg=$O/prereg.yaml > ../$O/devb_$t.log 2>&1 || { tail -20 ../$O/devb_$t.log; exit 1; }
done
uv run --no-sync python snv_diag/p96_pair_diff.py ../$O/devb_rows_a.json ../$O/devb_rows_px1a.json ../$O/pair_devb_px1a_vs_a.json devB > ../$O/pair.log 2>&1 || { tail -20 ../$O/pair.log; exit 1; }
echo "=== P151 DONE $(date -u +%T)"
