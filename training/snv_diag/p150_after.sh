#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p150
P=$(cat ../$O/chain.pid)
while kill -0 $P 2>/dev/null; do sleep 120; done
grep -q "c64 0 c128 0" ../$O/chain.log || { echo "chain failed"; tail -5 ../$O/chain.log; exit 1; }
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
G=+mask:snv_p126_gate_i80+fb:anch
F64="ens:snv_p144a_c$G|snv_p150b_c$G|snv_p144e_c$G"
F128="ens:snv_p145a_c$G|snv_p150b128_c$G|snv_p145e_c$G"
B64="ens:snv_p144a_c$G|snv_p144b_c$G|snv_p144e_c$G"
B128="ens:snv_p145a_c$G|snv_p145b_c$G|snv_p145e_c$G"

echo "=== [1/4] make + close $(date -u +%T) ==="
for d in 64 128; do
  SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f uv run --no-sync python snv_diag/p134_make.py arm=k150_$d > ../$O/make_$d.log 2>&1 || { tail -20 ../$O/make_$d.log; exit 1; }
done
env -u SNV_F0V5 -u SNV_F0V5_VETO HF_HUB_DISABLE_IMPLICIT_TOKEN=1 P142_ARMS=N,K,T,K144,K150_64 P139_PAIR_REF=K144 P139_CLOSE_OUT=results/snv_p150/close_64.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close_64.log 2>&1 || { tail -20 ../$O/close_64.log; exit 1; }
env -u SNV_F0V5 -u SNV_F0V5_VETO HF_HUB_DISABLE_IMPLICIT_TOKEN=1 P142_ARMS=N,K,T,K145,K150_128 P139_PAIR_REF=K145 P139_CLOSE_OUT=results/snv_p150/close_128.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close_128.log 2>&1 || { tail -20 ../$O/close_128.log; exit 1; }
uv run --no-sync python snv_diag/p150_judge.py > ../$O/judge.log 2>&1
grep -A6 '"T1"' ../$O/judge.json

export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1 P133_ODIR=$O

echo "=== [2/4] bgm $(date -u +%T) ==="
[ -f ../$O/bgm4.json ] || uv run --no-sync python snv_diag/i13_bgm_dev_probe.py "$B64" "$F64" "$B128" "$F128" n=30 pool=dev mix=0 conds=lead0,claplead15,mus10 out=$O/bgm4.json > ../$O/bgm4.log 2>&1 || { tail -30 ../$O/bgm4.log; exit 1; }

echo "=== [3/4] gates $(date -u +%T) ==="
for d in 64 128; do
  [ $d = 64 ] && { F=$F64; A=c5fk64b2; } || { F=$F128; A=c5fk128b2; }
  echo "--- $d new / ff216 / land $(date -u +%T)"
  [ -f ../$O/new_$A.json ] || P133_ARMS=$A SNV_GUARD=1 uv run --no-sync python snv_diag/p133_new.py > ../$O/new_$d.log 2>&1 || { tail -30 ../$O/new_$d.log; exit 1; }
  [ -f ../$O/ff216a_$A.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$F" js=3,4,5 out=$O/ff216a_$A.json > ../$O/ff216a_$d.log 2>&1 || { tail -20 ../$O/ff216a_$d.log; exit 1; }
  [ -f ../$O/ff216b_$A.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$F" js=6,7,8 out=$O/ff216b_$A.json > ../$O/ff216b_$d.log 2>&1 || { tail -20 ../$O/ff216b_$d.log; exit 1; }
  [ -f ../results/snv_p133/land_devB_$A.json ] || SNV_GUARD=1 uv run --no-sync python snv_diag/p133_land.py arm=$A set=devB n=81 > ../$O/land_$d.log 2>&1 || { tail -20 ../$O/land_$d.log; exit 1; }
  uv run --no-sync python snv_diag/p133_land.py arm=sum set=devB > ../$O/land_sum.log 2>&1 || { tail -20 ../$O/land_sum.log; exit 1; }
  echo "--- $d devB / devA $(date -u +%T)"
  [ -f ../$O/devb_rows_$A.json ] || SNV_KS=0,7 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$F" set=devB n=81 out=$O/devb_rows_$A.json prereg=$O/prereg.yaml > ../$O/devb_$d.log 2>&1 || { tail -20 ../$O/devb_$d.log; exit 1; }
  [ -f ../$O/devb_rows_k12_$A.json ] || SNV_KS=12 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$F" set=devB n=81 out=$O/devb_rows_k12_$A.json prereg=$O/prereg.yaml > ../$O/devb_k12_$d.log 2>&1 || { tail -20 ../$O/devb_k12_$d.log; exit 1; }
  [ -f ../$O/deva_rows_$A.json ] || SNV_KS=0,7 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$F" set=devA n=158 out=$O/deva_rows_$A.json prereg=$O/prereg.yaml > ../$O/deva_$d.log 2>&1 || { tail -20 ../$O/deva_$d.log; exit 1; }
  uv run --no-sync python snv_diag/p150_judge.py > ../$O/judge.log 2>&1
done

echo "=== [4/4] judge $(date -u +%T) ==="
uv run --no-sync python snv_diag/p150_judge.py > ../$O/judge.log 2>&1 || { tail -20 ../$O/judge.log; exit 1; }
grep -E '"branch"' ../$O/judge.json
echo "=== P150 DONE $(date -u +%T) ==="
