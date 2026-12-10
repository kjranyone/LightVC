#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p153
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1
F() { echo "ens:snv_p144a_c+mask:snv_p126_gate_i80${1:-}+fb:anch|snv_p144b_c+mask:snv_p126_gate_i80${1:-}+fb:anch|snv_p144e_c+mask:snv_p126_gate_i80${1:-}+fb:anch"; }
CM=+cm:snv_p153_u

(
echo "=== [5/5] ruler (product form) $(date -u +%T) ==="
UP=$(cat ../$O/feat_UF.pid)
while kill -0 "$UP" 2>/dev/null || ps -eo args | grep -v grep | grep -q "p153_feat.py masks=O"; do sleep 60; done
for d in K144_153UF_X K144_153UF_SELF K144_153OF_X; do
  n=$(ls ../results/snv_p134/wav/$d 2>/dev/null | grep -c wav)
  [ "$n" -ge 30 ] || { echo "$d は $n 声だけ"; exit 1; }
done
[ -f ../$O/close_b.json ] || env -u SNV_F0V5 -u SNV_F0V5_VETO P142_ARMS=N,K,T,K144,K144_SELF,K144_153U_X,K144_153O_X,K144_153UF_X,K144_153UF_SELF,K144_153OF_X P139_PAIR_REF=K144 P139_PAIRS=K144_153UF_SELF:K144_SELF,K144_153UF_X:K144_153U_X,K144_153OF_X:K144_153O_X P139_CLOSE_OUT=$O/close_b.json uv run --no-sync python snv_diag/p139_close.py > ../$O/close_b.log 2>&1 || { tail -20 ../$O/close_b.log; exit 1; }
) > ../$O/b_ruler.log 2>&1 &
RP=$!

(
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
echo "=== [1/5] bgm mus10 / lead0 / claplead15 $(date -u +%T) ==="
[ -f ../$O/b_bgm.json ] || uv run --no-sync python snv_diag/i13_bgm_dev_probe.py "$(F)" "$(F $CM)" n=30 pool=dev mix=0 conds=mus10,lead0,claplead15 out=$O/b_bgm.json > ../$O/b_bgm.log 2>&1 || { tail -30 ../$O/b_bgm.log; exit 1; }
uv run --no-sync python snv_diag/p153_b.py arm=bgmpair > ../$O/b_bgm_pair.log 2>&1 || { tail -20 ../$O/b_bgm_pair.log; exit 1; }

echo "=== [2/5] ff216 $(date -u +%T) ==="
[ -f ../$O/ff216a_cm.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$(F $CM)" js=3,4,5 out=$O/ff216a_cm.json > ../$O/ff216a_cm.log 2>&1 || { tail -20 ../$O/ff216a_cm.log; exit 1; }
[ -f ../$O/ff216b_cm.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$(F $CM)" js=6,7,8 out=$O/ff216b_cm.json > ../$O/ff216b_cm.log 2>&1 || { tail -20 ../$O/ff216b_cm.log; exit 1; }

echo "=== [3/5] devB land $(date -u +%T) ==="
[ -f ../results/snv_p133/land_devB_c5fk64cm.json ] || SNV_GUARD=1 uv run --no-sync python snv_diag/p133_land.py arm=c5fk64cm set=devB n=81 > ../$O/land_devB_cm.log 2>&1 || { tail -20 ../$O/land_devB_cm.log; exit 1; }
uv run --no-sync python snv_diag/p133_land.py arm=sum set=devB > ../$O/land_devB_sum.log 2>&1 || { tail -20 ../$O/land_devB_sum.log; exit 1; }

echo "=== [4/5] devB (k 0,7 / 12) and devA $(date -u +%T) ==="
[ -f ../$O/devb_rows_cm.json ] || SNV_KS=0,7 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$(F $CM)" set=devB n=81 out=$O/devb_rows_cm.json prereg=$O/prereg.yaml > ../$O/devb_cm.log 2>&1 || { tail -20 ../$O/devb_cm.log; exit 1; }
[ -f ../$O/devb_rows_k12_cm.json ] || SNV_KS=12 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$(F $CM)" set=devB n=81 out=$O/devb_rows_k12_cm.json prereg=$O/prereg.yaml > ../$O/devb_k12_cm.log 2>&1 || { tail -20 ../$O/devb_k12_cm.log; exit 1; }
[ -f ../$O/deva_rows_cm.json ] || SNV_KS=0,7 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$(F $CM)" set=devA n=158 out=$O/deva_rows_cm.json prereg=$O/prereg.yaml > ../$O/deva_cm.log 2>&1 || { tail -20 ../$O/deva_cm.log; exit 1; }
uv run --no-sync python snv_diag/p153_b.py arm=pool > ../$O/b_pool.log 2>&1 || { tail -20 ../$O/b_pool.log; exit 1; }
) || exit 1

wait $RP || { echo "ruler failed"; tail -5 ../$O/b_ruler.log; exit 1; }
cat ../$O/b_ruler.log
uv run --no-sync python snv_diag/p153_b.py arm=judge > ../$O/b_judge.log 2>&1 || { tail -20 ../$O/b_judge.log; exit 1; }
cat ../$O/b_judge.log
echo "=== STEP B DONE $(date -u +%T) ==="
