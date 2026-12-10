#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p149
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1
F() { echo "ens:snv_p145a_c+mask:snv_p126_gate_i80+fb:$1|snv_p145b_c+mask:snv_p126_gate_i80+fb:$1|snv_p145e_c+mask:snv_p126_gate_i80+fb:$1"; }

echo "=== [1/5] bgm mus10 $(date -u +%T) ==="
[ -f ../$O/d_bgm.json ] || uv run --no-sync python snv_diag/i13_bgm_dev_probe.py "$(F anch)" "$(F anchmu)" n=30 pool=dev mix=0 conds=mus10 out=$O/d_bgm.json > ../$O/d_bgm.log 2>&1 || { tail -30 ../$O/d_bgm.log; exit 1; }
uv run --no-sync python snv_diag/p149_d.py arm=bgmpair > ../$O/d_bgm_pair.log 2>&1 || { tail -20 ../$O/d_bgm_pair.log; exit 1; }
grep -A3 '"cer"' ../$O/d_bgm_pair.json | head -4

echo "=== [2/5] ff216 $(date -u +%T) ==="
[ -f ../$O/ff216a_k128mu.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$(F anchmu)" js=3,4,5 out=$O/ff216a_k128mu.json > ../$O/ff216a_k128mu.log 2>&1 || { tail -20 ../$O/ff216a_k128mu.log; exit 1; }
[ -f ../$O/ff216b_k128mu.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$(F anchmu)" js=6,7,8 out=$O/ff216b_k128mu.json > ../$O/ff216b_k128mu.log 2>&1 || { tail -20 ../$O/ff216b_k128mu.log; exit 1; }

echo "=== [3/5] devB land $(date -u +%T) ==="
[ -f ../results/snv_p133/land_devB_c5fk128mu.json ] || SNV_GUARD=1 uv run --no-sync python snv_diag/p133_land.py arm=c5fk128mu set=devB n=81 > ../$O/land_devB_k128mu.log 2>&1 || { tail -20 ../$O/land_devB_k128mu.log; exit 1; }
uv run --no-sync python snv_diag/p133_land.py arm=sum set=devB > ../$O/land_devB_sum.log 2>&1 || { tail -20 ../$O/land_devB_sum.log; exit 1; }

echo "=== [4/5] devB (k 0,7 / 12) and devA $(date -u +%T) ==="
[ -f ../$O/devb_rows_k128mu.json ] || SNV_SWLOG=$O/swlog_devb_k128mu.jsonl SNV_KS=0,7 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$(F anchmu)" set=devB n=81 out=$O/devb_rows_k128mu.json prereg=$O/prereg.yaml > ../$O/devb_k128mu.log 2>&1 || { tail -20 ../$O/devb_k128mu.log; exit 1; }
[ -f ../$O/devb_rows_k12_k128mu.json ] || SNV_SWLOG=$O/swlog_devb_k12_k128mu.jsonl SNV_KS=12 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$(F anchmu)" set=devB n=81 out=$O/devb_rows_k12_k128mu.json prereg=$O/prereg.yaml > ../$O/devb_k12_k128mu.log 2>&1 || { tail -20 ../$O/devb_k12_k128mu.log; exit 1; }
[ -f ../$O/deva_rows_k128mu.json ] || SNV_SWLOG=$O/swlog_deva_k128mu.jsonl SNV_KS=0,7 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$(F anchmu)" set=devA n=158 out=$O/deva_rows_k128mu.json prereg=$O/prereg.yaml > ../$O/deva_k128mu.log 2>&1 || { tail -20 ../$O/deva_k128mu.log; exit 1; }

echo "=== [5/5] pool / judge $(date -u +%T) ==="
uv run --no-sync python snv_diag/p149_d.py arm=pool > ../$O/d_pool.log 2>&1 || { tail -20 ../$O/d_pool.log; exit 1; }
uv run --no-sync python snv_diag/p149_d.py arm=judge > ../$O/d_judge.log 2>&1 || { tail -20 ../$O/d_judge.log; exit 1; }
cat ../$O/d_judge.log
echo "=== STEP D DONE $(date -u +%T) ==="
