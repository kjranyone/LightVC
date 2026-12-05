#!/usr/bin/env bash
set -euo pipefail
F='ens:snv_p133a_c+mask:snv_p126_gate_i80+fb:anch|snv_p133b_c+mask:snv_p126_gate_i80+fb:anch|snv_p133e_c+mask:snv_p126_gate_i80+fb:anch'
O=results/snv_p138f
Q=results/snv_p133
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1 P133_ODIR=$O

echo "=== [0/6] item 8 $(date -u +%T) ==="
[ -d ../$Q/ear/raw_cand5f ] || SNV_GUARD=1 uv run --no-sync python snv_diag/p133_make_ear.py arm=cand5f > ../$O/make_cand5f.log 2>&1 || { tail -30 ../$O/make_cand5f.log; exit 1; }
[ -f ../$Q/item8_cand5f.json ] || P133_CK=results/snv_p133_t5/last.pt P133_CAND=cand5f uv run --no-sync python snv_diag/p133_item8.py > ../$O/item8_cand5f.log 2>&1 || { tail -30 ../$O/item8_cand5f.log; exit 1; }

echo "=== [1/6] new gates $(date -u +%T) ==="
[ -f ../$O/new_cand5f.json ] || P133_ARMS=cand5f SNV_GUARD=1 uv run --no-sync python snv_diag/p133_new.py > ../$O/new.log 2>&1 || { tail -30 ../$O/new.log; exit 1; }
tail -n 1 ../$O/new.log | cut -c1-600

echo "=== [2/6] P120 & probe4 $(date -u +%T) ==="
[ -f ../$O/eval_probes.json ] || SNV_GUARD=1 uv run --no-sync python snv_diag/p133_eval.py > ../$O/eval.log 2>&1 || { tail -30 ../$O/eval.log; exit 1; }
grep -E "^(P120|PROBE4)" ../$O/eval.log | cut -c1-700

echo "=== [3/6] bgm $(date -u +%T) ==="
[ -f ../$O/bgm_C5F.json ] || uv run --no-sync python snv_diag/i13_bgm_dev_probe.py "$F" n=6 pool=dev mix=0 conds=mus10,lead0,claplead15 out=$O/bgm_C5F.json > ../$O/bgm_C5F.log 2>&1 || { tail -30 ../$O/bgm_C5F.log; exit 1; }
grep -E '"cer"|pad_db_median|"mus10"|"lead0"|"claplead15"|\|F"|\|self"' ../$O/bgm_C5F.log | tail -n 30

echo "=== [4/6] ff216 $(date -u +%T) ==="
[ -f ../$O/ff216a_C5F.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$F" js=3,4,5 out=$O/ff216a_C5F.json
[ -f ../$O/ff216b_C5F.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$F" js=6,7,8 out=$O/ff216b_C5F.json

echo "=== [5/6] devB land (k=0,7) $(date -u +%T) ==="
[ -f ../$Q/land_devB_cand5f.json ] || SNV_GUARD=1 uv run --no-sync python snv_diag/p133_land.py arm=cand5f set=devB n=81 > ../$O/land_devB_cand5f.log 2>&1 || { tail -20 ../$O/land_devB_cand5f.log; exit 1; }
tail -n 1 ../$O/land_devB_cand5f.log
uv run --no-sync python snv_diag/p133_land.py arm=sum set=devB > ../$O/land_devB_sum.log 2>&1

echo "=== [6/6] devB CER / M (k=0,7 と 12) $(date -u +%T) ==="
for part in "0,7:" "12:_k12"; do
  ks=${part%%:*}; sfx=${part##*:}
  [ -f ../$O/devb_rows${sfx}_cand5f.json ] || SNV_KS=$ks SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$F" set=devB n=81 out=$O/devb_rows${sfx}_cand5f.json prereg=results/snv_p138/prereg.yaml > ../$O/devb${sfx}_cand5f.log 2>&1 || { tail -20 ../$O/devb${sfx}_cand5f.log; exit 1; }
  uv run --no-sync python snv_diag/p96_pair_diff.py ../$Q/devb_rows${sfx}_product.json ../$O/devb_rows${sfx}_cand5f.json ../$O/pair_devb${sfx}_cand5f.json devB
  uv run --no-sync python snv_diag/p96_pair_diff.py ../$Q/devb_rows${sfx}_cand.json ../$O/devb_rows${sfx}_cand5f.json ../$O/pair_devb${sfx}_cand5f_vs_cand.json devB
done
echo "=== ALL STAGE P138 GATES DONE $(date -u +%T) ==="
