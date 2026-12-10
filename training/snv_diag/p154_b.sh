#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p154
X=results/snv_p154_k3g16kv_f0_cm_export
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1
F() { echo "ens:snv_p144a_c+mask:snv_p126_gate_i80+fb:anch|snv_p144b_c+mask:snv_p126_gate_i80+fb:anch|snv_p144e_c+mask:snv_p126_gate_i80+fb:anch"; }
FC() { echo "ens:snv_p154a_c+mask:snv_p126_gate_i80+cm:snv_p153_u+fb:anch|snv_p154b_c+mask:snv_p126_gate_i80+cm:snv_p153_u+fb:anch|snv_p154e_c+mask:snv_p126_gate_i80+cm:snv_p153_u+fb:anch"; }

(
echo "=== [x] export (CPU) $(date -u +%T) ==="
[ -f ../$X/manifest.json ] || SNV_DEV=cpu nice -n 5 uv run --no-sync python export_snv_k3g.py --members snv_p154a_c,snv_p154b_c,snv_p154e_c --gate snv_p126_gate_i80 --front ../results/snv_p154_gate_cm_export --cm snv_p153_u \
  --voc-export results/snv_p123_s/export_20k --f0v5-export results/snv_p138_f0v5_export --f0v5-embed --out ../$X > ../$O/export.log 2>&1 || { tail -20 ../$O/export.log; exit 1; }
head -3 ../$O/export.log | cut -c1-300
) > ../$O/b_export.log 2>&1 &
XP=$!

(
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
echo "=== [1/5] bgm mus10 / lead0 / claplead15 $(date -u +%T) ==="
[ -f ../$O/b_bgm.json ] || uv run --no-sync python snv_diag/i13_bgm_dev_probe.py "$(F)" "$(FC)" n=30 pool=dev mix=0 conds=mus10,lead0,claplead15 out=$O/b_bgm.json > ../$O/b_bgm.log 2>&1 || { tail -30 ../$O/b_bgm.log; exit 1; }
uv run --no-sync python snv_diag/p154_b.py arm=bgmpair > ../$O/b_bgm_pair.log 2>&1 || { tail -20 ../$O/b_bgm_pair.log; exit 1; }
echo "=== [2/5] ff216 $(date -u +%T) ==="
[ -f ../$O/ff216a_cm.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$(FC)" js=3,4,5 out=$O/ff216a_cm.json > ../$O/ff216a_cm.log 2>&1 || { tail -20 ../$O/ff216a_cm.log; exit 1; }
[ -f ../$O/ff216b_cm.json ] || uv run --no-sync python snv_diag/p3_ff_probe.py "$(FC)" js=6,7,8 out=$O/ff216b_cm.json > ../$O/ff216b_cm.log 2>&1 || { tail -20 ../$O/ff216b_cm.log; exit 1; }
echo "=== [3/5] devB land $(date -u +%T) ==="
[ -f ../results/snv_p133/land_devB_c5fk154cm.json ] || SNV_GUARD=1 uv run --no-sync python snv_diag/p133_land.py arm=c5fk154cm set=devB n=81 > ../$O/land_devB_cm.log 2>&1 || { tail -20 ../$O/land_devB_cm.log; exit 1; }
uv run --no-sync python snv_diag/p133_land.py arm=sum set=devB > ../$O/land_devB_sum.log 2>&1 || { tail -20 ../$O/land_devB_sum.log; exit 1; }
echo "=== [4/5] devB (k 0,7 / 12) and devA $(date -u +%T) ==="
[ -f ../$O/devb_rows_cm.json ] || SNV_KS=0,7 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$(FC)" set=devB n=81 out=$O/devb_rows_cm.json prereg=$O/prereg.yaml > ../$O/devb_cm.log 2>&1 || { tail -20 ../$O/devb_cm.log; exit 1; }
[ -f ../$O/devb_rows_k12_cm.json ] || SNV_KS=12 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$(FC)" set=devB n=81 out=$O/devb_rows_k12_cm.json prereg=$O/prereg.yaml > ../$O/devb_k12_cm.log 2>&1 || { tail -20 ../$O/devb_k12_cm.log; exit 1; }
[ -f ../$O/deva_rows_cm.json ] || SNV_KS=0,7 SNV_GUARD=1 uv run --no-sync python snv_dev_eval.py "$(FC)" set=devA n=158 out=$O/deva_rows_cm.json prereg=$O/prereg.yaml > ../$O/deva_cm.log 2>&1 || { tail -20 ../$O/deva_cm.log; exit 1; }
uv run --no-sync python snv_diag/p154_b.py arm=pool > ../$O/b_pool.log 2>&1 || { tail -20 ../$O/b_pool.log; exit 1; }
) || exit 1

wait $XP || { echo "export failed"; cat ../$O/b_export.log; exit 1; }
cat ../$O/b_export.log
echo "=== [5/5] judge $(date -u +%T) ==="
uv run --no-sync python snv_diag/p154_b.py arm=judge > ../$O/b_judge.log 2>&1 || { tail -20 ../$O/b_judge.log; exit 1; }
cat ../$O/b_judge.log
echo "=== Rust: candidate parity + ship gate + gate S $(date -u +%T) ==="
cd ..
cargo build --release -p lightvc-core --features model-tests --tests > $O/rust_build.log 2>&1 || { tail -20 $O/rust_build.log; exit 1; }
LVC_K3G_CAND=$X cargo test --release -p lightvc-core --features model-tests cand_end_to_end -- --ignored --nocapture --test-threads=1 > $O/rust_cand.log 2>&1; grep -E "候補|関門|未来|台帳|test result|panicked" $O/rust_cand.log | head -20
for r in 0 1; do
  for e in snv_p144_k3g16kv_f0_export snv_p154_k3g16kv_f0_cm_export; do
    LVC_S_N=3 LVC_K3G=results/$e cargo test --release -p lightvc-core --features model-tests gate_s_k3g16 -- --ignored --nocapture --test-threads=1 2>&1 | grep -E "関門 S の最悪"
  done
done
echo "=== STEP B DONE $(date -u +%T) ==="
