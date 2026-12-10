#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p149
P=$(cat ../$O/run.pid)
while kill -0 "$P" 2>/dev/null; do sleep 30; done
exec 9> ../results/snv_p97/gpu_row.lock
flock 9
export OMP_NUM_THREADS=4 SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SNV_FEAT=data/snv_p_feat_v5t5f SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500
export SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_GATE_IF0=none SNV_F0V5_VETO=1
echo "=== where $(date -u +%T) ==="
uv run --no-sync python snv_diag/p149_where.py > ../$O/b.log 2>&1 || { tail -20 ../$O/b.log; exit 1; }
uv run --no-sync python snv_diag/p149_where.py arm=judge > ../$O/b_judge.log 2>&1 || { tail -20 ../$O/b_judge.log; exit 1; }
grep -E '"branch"' ../$O/b_judge.json
echo "=== gate S K128mu $(date -u +%T) ==="
cd ..
LVC_K3G=results/snv_p149_k3g16kv_f0_k128mu_export cargo test --release -p lightvc-core --features model-tests gate_s_k3g16 -- --ignored --nocapture --test-threads=1 > $O/rust_gate_s.log 2>&1
grep -E "関門 S の最悪|test result" $O/rust_gate_s.log
echo "=== P149 B DONE $(date -u +%T) ==="
