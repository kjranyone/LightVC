#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
O=results/snv_p149
exec 9> results/snv_p97/gpu_row.lock
flock 9
cargo build --release -p lightvc-core --features model-tests --tests > $O/s_ab_build.log 2>&1 || { tail -20 $O/s_ab_build.log; exit 1; }
for r in 0 1 2 3; do
  for e in snv_p144_k3g16kv_f0_export snv_p149_k3g16kv_f0_k128mu_export snv_p148_k3g16kv_f0_anchmu_export; do
    echo "=== round $r $e $(date -u +%T) ==="
    LVC_S_N=3 LVC_K3G=results/$e cargo test --release -p lightvc-core --features model-tests gate_s_k3g16 -- --ignored --nocapture --test-threads=1 2>&1 | grep -E "関門 S"
  done
done
echo "=== S AB DONE $(date -u +%T) ==="
