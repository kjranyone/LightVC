#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
P=$1
while kill -0 $P 2>/dev/null; do sleep 60; done
echo "=== train done $(date -u +%T) ==="
grep '"eval_it": 20000' ../results/snv_p176_r240y.train.log | cut -c1-700
[ -f ../results/snv_p176_r240y/snap/ema_20k.pt ] || { echo "ema_20k が無い"; exit 14; }
bash snv_diag/p177_deva.sh r240y
uv run --no-sync python snv_diag/p177_pool.py
echo "=== DONE $(date -u +%T) ==="
