#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=$1; ARM=$2; P=$3
while kill -0 $P 2>/dev/null; do sleep 60; done
echo "=== $TAG train done $(date -u +%T) ==="
grep '"eval_it": 20000' ../results/$TAG.train.log | cut -c1-700
[ -f ../results/$TAG/snap/ema_20k.pt ] || { echo "ema_20k が無い"; exit 14; }
bash snv_diag/p177_deva.sh $ARM
uv run --no-sync python snv_diag/p177_pool.py > /dev/null
echo "=== $TAG DONE $(date -u +%T) ==="
