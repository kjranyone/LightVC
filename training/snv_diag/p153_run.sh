#!/bin/bash
cd /home/kojirotanaka/kjranyone/LightVC/training
SP=$(cat ../results/snv_p153_sess.pid)
while kill -0 $SP 2>/dev/null; do sleep 20; done
test -f ../results/snv_p153/sess.npz || { echo "sess.npz が無い"; exit 1; }
date -u +%FT%TZ
[ "$SKIP_SMOKE" = 1 ] || uv run --no-sync python train_snv_p153_mask.py --tag snv_p153_smoke --cond 1 --workers 12 --smoke > ../results/snv_p153_smoke.log 2>&1 || { tail -20 ../results/snv_p153_smoke.log; exit 1; }
[ "$SKIP_SMOKE" = 1 ] || grep -E "^val|done" ../results/snv_p153_smoke.log
date -u +%FT%TZ
uv run --no-sync python train_snv_p153_mask.py --tag snv_p153_c --cond 1 --workers 7 --prereg results/snv_p153/prereg.yaml > ../results/snv_p153_c.train.log 2>&1 &
echo $! > ../results/snv_p153_c.pid
uv run --no-sync python train_snv_p153_mask.py --tag snv_p153_u --cond 0 --workers 7 --prereg results/snv_p153/prereg.yaml > ../results/snv_p153_u.train.log 2>&1 &
echo $! > ../results/snv_p153_u.pid
wait
date -u +%FT%TZ
tail -n 2 ../results/snv_p153_c.train.log ../results/snv_p153_u.train.log
