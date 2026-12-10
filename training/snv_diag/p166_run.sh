#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p166
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
echo "=== train js1 $(date -u +%T) ==="
( export SNV_ENVC=1 SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  exec uv run --no-sync python train_snv_p16.py --tag diag_p166_js1 --joint --init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca results/snv_p144/pca_c64_a.npy --cb results/snv_p144/codebook_k128_a.npz --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 1 --xdir data/snv_p_feat_x16_v5 --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json
) > ../results/diag_p166_js1.train.log 2>&1 || { echo "学習が失敗"; tail -5 ../results/diag_p166_js1.train.log; exit 14; }
grep "^eval" ../results/diag_p166_js1.train.log | tail -1 | cut -c1-300
echo "=== ff216 jS $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "ens:diag_p161_j$G|diag_p164_jb$G|diag_p166_js1$G" js=3,4,5 out=$O/ff216_jS.json > ../$O/ff216_jS.log 2>&1 || { echo "ff216 jS が失敗"; tail -5 ../$O/ff216_jS.log; exit 15; }
echo "=== eval $(date -u +%T) ==="
env $EV P161_SYS=js1,jS P161_PAIRS=jS:js1 P161_OUT=$O/eval.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval.log 2>&1 || { echo "評価が失敗"; tail -5 ../$O/eval.log; exit 16; }
cat > ../$O/summary.py <<'PY'
import json
import sys
from pathlib import Path
import numpy as np
import torch
R = Path("../results")
O = R / "snv_p166"
pv: dict = {}
for f in ("snv_p161/eval.json", "snv_p163/eval.json", "snv_p164/eval.json", "snv_p165/eval.json", "snv_p166/eval.json", "snv_p166/eval_f.json"):
    if (R / f).exists():
        pv |= json.load(open(R / f))["pair_by_voice"]
for f in ("ff216_jS.json", "ff216_jEf.json"):
    if (O / f).exists():
        print(f, list(json.load(open(O / f))["systems"].values())[0])
g = np.random.default_rng(0)
ci = lambda dd: [round(float(np.quantile([dd[g.integers(0, len(dd), len(dd))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
pairs = [("jS", "kE"), ("jS", "jE2"), ("js1", "j"), ("js1", "kE"), ("jS", "P"), ("jS", "j"), ("jE2", "P")]
if "jEf|cross" in pv:
    pairs += [("jEf", "kE"), ("jEf", "jE2"), ("jSf", "kE"), ("jSf", "jS"), ("jEf", "P"), ("jSf", "P")]
for x, y in pairs:
    for c in ("self", "cross"):
        if f"{x}|{c}" in pv and f"{y}|{c}" in pv:
            dd = np.array(pv[f"{x}|{c}"]) - np.array(pv[f"{y}|{c}"])
            print(f"pair_{x}_minus_{y}_{c}", round(float(dd.mean()), 4), ci(dd), int((dd < 0).sum()))
print("pair", {k: round(float(np.mean(v)), 4) for k, v in pv.items() if k.split("|")[0] in ("js1", "jS", "jEf", "jSf", "jE2", "kE", "P", "j")})
for f in ("eval.json", "eval_f.json"):
    if (O / f).exists():
        e = json.load(open(O / f))
        print(f, "lost", {k: v["fine_lt8"] for k, v in e["lost"].items()}, "fd12", e.get("fd12"))
        print(f, "amount", {k: (v["mid_fast"], v["hi_fast"]) for k, v in e["amount_vs_teacher"].items()})
st = torch.load(R / "diag_p166_js1/last.pt", map_location="cpu", weights_only=False)
print("M_norms js1", {k: round(float(st[k]["weight"].norm()), 3) for k in ("Mb", "Me")})
print("val_c_l1", {t: json.load(open(R / t / "train_log.json"))["evals"][-1]["val_c_l1"] for t in ("diag_p161_j", "diag_p164_jb", "diag_p166_js1")})
PY
uv run --no-sync python ../$O/summary.py
echo "=== wait jf $(date -u +%T) ==="
P5=$(cat ../results/snv_p165/run.pid)
while kill -0 "$P5" 2>/dev/null; do sleep 60; done
if [ -f ../results/diag_p165_jf/last.pt ]; then
  echo "=== ff216 jEf $(date -u +%T) ==="
  env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "ens:diag_p161_j$G|diag_p164_jb$G|diag_p165_jf$G" js=3,4,5 out=$O/ff216_jEf.json > ../$O/ff216_jEf.log 2>&1 || echo "ff216 jEf が失敗"
  echo "=== eval f $(date -u +%T) ==="
  env $EV P161_SYS=jEf,jSf P161_PAIRS=jSf:jEf P161_OUT=$O/eval_f.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval_f.log 2>&1 || echo "評価 f が失敗"
  uv run --no-sync python ../$O/summary.py
else
  echo "jf が無い(段 P165 が途中で止まった)"
fi
echo "=== DONE $(date -u +%T) ==="
