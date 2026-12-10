#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p162
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
for k in nb:101 ne:110 a:100; do
  n=${k%%:*}; m=${k##*:}
  echo "=== ff216 j$n $(date -u +%T) ==="
  env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "diag_p161_j+mask:snv_p126_gate_i80+jk:$m+fb:anch" js=3,4,5 out=$O/ff216_j$n.json > ../$O/ff216_j$n.log 2>&1 || { echo "ff216 j$n が失敗"; tail -5 ../$O/ff216_j$n.log; exit 1; }
done
echo "=== eval $(date -u +%T) ==="
env $EV P161_SYS=j,jnb,jne,ja P161_PAIRS=jnb:j,jne:j,ja:j P161_OUT=$O/eval.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval.log 2>&1 || { echo "評価が失敗"; tail -5 ../$O/eval.log; exit 1; }
uv run --no-sync python - <<'PY'
import json
import numpy as np
O = "../results/snv_p162"
for k in ("jnb", "jne", "ja"):
    print("ff216", k, list(json.load(open(f"{O}/ff216_{k}.json"))["systems"].values())[0])
e = json.load(open(f"{O}/eval.json"))
p = json.load(open("../results/snv_p161/eval.json"))["pair_by_voice"]
same = all(abs(a - b) < 1e-5 for c in ("self", "cross") for a, b in zip(e["pair_by_voice"][f"j|{c}"], p[f"j|{c}"]))
print("j_reproduces_p161", same)
g = np.random.default_rng(0)
for c in ("self", "cross"):
    dd = np.array(e["pair_by_voice"][f"ja|{c}"]) - np.array(p[f"ka|{c}"])
    print(f"pair_ja_minus_ka_{c}", round(float(dd.mean()), 4), [round(float(np.quantile([dd[g.integers(0, 30, 30)].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)], int((dd < 0).sum()))
print("pair", e["ssl12_paired"])
for k, v in e.items():
    if (k.startswith("pair_") and k != "pair_by_voice") or k.startswith("fine_"):
        print(k, v)
print("lost", {k: v["fine_lt8"] for k, v in e["lost"].items()})
print("fd12", e.get("fd12"))
print("amount", {k: (v["mid_fast"], v["hi_fast"]) for k, v in e["amount_vs_teacher"].items()})
PY
echo "=== DONE $(date -u +%T) ==="
