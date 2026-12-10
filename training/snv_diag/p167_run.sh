#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p167
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
echo "=== wait js1 $(date -u +%T) ==="
P6=$(cat ../results/snv_p166/run.pid)
until grep -q "=== ff216 jS" ../results/snv_p166/run.log || ! kill -0 "$P6" 2>/dev/null; do sleep 60; done
echo "=== train je $(date -u +%T) ==="
( export SNV_ENVC=1 SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  exec uv run --no-sync python train_snv_p16.py --tag diag_p167_je --joint --init results/snv_p144e_c/last.pt --cpc results/snv_p133e_cpc/last.pt --pca results/snv_p144/pca_c64_e.npy --cb results/snv_p144/codebook_k128_e.npz --joint_b results/snv_p144a_c/last.pt --joint_e results/snv_p144b_c/last.pt --no_rend --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json
) > ../results/diag_p167_je.train.log 2>&1 || { echo "学習が失敗"; tail -5 ../results/diag_p167_je.train.log; exit 14; }
grep "^eval" ../results/diag_p167_je.train.log | tail -1 | cut -c1-300
echo "=== ff216 jT $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "ens:diag_p161_j$G|diag_p164_jb$G|diag_p167_je$G" js=3,4,5 out=$O/ff216_jT.json > ../$O/ff216_jT.log 2>&1 || { echo "ff216 jT が失敗"; tail -5 ../$O/ff216_jT.log; exit 15; }
echo "=== eval $(date -u +%T) ==="
SYS=je,jT
[ -f ../results/diag_p166_js1/last.pt ] && SYS=je,jT,jT4
env $EV P161_SYS=$SYS P161_PAIRS=jT:je P161_OUT=$O/eval.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval.log 2>&1 || { echo "評価が失敗"; tail -5 ../$O/eval.log; exit 16; }
uv run --no-sync python - <<'PY'
import json
from pathlib import Path
import numpy as np
import torch
R = Path("../results")
O = R / "snv_p167"
pv: dict = {}
for f in ("snv_p161/eval.json", "snv_p163/eval.json", "snv_p164/eval.json", "snv_p166/eval.json", "snv_p167/eval.json"):
    if (R / f).exists():
        pv |= json.load(open(R / f))["pair_by_voice"]
print("ff216 jT", list(json.load(open(O / "ff216_jT.json"))["systems"].values())[0])
g = np.random.default_rng(0)
ci = lambda dd: [round(float(np.quantile([dd[g.integers(0, len(dd), len(dd))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
for x, y in (("jT", "kE"), ("jT", "jE2"), ("je", "j"), ("je", "kE"), ("jT", "P"), ("jT4", "kE"), ("jT4", "jT"), ("jT4", "P"), ("jT", "jS")):
    for c in ("self", "cross"):
        if f"{x}|{c}" in pv and f"{y}|{c}" in pv:
            dd = np.array(pv[f"{x}|{c}"]) - np.array(pv[f"{y}|{c}"])
            print(f"pair_{x}_minus_{y}_{c}", round(float(dd.mean()), 4), ci(dd), int((dd < 0).sum()))
e = json.load(open(O / "eval.json"))
print("pair", e["ssl12_paired"])
print("lost", {k: v["fine_lt8"] for k, v in e["lost"].items()}, "fd12", e.get("fd12"))
print("amount", {k: (v["mid_fast"], v["hi_fast"]) for k, v in e["amount_vs_teacher"].items()})
st = torch.load(R / "diag_p167_je/last.pt", map_location="cpu", weights_only=False)
print("M_norms je", {k: round(float(st[k]["weight"].norm()), 3) for k in ("Mb", "Me")})
print("val_c_l1", {t: json.load(open(R / t / "train_log.json"))["evals"][-1]["val_c_l1"] for t in ("diag_p161_j", "diag_p164_jb", "diag_p167_je")}, "je floor", json.load(open(R / "diag_p167_je/train_log.json"))["floors"]["val_c_l1"])
PY
echo "=== DONE $(date -u +%T) ==="
