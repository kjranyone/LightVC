#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p168
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
C="--circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --joint_x results/diag_p165f_cpc --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json"
echo "=== train jbf jef $(date -u +%T) ==="
( export SNV_ENVC=1 SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  exec uv run --no-sync python train_snv_p16.py --tag diag_p168_jbf --joint --init results/snv_p144b_c/last.pt --cpc results/snv_p133b_cpc/last.pt --pca results/snv_p144/pca_c64_b.npy --cb results/snv_p144/codebook_k128_b.npz --joint_b results/snv_p144a_c/last.pt $C
) > ../results/diag_p168_jbf.train.log 2>&1 &
PB=$!
( export SNV_ENVC=1 SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  exec uv run --no-sync python train_snv_p16.py --tag diag_p168_jef --joint --init results/snv_p144e_c/last.pt --cpc results/snv_p133e_cpc/last.pt --pca results/snv_p144/pca_c64_e.npy --cb results/snv_p144/codebook_k128_e.npz --joint_b results/snv_p144a_c/last.pt --joint_e results/snv_p144b_c/last.pt --no_rend $C
) > ../results/diag_p168_jef.train.log 2>&1 &
PE=$!
wait $PB; RB=$?
wait $PE; RE=$?
for t in jbf jef; do grep "^eval" ../results/diag_p168_$t.train.log | tail -1 | cut -c1-300; done
[ $RB -eq 0 ] && [ $RE -eq 0 ] || { echo "学習が失敗 $RB $RE"; tail -5 ../results/diag_p168_jbf.train.log ../results/diag_p168_jef.train.log; exit 14; }
echo "=== ff432 $(date -u +%T) ==="
TF="ens:diag_p165_jf$G|diag_p168_jbf$G|diag_p168_jef$G"
TT="ens:diag_p161_j$G|diag_p164_jb$G|diag_p167_je$G"
KE="ens:snv_p154a_k$G|snv_p154b_k$G|snv_p154e_k$G"
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "$TF" js=3,4,5 out=$O/ff216a_jTf.json > ../$O/ff216a_jTf.log 2>&1 || echo "ff jTf a が失敗"
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "$TF" js=6,7,8 out=$O/ff216b_jTf.json > ../$O/ff216b_jTf.log 2>&1 || echo "ff jTf b が失敗"
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "$TT" js=6,7,8 out=$O/ff216b_jT.json > ../$O/ff216b_jT.log 2>&1 || echo "ff jT b が失敗"
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "$KE" js=6,7,8 out=$O/ff216b_kE.json > ../$O/ff216b_kE.log 2>&1 || echo "ff kE b が失敗"
echo "=== eval $(date -u +%T) ==="
env $EV P161_SYS=jbf,jef,jTf P161_PAIRS=jTf:jbf P161_OUT=$O/eval.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval.log 2>&1 || { echo "評価が失敗"; tail -5 ../$O/eval.log; exit 16; }
cat > ../$O/summary.py <<'PY'
import json
from pathlib import Path
import numpy as np
import torch
R = Path("../results")
O = R / "snv_p168"
pv: dict = {}
for f in ("snv_p161/eval.json", "snv_p163/eval.json", "snv_p164/eval.json", "snv_p165/eval.json", "snv_p166/eval.json", "snv_p166/eval_f.json", "snv_p167/eval.json", "snv_p168/eval.json"):
    if (R / f).exists():
        pv |= json.load(open(R / f))["pair_by_voice"]
g = np.random.default_rng(0)
ci = lambda dd: [round(float(np.quantile([dd[g.integers(0, len(dd), len(dd))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
for x, y in (("jTf", "kE"), ("jTf", "jT"), ("jTf", "P"), ("jT", "P"), ("jbf", "jb"), ("jef", "je"), ("jbf", "jf"), ("jef", "jf"), ("jTf", "jEf")):
    for c in ("self", "cross"):
        if f"{x}|{c}" in pv and f"{y}|{c}" in pv:
            dd = np.array(pv[f"{x}|{c}"]) - np.array(pv[f"{y}|{c}"])
            print(f"pair_{x}_minus_{y}_{c}", round(float(dd.mean()), 4), ci(dd), int((dd < 0).sum()))
ff = {"jTf": ("snv_p168/ff216a_jTf.json", "snv_p168/ff216b_jTf.json"), "jT": ("snv_p167/ff216_jT.json", "snv_p168/ff216b_jT.json"), "kE": ("snv_p161/ff216_kE.json", "snv_p168/ff216b_kE.json"), "P": ("snv_p144/ff216a_K64.json", "snv_p144/ff216b_K64.json")}
tr: dict = {}
for k, (fa, fb) in ff.items():
    if all((R / f).exists() for f in (fa, fb)):
        t = [x for f in (fa, fb) for x in list(json.load(open(R / f))["trials"].values())[0]]
        tr[k] = {(x["u"], x["v"], x["j"]): (x["hit"], x["src"]) for x in t}
        print("ff432", k, "n", len(t), "M_FF", round(float(np.mean([x["hit"] for x in t])), 4), "src_FF", round(float(np.mean([x["src"] for x in t])), 4))
for a, b in (("jTf", "P"), ("jT", "P"), ("jTf", "kE"), ("jT", "kE"), ("jTf", "jT")):
    if a in tr and b in tr:
        cl = sorted({(u, v) for u, v, j in tr[a]})
        for i, nm in ((0, "M_FF"), (1, "src_FF")):
            arr = np.array([np.mean([tr[a][(u, v, j)][i] - tr[b][(u, v, j)][i] for j in range(3, 9)]) for u, v in cl])
            print(f"ff432_{a}_minus_{b}_{nm}", round(float(arr.mean()), 4), ci(arr))
e = json.load(open(O / "eval.json"))
print("pair", e["ssl12_paired"])
print("lost", {k: v["fine_lt8"] for k, v in e["lost"].items()}, "fd12", e.get("fd12"))
print("amount", {k: (v["mid_fast"], v["hi_fast"]) for k, v in e["amount_vs_teacher"].items()})
for t in ("diag_p168_jbf", "diag_p168_jef"):
    st = torch.load(R / t / "last.pt", map_location="cpu", weights_only=False)
    print("M_norms", t, {k: round(float(st[k]["weight"].norm()), 3) for k in ("Mb", "Me", "Mx0")}, "val_c_l1", json.load(open(R / t / "train_log.json"))["evals"][-1]["val_c_l1"])
PY
uv run --no-sync python ../$O/summary.py
echo "=== DONE $(date -u +%T) ==="
