#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p170
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_ESM=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
C="--joint --freeze_c --xz 1.0 --joint_x results/diag_p165f_cpc --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json"
TX="ens:diag_p170_jf_xz$G|diag_p170_jbf_xz$G|diag_p170_jef_xz$G"
echo "=== step b train xz $(date -u +%T) ==="
tr() { ( export SNV_ENVC=1 SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; exec uv run --no-sync python train_snv_p16.py --tag "$@" $C ) > ../results/$1.train.log 2>&1; }
tr diag_p170_jf_xz --init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca results/snv_p144/pca_c64_a.npy --cb results/snv_p144/codebook_k128_a.npz &
P1=$!
tr diag_p170_jbf_xz --init results/snv_p144b_c/last.pt --cpc results/snv_p133b_cpc/last.pt --pca results/snv_p144/pca_c64_b.npy --cb results/snv_p144/codebook_k128_b.npz --joint_b results/snv_p144a_c/last.pt &
P2=$!
tr diag_p170_jef_xz --init results/snv_p144e_c/last.pt --cpc results/snv_p133e_cpc/last.pt --pca results/snv_p144/pca_c64_e.npy --cb results/snv_p144/codebook_k128_e.npz --joint_b results/snv_p144a_c/last.pt --joint_e results/snv_p144b_c/last.pt --no_rend &
P3=$!
wait $P1; R1=$?
wait $P2; R2=$?
wait $P3; R3=$?
for t in jf jbf jef; do grep "^eval" ../results/diag_p170_${t}_xz.train.log | tail -1 | cut -c1-400; done
[ $R1 -eq 0 ] && [ $R2 -eq 0 ] && [ $R3 -eq 0 ] || { echo "学習が失敗 $R1 $R2 $R3"; tail -3 ../results/diag_p170_*_xz.train.log; exit 14; }
echo "=== step b ff432 + gz432 + eval $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "$TX" js=3,4,5,6,7,8 out=$O/ff432_xz.json > ../$O/ff432_xz.log 2>&1 &
A=$!
env $EV uv run --no-sync python snv_diag/p170_gz_probe.py "$TX" js=3,4,5,6,7,8 out=$O/gz432_xz.json > ../$O/gz432_xz.log 2>&1 &
B=$!
env $EV P161_SYS=jf_xz,jbf_xz,jef_xz,jTf_xz P161_PAIRS=jTf_xz:jf_xz P161_OUT=$O/eval_b.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval_b.log 2>&1 || echo "評価が失敗"
wait $A || echo "ff が失敗"; wait $B || echo "gz が失敗"
cat > ../$O/summary_b.py <<'PY'
import json
from pathlib import Path
import numpy as np
import torch
R = Path("../results")
O = R / "snv_p170"
G = "+mask:snv_p126_gate_i80+fb:anch"
ens = lambda ts: "ens:" + "|".join(f"{t}{G}" for t in ts)
NM = {"P": ens(["snv_p144a_c", "snv_p144b_c", "snv_p144e_c"]), "jTf": ens(["diag_p165_jf", "diag_p168_jbf", "diag_p168_jef"]), "jTf_fz": ens([f"diag_p169_{t}_fz" for t in ("jf", "jbf", "jef")]), "jTf_xz": ens([f"diag_p170_{t}_xz" for t in ("jf", "jbf", "jef")])}
ld = lambda fs: {k: {(x["u"], x["v"], x["j"]): x for x in t} for f in fs if f.exists() for k, t in json.load(open(f))["trials"].items()}
ec = ld([R / "snv_p169" / f for f in ("ff432_ra.json", "ff432_rb.json", "ff432_rc.json")] + [O / "ff432_xz.json"])
gz = ld([O / f for f in ("gz432_a.json", "gz432_b.json", "gz432_xz.json")])
E = {n: ec[k] for n, k in NM.items() if k in ec}
Z = {n: gz[k] for n, k in NM.items() if k in gz}
ks = sorted(E["P"])
cl = sorted({k[:2] for k in ks})
g = np.random.default_rng(0)
sp = lambda x: x["su"] - x["so"]
tp = lambda x: x["sv"] - x["so"]
gsp = lambda x: x["gsu"] - x["gso"]
gtp = lambda x: x["gsv"] - x["gso"]
def pdiff(D: dict, x: str, y: str, f) -> tuple:
    arr = [[f(D[x][k]) - f(D[y][k]) for k in ks if k[:2] == c] for c in cl]
    m = float(np.mean([z for a in arr for z in a]))
    bs = [np.mean([z for j in g.integers(0, len(arr), len(arr)) for z in arr[j]]) for _ in range(4000)]
    return round(m, 4), round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)
for n in E:
    print(f"sys {n:7s} M_FF {np.mean([E[n][k]['hit'] for k in ks]):.4f} src_FF {np.mean([E[n][k]['src'] for k in ks]):.4f} sp {np.mean([sp(E[n][k]) for k in ks]):+.4f} tp {np.mean([tp(E[n][k]) for k in ks]):+.4f}" + (f" gsp {np.mean([gsp(Z[n][k]) for k in ks]):+.4f} gtp {np.mean([gtp(Z[n][k]) for k in ks]):+.4f}" if n in Z else ""))
for x, y in (("jTf_xz", "jTf_fz"), ("jTf_xz", "P"), ("jTf_xz", "jTf"), ("jTf_fz", "P")):
    if x in E and y in E:
        print(f"ecapa_{x}_minus_{y} sp {pdiff(E, x, y, sp)} tp {pdiff(E, x, y, tp)} src {pdiff(E, x, y, lambda q: q['src'])} M {pdiff(E, x, y, lambda q: q['hit'])}")
    if x in Z and y in Z:
        print(f"gz_{x}_minus_{y} gsp {pdiff(Z, x, y, gsp)} gtp {pdiff(Z, x, y, gtp)}")
pv: dict = {}
for f in ("snv_p161/eval.json", "snv_p165/eval.json", "snv_p168/eval.json", "snv_p169/eval.json", "snv_p170/eval_b.json"):
    if (R / f).exists():
        pv |= json.load(open(R / f))["pair_by_voice"]
ci = lambda dd: [round(float(np.quantile([dd[g.integers(0, len(dd), len(dd))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
for x, y in (("jTf_xz", "P"), ("jTf_xz", "jTf_fz"), ("jTf_xz", "jTf"), ("jf_xz", "jf_fz"), ("jbf_xz", "jbf_fz"), ("jef_xz", "jef_fz")):
    for c in ("cross", "self"):
        if f"{x}|{c}" in pv and f"{y}|{c}" in pv:
            dd = np.array(pv[f"{x}|{c}"]) - np.array(pv[f"{y}|{c}"])
            print(f"pair_{x}_minus_{y}_{c}", round(float(dd.mean()), 4), ci(dd), int((dd < 0).sum()))
if (O / "eval_b.json").exists():
    e = json.load(open(O / "eval_b.json"))
    print("pair", e["ssl12_paired"])
    print("lost", {k: v["fine_lt8"] for k, v in e["lost"].items()}, "fd12", e.get("fd12"))
for t in ("jf", "jbf", "jef"):
    p = R / f"diag_p170_{t}_xz"
    if (p / "last.pt").exists():
        st = torch.load(p / "last.pt", map_location="cpu", weights_only=False)
        ev = json.load(open(p / "train_log.json"))["evals"]
        print("M_norms", t, {k: round(float(st[k]["weight"].norm()), 3) for k in ("Mb", "Me", "Mx0") if k in st}, "val_c_l1", round(ev[-1]["val_c_l1"], 4), "xz c/x", round(ev[-1].get("val_c_xz", float("nan")), 4), round(ev[-1].get("val_x_xz", float("nan")), 4), "zs/zx c", round(ev[-1].get("val_c_zs", float("nan")), 4), round(ev[-1].get("val_c_zx", float("nan")), 4), "floors xz c", round(json.load(open(p / "train_log.json"))["floors"].get("val_c_xz", float("nan")), 4))
PY
uv run --no-sync python ../$O/summary_b.py
echo "=== DONE $(date -u +%T) ==="
