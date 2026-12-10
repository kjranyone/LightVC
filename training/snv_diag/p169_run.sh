#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p169
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
C="--joint --freeze_c --joint_x results/diag_p165f_cpc --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json"
P="ens:snv_p144a_c$G|snv_p144b_c$G|snv_p144e_c$G"
KE="ens:snv_p154a_k$G|snv_p154b_k$G|snv_p154e_k$G"
TT="ens:diag_p161_j$G|diag_p164_jb$G|diag_p167_je$G"
TF="ens:diag_p165_jf$G|diag_p168_jbf$G|diag_p168_jef$G"
TZ="ens:diag_p169_jf_fz$G|diag_p169_jbf_fz$G|diag_p169_jef_fz$G"
echo "=== step a ff432 + train fz $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py copy ceil "$P" "$KE" "$TT" "$TF" "snv_p144a_c$G" "snv_p154a_k$G" "diag_p161_j$G" "diag_p164_jb$G" "diag_p167_je$G" "diag_p165_jf$G" "diag_p168_jbf$G" "diag_p168_jef$G" js=3,4,5,6,7,8 out=$O/ff432_a.json > ../$O/ff432_a.log 2>&1 &
PA=$!
tr() { ( export SNV_ENVC=1 SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; exec uv run --no-sync python train_snv_p16.py --tag "$@" $C ) > ../results/$1.train.log 2>&1; }
tr diag_p169_jf_fz --init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca results/snv_p144/pca_c64_a.npy --cb results/snv_p144/codebook_k128_a.npz &
P1=$!
tr diag_p169_jbf_fz --init results/snv_p144b_c/last.pt --cpc results/snv_p133b_cpc/last.pt --pca results/snv_p144/pca_c64_b.npy --cb results/snv_p144/codebook_k128_b.npz --joint_b results/snv_p144a_c/last.pt &
P2=$!
tr diag_p169_jef_fz --init results/snv_p144e_c/last.pt --cpc results/snv_p133e_cpc/last.pt --pca results/snv_p144/pca_c64_e.npy --cb results/snv_p144/codebook_k128_e.npz --joint_b results/snv_p144a_c/last.pt --joint_e results/snv_p144b_c/last.pt --no_rend &
P3=$!
wait $P1; R1=$?
wait $P2; R2=$?
wait $P3; R3=$?
for t in jf jbf jef; do grep "^eval" ../results/diag_p169_${t}_fz.train.log | tail -1 | cut -c1-300; done
[ $R1 -eq 0 ] && [ $R2 -eq 0 ] && [ $R3 -eq 0 ] || { echo "学習が失敗 $R1 $R2 $R3"; tail -3 ../results/diag_p169_*_fz.train.log; exit 14; }
echo "=== step b ff432 jTf_fz $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "$TZ" js=3,4,5,6,7,8 out=$O/ff432_b.json > ../$O/ff432_b.log 2>&1 || echo "ff jTf_fz が失敗"
echo "=== step b eval $(date -u +%T) ==="
env $EV P161_SYS=jf_fz,jbf_fz,jef_fz,jTf_fz P161_PAIRS=jTf_fz:jf_fz P161_OUT=$O/eval.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval.log 2>&1 || { echo "評価が失敗"; tail -5 ../$O/eval.log; exit 16; }
echo "=== wait step a $(date -u +%T) ==="
wait $PA || echo "step a の ff が失敗"
cat > ../$O/summary.py <<'PY'
import json
from pathlib import Path
import numpy as np
import torch
R = Path("../results")
O = R / "snv_p169"
G = "+mask:snv_p126_gate_i80+fb:anch"
ens = lambda ts: "ens:" + "|".join(f"{t}{G}" for t in ts)
NM = {"P": ens(["snv_p144a_c", "snv_p144b_c", "snv_p144e_c"]), "kE": ens(["snv_p154a_k", "snv_p154b_k", "snv_p154e_k"]), "jT": ens(["diag_p161_j", "diag_p164_jb", "diag_p167_je"]),
      "jTf": ens(["diag_p165_jf", "diag_p168_jbf", "diag_p168_jef"]), "jTf_fz": ens([f"diag_p169_{t}_fz" for t in ("jf", "jbf", "jef")]),
      "Pa": "snv_p144a_c" + G, "ka": "snv_p154a_k" + G, "j": "diag_p161_j" + G, "jb": "diag_p164_jb" + G, "je": "diag_p167_je" + G, "jf": "diag_p165_jf" + G, "jbf": "diag_p168_jbf" + G, "jef": "diag_p168_jef" + G, "copy": "copy", "ceil": "ceil"}
tr: dict = {}
for f in ("ff432_a.json", "ff432_b.json"):
    if (O / f).exists():
        for k, t in json.load(open(O / f))["trials"].items():
            tr[k] = {(x["u"], x["v"], x["j"]): x for x in t}
S = {n: tr[k] for n, k in NM.items() if k in tr}
old = {(x["u"], x["v"], x["j"]): x["src"] for f in ("snv_p144/ff216a_K64.json", "snv_p144/ff216b_K64.json") for x in list(json.load(open(R / f))["trials"].values())[0]}
print("validity P top-1 same as P144:", all(S["P"][k]["src"] == v for k, v in old.items()), len(old), len(S["P"]))
ks = sorted(S["P"])
cl = sorted({k[:2] for k in ks})
g = np.random.default_rng(0)
f_sp = lambda x: x["su"] - x["so"]
f_tp = lambda x: x["sv"] - x["so"]
for n, t in S.items():
    print(f"sys {n:7s} M_FF {np.mean([t[k]['hit'] for k in ks]):.4f} src_FF {np.mean([t[k]['src'] for k in ks]):.4f} sp {np.mean([f_sp(t[k]) for k in ks]):+.4f} tp {np.mean([f_tp(t[k]) for k in ks]):+.4f}")
def pdiff(x: str, y: str, f) -> tuple:
    by = {c: [f(S[x][k]) - f(S[y][k]) for k in ks if k[:2] == c] for c in cl}
    arr = [by[c] for c in cl]
    m = float(np.mean([z for a in arr for z in a]))
    bs = [np.mean([z for j in g.integers(0, len(arr), len(arr)) for z in arr[j]]) for _ in range(4000)]
    return round(m, 4), round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)
for x, y in (("kE", "P"), ("jT", "kE"), ("jTf", "jT"), ("jTf", "kE"), ("jTf", "P"), ("jTf_fz", "P"), ("jTf_fz", "jTf"), ("jTf_fz", "kE"), ("ka", "Pa"), ("j", "ka"), ("jf", "j"), ("jT", "P"), ("copy", "P"), ("ceil", "P")):
    if x in S and y in S:
        print(f"d_{x}_minus_{y} sp {pdiff(x, y, f_sp)} tp {pdiff(x, y, f_tp)} src {pdiff(x, y, lambda q: q['src'])} M {pdiff(x, y, lambda q: q['hit'])}")
pv: dict = {}
for f in ("snv_p161/eval.json", "snv_p163/eval.json", "snv_p164/eval.json", "snv_p165/eval.json", "snv_p166/eval.json", "snv_p166/eval_f.json", "snv_p167/eval.json", "snv_p168/eval.json", "snv_p169/eval.json"):
    if (R / f).exists():
        pv |= json.load(open(R / f))["pair_by_voice"]
ci = lambda dd: [round(float(np.quantile([dd[g.integers(0, len(dd), len(dd))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
for x, y in (("jTf_fz", "P"), ("jTf_fz", "jTf"), ("jTf_fz", "kE"), ("jTf_fz", "jT"), ("jf_fz", "jf"), ("jbf_fz", "jbf"), ("jef_fz", "jef"), ("jTf", "P")):
    for c in ("cross", "self"):
        if f"{x}|{c}" in pv and f"{y}|{c}" in pv:
            dd = np.array(pv[f"{x}|{c}"]) - np.array(pv[f"{y}|{c}"])
            print(f"pair_{x}_minus_{y}_{c}", round(float(dd.mean()), 4), ci(dd), int((dd < 0).sum()))
print("frontier (pair cross − P, sp − P):")
for n in S:
    if f"{n}|cross" in pv and n != "P":
        print(f"  {n:7s} {np.mean(pv[f'{n}|cross']) - np.mean(pv['P|cross']):+.4f} {np.mean([f_sp(S[n][k]) - f_sp(S['P'][k]) for k in ks]):+.4f}")
if (O / "eval.json").exists():
    e = json.load(open(O / "eval.json"))
    print("pair", e["ssl12_paired"])
    print("lost", {k: v["fine_lt8"] for k, v in e["lost"].items()}, "fd12", e.get("fd12"))
    print("amount", {k: (v["mid_fast"], v["hi_fast"]) for k, v in e["amount_vs_teacher"].items()})
for t in ("jf", "jbf", "jef"):
    p = R / f"diag_p169_{t}_fz"
    if (p / "last.pt").exists():
        st = torch.load(p / "last.pt", map_location="cpu", weights_only=False)
        print("M_norms", t, {k: round(float(st[k]["weight"].norm()), 3) for k in ("Mb", "Me", "Mx0") if k in st}, "val_c_l1", json.load(open(p / "train_log.json"))["evals"][-1]["val_c_l1"])
PY
uv run --no-sync python ../$O/summary.py
echo "=== DONE $(date -u +%T) ==="
