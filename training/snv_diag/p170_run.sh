#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p170
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
G="+mask:snv_p126_gate_i80+fb:anch"
P="ens:snv_p144a_c$G|snv_p144b_c$G|snv_p144e_c$G"
KE="ens:snv_p154a_k$G|snv_p154b_k$G|snv_p154e_k$G"
TT="ens:diag_p161_j$G|diag_p164_jb$G|diag_p167_je$G"
TF="ens:diag_p165_jf$G|diag_p168_jbf$G|diag_p168_jef$G"
TZ="ens:diag_p169_jf_fz$G|diag_p169_jbf_fz$G|diag_p169_jef_fz$G"
echo "=== step a gz432 $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p170_gz_probe.py copy ceil "$P" "$KE" js=3,4,5,6,7,8 out=$O/gz432_a.json > ../$O/gz432_a.log 2>&1 &
A=$!
env $EV uv run --no-sync python snv_diag/p170_gz_probe.py "$TT" "$TF" "$TZ" js=3,4,5,6,7,8 out=$O/gz432_b.json > ../$O/gz432_b.log 2>&1 &
B=$!
wait $A; RA=$?; wait $B; RB=$?
[ $RA -eq 0 ] && [ $RB -eq 0 ] || { echo "探りが失敗 $RA $RB"; tail -5 ../$O/gz432_*.log; exit 14; }
cat > ../$O/summary.py <<'PY'
import json
from pathlib import Path
import numpy as np
R = Path("../results")
O = R / "snv_p170"
G = "+mask:snv_p126_gate_i80+fb:anch"
ens = lambda ts: "ens:" + "|".join(f"{t}{G}" for t in ts)
NM = {"P": ens(["snv_p144a_c", "snv_p144b_c", "snv_p144e_c"]), "kE": ens(["snv_p154a_k", "snv_p154b_k", "snv_p154e_k"]), "jT": ens(["diag_p161_j", "diag_p164_jb", "diag_p167_je"]),
      "jTf": ens(["diag_p165_jf", "diag_p168_jbf", "diag_p168_jef"]), "jTf_fz": ens([f"diag_p169_{t}_fz" for t in ("jf", "jbf", "jef")]), "copy": "copy", "ceil": "ceil"}
tr = {k: {(x["u"], x["v"], x["j"]): x for x in t} for f in ("gz432_a.json", "gz432_b.json") for k, t in json.load(open(O / f))["trials"].items()}
ec = {k: {(x["u"], x["v"], x["j"]): x for x in t} for f in ("ff432_ra.json", "ff432_rb.json", "ff432_rc.json") for k, t in json.load(open(R / "snv_p169" / f))["trials"].items()}
S = {n: tr[k] for n, k in NM.items() if k in tr}
E = {n: ec[k] for n, k in NM.items() if k in ec}
ks = sorted(S["P"])
cl = sorted({k[:2] for k in ks})
g = np.random.default_rng(0)
gsp = lambda x: x["gsu"] - x["gso"]
gtp = lambda x: x["gsv"] - x["gso"]
esp = lambda x: x["su"] - x["so"]
for n, t in S.items():
    print(f"sys {n:7s} gsp {np.mean([gsp(t[k]) for k in ks]):+.4f} gtp {np.mean([gtp(t[k]) for k in ks]):+.4f} ghit {np.mean([t[k]['ghit'] for k in ks]):.4f} gsrc {np.mean([t[k]['gsrc'] for k in ks]):.4f}")
def pdiff(D: dict, x: str, y: str, f) -> tuple:
    arr = [[f(D[x][k]) - f(D[y][k]) for k in ks if k[:2] == c] for c in cl]
    m = float(np.mean([z for a in arr for z in a]))
    bs = [np.mean([z for j in g.integers(0, len(arr), len(arr)) for z in arr[j]]) for _ in range(4000)]
    return round(m, 4), round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)
D = {}
for x, y in (("copy", "P"), ("ceil", "P"), ("kE", "P"), ("jT", "P"), ("jTf", "P"), ("jTf_fz", "P"), ("jTf", "kE"), ("jTf_fz", "jTf")):
    D[(x, y)] = pdiff(S, x, y, gsp)
    print(f"d_{x}_minus_{y} gsp {D[(x, y)]} gtp {pdiff(S, x, y, gtp)} gsrc {pdiff(S, x, y, lambda q: q['gsrc'])} ghit {pdiff(S, x, y, lambda q: q['ghit'])}")
s_ok = D[("copy", "P")][1] > 0 and D[("ceil", "P")][2] < 0
see = s_ok and D[("jTf", "P")][1] > 0 and D[("jTf_fz", "P")][1] > 0
print("S_ok", s_ok, "branch", "G_see" if see else ("G_blind" if s_ok else "G_broken"))
print("ratio jTf−P / copy−P gsp", round(D[("jTf", "P")][0] / D[("copy", "P")][0], 4), "(ECAPA 0.065)")
for n in ("jTf", "jTf_fz", "kE"):
    a = np.array([gsp(S[n][k]) - gsp(S["P"][k]) for k in ks])
    b = np.array([esp(E[n][k]) - esp(E["P"][k]) for k in ks])
    print(f"corr trial {n}−P gsp vs ECAPA sp", round(float(np.corrcoef(a, b)[0, 1]), 3))
a = np.array([gsp(S["P"][k]) for k in ks])
b = np.array([esp(E["P"][k]) for k in ks])
print("corr trial P gsp vs ECAPA sp (levels)", round(float(np.corrcoef(a, b)[0, 1]), 3))
PY
uv run --no-sync python ../$O/summary.py
echo "=== DONE $(date -u +%T) ==="
