#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p165
D=results/diag_p165f_cpc
export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
echo "=== cpc $(date -u +%T) ==="
SNV_FEAT=data/snv_p_feat_v5 SNV_XFEAT=data/snv_p_feat_x16_v5 uv run --no-sync python train_snv_p2_cpc.py --tag diag_p165f_cpc --aug --xview --bins --steps 30000 --seed 2 --prereg $O/prereg.yaml > ../results/diag_p165f_cpc.train.log 2>&1 || { echo "CPC が失敗"; tail -5 ../results/diag_p165f_cpc.train.log; exit 11; }
grep "^step 30000" ../results/diag_p165f_cpc.train.log | cut -c1-400
echo "=== pca $(date -u +%T) ==="
SNV_FEAT=data/snv_p_feat_v5 uv run --no-sync python snv_diag/p8b_pca.py cpc=$D/last.pt out=$D/pca_c.npy > ../$O/pca.log 2>&1 || { echo "PCA が失敗"; tail -5 ../$O/pca.log; exit 12; }
uv run --no-sync python -c "import numpy as np; p = np.load('../$D/pca_c.npy'); np.save('../$D/pca_c64.npy', np.ascontiguousarray(p[:, :64])); print('pca', p.shape, '->', p[:, :64].shape)"
SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=1 uv run --no-sync python snv_cmn.py fit K=128 lags=0 shrink=0.6 cpc=$D/last.pt pca=$D/pca_c64.npy out=$D/codebook_k128.npz > ../$O/cb.log 2>&1 || { echo "符号帳が失敗"; tail -5 ../$O/cb.log; exit 13; }
tail -1 ../$O/cb.log
echo "=== train jf $(date -u +%T) ==="
( export SNV_ENVC=1 SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  exec uv run --no-sync python train_snv_p16.py --tag diag_p165_jf --joint --joint_x $D --init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca results/snv_p144/pca_c64_a.npy --cb results/snv_p144/codebook_k128_a.npz --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json
) > ../results/diag_p165_jf.train.log 2>&1 || { echo "学習が失敗"; tail -5 ../results/diag_p165_jf.train.log; exit 14; }
grep "^eval" ../results/diag_p165_jf.train.log | tail -1 | cut -c1-300
echo "=== ff216 jf $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "diag_p165_jf+mask:snv_p126_gate_i80+fb:anch" js=3,4,5 out=$O/ff216_jf.json > ../$O/ff216_jf.log 2>&1 || { echo "ff216 jf が失敗"; tail -5 ../$O/ff216_jf.log; exit 15; }
echo "=== eval $(date -u +%T) ==="
env $EV P161_SYS=jf,jfnx P161_PAIRS=jfnx:jf P161_OUT=$O/eval.json uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval.log 2>&1 || { echo "評価が失敗"; tail -5 ../$O/eval.log; exit 16; }
uv run --no-sync python - <<'PY'
import json
import numpy as np
import torch
O = "../results/snv_p165"
print("ff216 jf", list(json.load(open(f"{O}/ff216_jf.json"))["systems"].values())[0])
e = json.load(open(f"{O}/eval.json"))
p = json.load(open("../results/snv_p161/eval.json"))
pv = p["pair_by_voice"] | json.load(open("../results/snv_p163/eval.json"))["pair_by_voice"]
g = np.random.default_rng(0)
ci = lambda dd: [round(float(np.quantile([dd[g.integers(0, len(dd), len(dd))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
for x, y, src in (("jf", "j4", pv), ("jf", "kE", pv), ("jf", "j", pv), ("jfnx", "j", pv), ("jfnx", "j4nx", pv), ("jf", "ka", pv)):
    for c in ("self", "cross"):
        dd = np.array(e["pair_by_voice"][f"{x}|{c}"]) - np.array(src[f"{y}|{c}"])
        print(f"pair_{x}_minus_{y}_{c}", round(float(dd.mean()), 4), ci(dd), int((dd < 0).sum()))
print("pair", e["ssl12_paired"])
for k, v in e.items():
    if (k.startswith("pair_") and k != "pair_by_voice") or k.startswith("fine_"):
        print(k, v)
print("lost", {k: v["fine_lt8"] for k, v in e["lost"].items()}, "p161", {k: v["fine_lt8"] for k, v in p["lost"].items() if "cross" in k})
print("fd12", e.get("fd12"), "p161", p.get("fd12"))
print("amount", {k: (v["mid_fast"], v["hi_fast"]) for k, v in e["amount_vs_teacher"].items()})
st = torch.load("../results/diag_p165_jf/last.pt", map_location="cpu", weights_only=False)
print("M_norms", {k: round(float(st[k]["weight"].norm()), 3) for k in ("Mb", "Me", "Mx0")})
L = {t: json.load(open(f"../results/{t}/train_log.json"))["evals"][-1]["val_c_l1"] for t in ("diag_p161_j", "diag_p163_j4", "diag_p165_jf")}
print("val_c_l1", L)
PY
echo "=== DONE $(date -u +%T) ==="
