#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p161
G=+mask:snv_p126_gate_i80+fb:anch
EV="SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
KE="ens:snv_p154a_k$G|snv_p154b_k$G|snv_p154e_k$G"
echo "=== ff216 kE $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "$KE" js=3,4,5 out=$O/ff216_kE.json > ../$O/ff216_kE.log 2>&1 &
FK=$!
echo "=== train $(date -u +%T) ==="
( export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none SNV_ENVC=1 SNV_FEAT=data/snv_p_feat_v5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  exec uv run --no-sync python train_snv_p16.py --tag diag_p161_j --joint --init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca results/snv_p144/pca_c64_a.npy --cb results/snv_p144/codebook_k128_a.npz --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir data/snv_p_feat_x16_v5 --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json
) > ../results/diag_p161_j.train.log 2>&1 || { echo "学習が失敗"; tail -5 ../results/diag_p161_j.train.log; exit 1; }
grep "^eval" ../results/diag_p161_j.train.log | tail -1 | cut -c1-300
echo "=== ff216 j $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p3_ff_probe.py "diag_p161_j$G" js=3,4,5 out=$O/ff216_j.json > ../$O/ff216_j.log 2>&1 || { echo "ff216 j が失敗"; tail -5 ../$O/ff216_j.log; exit 1; }
wait $FK || { echo "ff216 kE が失敗"; tail -5 ../$O/ff216_kE.log; exit 1; }
echo "=== eval $(date -u +%T) ==="
env $EV uv run --no-sync python snv_diag/p161_eval.py > ../$O/eval.log 2>&1 || { echo "評価が失敗"; tail -5 ../$O/eval.log; exit 1; }
python3 - <<'PY'
import json
O = "../results/snv_p161"
for k in ("kE", "j"):
    d = json.load(open(f"{O}/ff216_{k}.json"))
    print("ff216", k, list(d["systems"].values())[0])
e = json.load(open(f"{O}/eval.json"))
print("pair", e["ssl12_paired"])
for k, v in e.items():
    if k.startswith("pair_") and k != "pair_by_voice" or k.startswith("fine_"):
        print(k, v)
print("lost", {k: v["fine_lt8"] for k, v in e["lost"].items()})
print("fd12", e.get("fd12"), "amount", e.get("amount_vs_teacher", {}).get("j"))
PY
echo "=== DONE $(date -u +%T) ==="
