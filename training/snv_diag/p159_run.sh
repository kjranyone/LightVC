#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p159
D=results/snv_p144
W=$(cat ../$O/wav.pid)
while kill -0 $W 2>/dev/null; do sleep 60; done
grep -q "^done 10221" ../$O/wav.log || { echo "版の生成が終わっていない"; tail -3 ../$O/wav.log; exit 1; }
echo "=== feat $(date -u +%T) ==="
SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt OMP_NUM_THREADS=1 uv run --no-sync python snv_p125_feat.py only=xw workers=16 > ../$O/feat.log 2>&1 || { echo "特徴が失敗"; tail -5 ../$O/feat.log; exit 1; }
tail -n 2 ../$O/feat.log
N=$(find ../data/snv_p_feat_xw_v5 -name "*.npz" | wc -l)
[ "$N" = 10221 ] || { echo "特徴の数 $N != 10221"; exit 1; }
echo "=== train $(date -u +%T) ==="
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
run() {
  T=$1; X=$2; EX=$3
  (
    export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
    SNV_FEAT=data/snv_p_feat_v5 exec uv run --no-sync python train_snv_p16.py --tag $T --init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca $D/pca_c64_a.npy --cb $D/codebook_k128_a.npz --circ x --lags 0 --shrink 0.6 --steps 8000 --seed 0 --xdir $X $EX --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json
  ) > ../results/$T.train.log 2>&1 || { echo "学習 $T が失敗"; tail -5 ../results/$T.train.log; return 1; }
}
run diag_p159_sn data/snv_p_feat_x16_v5 --side & L1=$!
run diag_p159_sw data/snv_p_feat_xw_v5 --side & L2=$!
run diag_p159_kw data/snv_p_feat_xw_v5 "" & L3=$!
wait $L1 || exit 1
wait $L2 || exit 1
wait $L3 || exit 1
echo "=== ff216 $(date -u +%T) ==="
B=$(cat ../$O/ff_base.pid 2>/dev/null || echo 0)
while kill -0 $B 2>/dev/null; do sleep 30; done
snv_diag/p159_ff.sh sn sw kw || exit 1
echo "=== eval $(date -u +%T) ==="
SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 uv run --no-sync python snv_diag/p159_eval.py > ../$O/eval.log 2>&1 || { echo "評価が失敗"; tail -5 ../$O/eval.log; exit 1; }
python3 - <<'EOF'
import json
O = "../results/snv_p159"
for k in ("a", "kn", "sn", "sw", "kw"):
    d = json.load(open(f"{O}/ff216_{k}.json"))
    print("ff216", k, list(d["systems"].values())[0])
e = json.load(open(f"{O}/eval.json"))
print("pair", e["ssl12_paired"])
for k, v in e.items():
    if k.startswith("pair_") and k != "pair_by_voice" or k.startswith("fine_"):
        print(k, v)
print("fd12", e.get("fd12"))
EOF
echo "=== DONE $(date -u +%T) ==="
