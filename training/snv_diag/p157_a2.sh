#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/snv_p157
D=results/snv_p144
until grep -q "=== convert" ../$O/run.log 2>/dev/null; do
  grep -q "が失敗" ../$O/run.log 2>/dev/null && { echo "step a が失敗したので step a2 を走らせない"; exit 1; }
  sleep 60
done
echo "=== a2 train $(date -u +%T) ==="
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
run() {
  T=$1; EX=$2
  (
    export SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none
    SNV_FEAT=data/snv_p_feat_v5 exec uv run --no-sync python train_snv_p16.py --tag $T --init results/snv_p144a_c/last.pt --cpc results/snv_p133a_cpc/last.pt --pca $D/pca_c64_a.npy --cb $D/codebook_k128_a.npz --circ x --lags 0 --shrink 0.6 --steps 4000 --seed 0 --p_x 0 --xdir data/snv_p_feat_x16_v5 --sdir data/snv_p_feat_ch16_v5 --p_s 0.5 --train_cpc --lr_cpc 1e-4 --anchor 0 --ct 1.0 --w_self 0 --no_rend $EX --prereg $O/prereg.yaml --ship results/snv_p133/ship/ship.json
  ) > ../results/$T.train.log 2>&1 || { echo "$T が失敗"; tail -5 ../results/$T.train.log; return 1; }
}
run diag_p157_rb "--bins --lr_b 1e-5" & A=$!
run diag_p157_r0 "" & B=$!
wait $A; wait $B
python3 - <<'EOF'
import json
r = {}
for t in ("diag_p157_rb", "diag_p157_r0"):
    ev = [json.loads(l[5:]) for l in open(f"../results/{t}.train.log") if l.startswith("eval ")]
    fl = [json.loads(l[7:]) for l in open(f"../results/{t}.train.log") if l.startswith("floors ")][0]
    r[t] = ev[-1]
    print(t, "step", ev[-1]["step"], {k: (round(fl[k], 4), round(ev[-1][k], 4)) for k in ("val_s_ct", "val_c_ct", "val_s_l1", "val_c_l1", "val_x_l1")})
R = r["diag_p157_rb"]["val_s_ct"] / r["diag_p157_r0"]["val_s_ct"]
print("R = rb / r0 =", round(R, 3), "→", "I_bins" if R <= 0.70 else "I_none" if R >= 0.90 else "I_part")
EOF
echo "=== a2 DONE $(date -u +%T) ==="
