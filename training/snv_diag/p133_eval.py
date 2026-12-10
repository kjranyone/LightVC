"""段 P133 step b の関門: 段 P120 の正解つきの対と probe4 を、前段 v5 の候補(snv_p133{a,b,e}_c)で測る。製品の値は results/snv_p126/eval_probes.json。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p133_eval.py
"""
from __future__ import annotations

import os

os.environ.setdefault("SNV_WIN_CAP_MS", "7.5")
os.environ.setdefault("SNV_W_YIN", "600")
os.environ.setdefault("SNV_TAU_UV", "500")
os.environ.setdefault("SNV_ENVC", "1")
os.environ.setdefault("SNV_ESM", "1")
os.environ.setdefault("SNV_WF16", "1")
os.environ.setdefault("SNV_KV16", "1")
os.environ.setdefault("SNV_FEAT", "data/snv_p_feat_v5")
os.environ.setdefault("SNV_F0V5", "results/snv_p132_t3/last.pt")
os.environ.setdefault("SNV_GATE_IF0", "none")

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as E5

ROOT = E5.ROOT
CIRC = os.environ.get("P133_CIRC", "p133")
SFX = "" if CIRC == "p133" else "_x"
SYS = os.environ.get("P133_SYS") or "ens:" + "|".join(f"snv_{CIRC}{q}_c+mask:snv_p126_gate_i80+fb:anch" for q in os.environ.get("P133_MEMBERS", "abe"))


def main() -> None:
    out_dir = ROOT / os.environ.get("P133_ODIR", "results/snv_p133")
    rck = "results/snv_p123_s/snap/ema_20k.pt"
    res: dict = {"p120": {}, "probe4": {}}
    pr = json.loads((ROOT / "results/snv_p126/eval_probes.json").read_text())
    res["p120"]["P126"] = pr["p120"]["P126_inst_anch"]
    res["probe4"]["P126"] = pr["probe4"]["P126_inst_anch"]
    r = E5.run_p120_arm("P133", rck, SYS)
    res["p120"]["P133"] = r
    print("P120 P133 PESQ", {k: r["pesq"][k]["mean"] for k in r["pesq"]}, "d2_ratio_max", r["d2_sm_ratio_max"], flush=True)
    print("P120 P126 PESQ", {k: res["p120"]["P126"]["pesq"][k]["mean"] for k in res["p120"]["P126"]["pesq"]}, "d2_ratio_max", res["p120"]["P126"]["d2_sm_ratio_max"], flush=True)
    p = E5.run_probe4_arm("P133", rck, SYS, out_dir / ("probe" + SFX))
    res["probe4"]["P133"] = p
    print("PROBE4 P133", json.dumps(p, ensure_ascii=False), flush=True)
    print("PROBE4 P126", json.dumps(res["probe4"]["P126"], ensure_ascii=False), flush=True)
    (out_dir / f"eval_probes{SFX}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
