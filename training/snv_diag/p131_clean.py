"""段 P131(results/snv_p131/prereg.yaml): 門の掛かり方の変種を、澄んだ本物の男声 16 人の特徴で門なしと比べる。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p131_clean.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

import p130_where as W

EV, P, DEV = W.EV, W.P, W.DEV
FR = EV.SR / P.H
ARMS = {"V0": {}, "V1_keep": {"SNV_GATE_IF0": "keep"}, "V2_thr95": {"SNV_GATE_ITHR": "0.95"}, "V3_keep_thr95": {"SNV_GATE_IF0": "keep", "SNV_GATE_ITHR": "0.95"}, "V4_keep_soft": {"SNV_GATE_IF0": "keep", "SNV_GATE_ISOFT": "0.8,1.0"}, "V5_op_only": {}}
KEYS = ("SNV_GATE_IF0", "SNV_GATE_ITHR", "SNV_GATE_ISOFT")


@torch.no_grad()
def main() -> None:
    E = EV.Ens(W.SYS, EV.load_gen())
    MK, M = E.parts[0].SEP, E.parts[0].sep
    thr = M.thr
    acc = {a: {"flips": 0, "c0": 0, "mon": 0} for a in ARMS}
    sec = 0.0
    for name, u, _enr in W.sources():
        x = np.asarray(u["wav"], np.float32)
        M.thr = 2.0
        u0 = MK.features(M, x, DEV)
        M.thr = thr
        sec += len(u0["f0"]) / FR
        for a, env in ARMS.items():
            for k in KEYS:
                os.environ.pop(k, None)
            os.environ.update(env)
            M.inst_mask = a != "V5_op_only"
            ug = MK.features(M, x, DEV)
            M.inst_mask = True
            acc[a]["flips"] += int(((ug["f0"] > 0) != (u0["f0"] > 0)).sum())
            acc[a]["c0"] += int((np.abs(ug["y"][0] - u0["y"][0]) * 10.0 >= 3.0).sum())
            acc[a]["mon"] += int((np.abs(ug["y"] - u0["y"]).max(0) > 0).sum())
        for k in KEYS:
            os.environ.pop(k, None)
        print(name, flush=True)
    out = {a: {"flips_per_s": r["flips"] / sec, "c0_touch_per_s": r["c0"] / sec, "changed_frames": r["mon"] / (sec * FR)} for a, r in acc.items()}
    for a, r in out.items():
        r["flips_ratio"] = r["flips_per_s"] / max(1e-9, out["V0"]["flips_per_s"])
        r["c0_ratio"] = r["c0_touch_per_s"] / max(1e-9, out["V0"]["c0_touch_per_s"])
        r["clean_line"] = bool(r["flips_ratio"] <= 0.25 and r["c0_ratio"] <= 0.5)
        print(a, json.dumps(r, ensure_ascii=False), flush=True)
    (EV.ROOT / "results/snv_p131/clean.json").write_text(json.dumps({"sec": sec, "arms": out}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
