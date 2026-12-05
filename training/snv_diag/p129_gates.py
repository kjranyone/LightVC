"""段 P129 step b の候補(後段の倍率 + 描画器 snv_p128_y)の前の検査: 後段のスイッチ SNV_YGV の一致と、製品の経路の因果の写しの錨(元の声を製品の前段で読み、製品の描画の経路で描く)。
    cd training && SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_FEAT=data/snv_p_feat_v4 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 \
        SNV_F0V4=1 SNV_GUARD=1 uv run --no-sync python snv_diag/p129_gates.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import p128_tex as PT
import p129_detail as PD
import snv_p0_front as P
import snv_p1_eval as EV
import snv_f0v4 as V4
import snv_p125_feat as F125
import train_snv_p1 as T

ROOT = EV.ROOT
GV = "results/snv_p128/gv_gain.npy"


@torch.no_grad()
def main() -> None:
    os.environ["SNV_F0V4"] = "1"
    gain = np.load(ROOT / GV).astype(np.float64)
    rng = np.random.default_rng(0)
    yo = torch.from_numpy(rng.standard_normal((1, 29, 500)).astype(np.float32))
    m = rng.standard_normal(24)
    d = float(np.abs(EV.gv_post(yo, m, gain)[0, 1:25].numpy() - PT.regain(yo[0, 1:25].numpy(), m, gain)).max())
    same = float((EV.gv_post(yo, m, gain)[0, [0, 25, 26, 27, 28]] - yo[0, [0, 25, 26, 27, 28]]).abs().max())
    print("gv_post_vs_regain_maxabs", d, "other_rows", same, flush=True)
    assert d < 1e-5 and same == 0.0
    res: dict = {"gv_post_vs_regain_maxabs": d, "copy": {}}
    for name, ck in PD.RCKS.items():
        os.environ["SNV_RCK"] = ck
        gen = EV.load_gen()
        rows = {}
        for v in ("ef100", "ef032", "ef300"):
            x = PT.lw(ROOT / f"data/snv_e1/{v}/t05.wav")
            x = x[: P.n_frames(len(x)) * P.H]
            fn, fv, _ = V4.f0_dual_track(torch.from_numpy(x))
            f0 = torch.where((fv <= 0) & (fn > 0), fn, fv).numpy().astype(np.float32)
            d = F125.analyze_v4(x)
            f0 = np.concatenate([f0[:1], f0[:-1]])
            per = np.concatenate([d["per"][:, :1], d["per"][:, :-1]], 1)
            ym = torch.from_numpy(T.to_y(d["env"], per, f0)[:29].astype(np.float32))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(f0)[None].to(EV.DEV), None), np.float32)
            rows[v] = PE.wb_pesq_opt(x, w)
        res["copy"][name] = rows | {"anchor_ef100_ef032": round(float(np.mean([rows["ef100"], rows["ef032"]])), 4), "anchor_3voice": round(float(np.mean(list(rows.values()))), 4)}
        print("COPY", name, json.dumps(res["copy"][name]), flush=True)
    (ROOT / "results/snv_p129/gates.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
