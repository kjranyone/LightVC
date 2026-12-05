"""段 P134 step b(diag): 描画器の界面の周期性の条件(4 帯)を一律に g 倍にした教師の読みの写しを、検証の女声 30 声で、周期性の過剰(ケプストラムの山の高さ)・WavLM の対の隔たり・PESQ で元の音と比べる。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p134_per.py
"""
from __future__ import annotations

import os

os.environ.setdefault("SNV_WIN_CAP_MS", "7.5")
os.environ.setdefault("SNV_W_YIN", "600")
os.environ.setdefault("SNV_TAU_UV", "500")
os.environ.setdefault("SNV_ENVC", "1")
os.environ.setdefault("SNV_ESM", "1")
os.environ.setdefault("SNV_FEAT", "data/snv_p_feat_v4")
os.environ.setdefault("SNV_RCK", "results/snv_p123_s/snap/ema_20k.pt")
os.environ["SNV_F0V4"] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pyworld
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import p134_rule as R
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
GRID = (1.0, 0.85, 0.7, 0.55, 0.4)
CB = (("full", (0, 12000)), ("0_4k", (0, 4000)), ("4_12k", (4000, 12000)))


@torch.no_grad()
def main() -> None:
    gen = EV.load_gen()
    d480 = getattr(gen, "delay", 240) == 480
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    rows: dict = {}
    for v in voices:
        xn = R.load("N", v)
        fn, _ = pyworld.harvest(xn.astype(np.float64), R.SR, f0_floor=70.0, f0_ceil=600.0, frame_period=5.0)
        cn = {b: R.cpp(xn, lo, hi, fn)[0] for b, (lo, hi) in CB}
        hn = ssl(xn)
        sn = R.env_stats(xn)
        d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        f0, per = d["f0"].astype(np.float32), d["per"]
        if d480:
            f0, per = np.concatenate([f0[:1], f0[:-1]]), np.concatenate([per[:, :1], per[:, :-1]], 1)
        ym = torch.from_numpy(np.ascontiguousarray(T.to_y(d["env"], per, f0)[:29]))[None].to(EV.DEV).float()
        vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
        lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
        r: dict = {"per_mean": [float(q) for q in ym[0, 25:29][:, f0[: ym.shape[-1]] > 0].mean(1).cpu().numpy()]}
        for g in GRID:
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], (g * ym[:, 25:29]).clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), xn, f0), np.float32)
            x = R.lag_align(w, xn)
            h = ssl(x)
            e: dict = {"cpp": {b: R.cpp(x, lo, hi)[0] - cn[b] for b, (lo, hi) in CB}, "pesq": float(PE.wb_pesq_opt(xn, w)), "ssl": {}}
            for l in (12, 24):
                n = min(len(h[l]), len(hn[l]))
                p, q = h[l][:n], hn[l][:n]
                e["ssl"][str(l)] = float(1.0 - ((p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-9)).mean())
            s = R.env_stats(x)
            m8 = R._FC < 8000
            e["env_std_diff_db"] = [float((s["std"] - sn["std"])[m8].mean()), float((s["std"] - sn["std"])[~m8].mean())]
            e["mrstft"] = R.mrstft(x, xn[: len(x)])
            r[str(g)] = e
        rows[v] = r
        print(v, json.dumps({g: [round(r[str(g)]["cpp"]["0_4k"], 2), round(r[str(g)]["pesq"], 2)] for g in GRID}), flush=True)
    summ: dict = {}
    col = lambda g, f: np.array([f(rows[v][str(g)]) for v in voices])
    for g in GRID:
        e = {f"cpp_{b}": [round(float(col(g, lambda q: q["cpp"][b]).mean()), 3), R.boot(col(g, lambda q: q["cpp"][b]))] for b, _ in CB}
        e["pesq"] = round(float(col(g, lambda q: q["pesq"]).mean()), 3)
        for l in ("12", "24"):
            e[f"ssl{l}"] = round(float(col(g, lambda q: q["ssl"][l]).mean()), 4)
            e[f"ssl{l}_minus_g1_ci"] = R.boot(col(g, lambda q: q["ssl"][l]) - col(1.0, lambda q: q["ssl"][l]))
        e["env_std_diff_db"] = [round(float(col(g, lambda q: q["env_std_diff_db"][i]).mean()), 3) for i in (0, 1)]
        e["mrstft"] = {b: round(float(col(g, lambda q: q["mrstft"][b]).mean()), 3) for b in R.BANDS}
        summ[str(g)] = e
        print("SUMMARY", g, json.dumps(e), flush=True)
    (ROOT / "results/snv_p134/per.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
