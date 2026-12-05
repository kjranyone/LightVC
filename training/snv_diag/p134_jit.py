"""段 P134 step c(diag): (c1) 周期の揺れ・振幅の揺れ・倍音対雑音比を、step a の材料の腕で測る。(c2) 教師の読みの写しの励起に渡す高さにフレームごとの揺れ σ を掛けたときの、周期性の過剰・揺れ・PESQ・WavLM の対の隔たり。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p134_jit.py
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
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import p134_rule as R
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
SR, H = R.SR, R.H
SIG = (0.0, 0.005, 0.01, 0.02, 0.04)
ARMS = ("N", "N2", "T", "F", "K", "K129", "K133")


def islands(v: np.ndarray, nmin: int) -> list[tuple[int, int]]:
    out, t = [], 0
    while t < len(v):
        if v[t]:
            a = t
            while t < len(v) and v[t]:
                t += 1
            if t - a >= nmin:
                out.append((a, t))
        else:
            t += 1
    return out


def vq(x: np.ndarray) -> dict:
    f0, _ = pyworld.harvest(x.astype(np.float64), SR, f0_floor=70.0, f0_ceil=600.0, frame_period=5.0)
    xl = sosfiltfilt(butter(4, 4000.0 / (SR / 2), output="sos"), x.astype(np.float64))
    dT, sT, dA, sA, hn = [], [], [], [], []
    for a, b in islands(f0 > 0, 20):
        f = f0[a:b]
        if f.max() / f.min() > 1.35:
            continue
        s0, s1 = a * H, min(len(x), b * H)
        fm = float(np.median(f))
        seg = sosfiltfilt(butter(2, [0.7 * fm / (SR / 2), 1.4 * fm / (SR / 2)], "bandpass", output="sos"), x[s0:s1].astype(np.float64))
        z = np.flatnonzero((seg[:-1] < 0) & (seg[1:] >= 0))
        if len(z) < 6:
            continue
        zc = z + (-seg[z]) / (seg[z + 1] - seg[z])
        per = np.diff(zc)
        exp = SR / np.interp((zc[:-1] + zc[1:]) / 2 / H, np.arange(len(f)), f)
        ok = np.abs(per / exp - 1.0) < 0.2
        amp = np.array([np.ptp(xl[s0 + int(zc[i]): s0 + int(zc[i + 1]) + 1]) for i in range(len(per))])
        pair = ok[:-1] & ok[1:]
        if pair.sum() < 4:
            continue
        dT.append(np.abs(np.diff(per))[pair])
        sT.append(per[ok])
        dA.append(np.abs(np.diff(amp))[pair])
        sA.append(amp[ok])
        for i in np.flatnonzero(ok)[::2]:
            p = int(round(per[i]))
            c = s0 + int(zc[i])
            w0, w1 = c - p, c + 2 * p
            if w0 < 0 or w1 + int(1.1 * p) + 1 >= len(xl):
                continue
            u = xl[w0:w1]
            best = 0.0
            for l in range(int(0.9 * p), int(1.1 * p) + 1):
                w = xl[w0 + l: w1 + l]
                best = max(best, float((u * w).sum() / (np.sqrt((u * u).sum() * (w * w).sum()) + 1e-12)))
            r = min(max(best, 0.01), 0.999)
            hn.append(10.0 * np.log10(r / (1.0 - r)))
    if not dT:
        return {"jitter": 0.0, "shimmer": 0.0, "hnr": 0.0, "cycles": 0}
    return {"jitter": float(np.concatenate(dT).mean() / np.concatenate(sT).mean()), "shimmer": float(np.concatenate(dA).mean() / np.concatenate(sA).mean()), "hnr": float(np.mean(hn)), "cycles": int(len(np.concatenate(sT)))}


@torch.no_grad()
def main() -> None:
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    t = np.arange(SR * 2) / SR
    g = np.random.default_rng(0)
    ph = 2 * np.pi * np.cumsum(220.0 * (1 + 0.01 * np.repeat(g.standard_normal(len(t) // 218 + 1), 218)[: len(t)])) / SR
    for nm, p in (("saw", 2 * np.pi * 220 * t), ("saw_jit1pct", ph)):
        print("unit", nm, json.dumps(vq(sum(np.sin(k * p) / k for k in range(1, 40)).astype(np.float32) * 0.1)), flush=True)
    rows: dict = {v: {a: vq(R.load(a, v)) for a in ARMS} for v in voices}
    out: dict = {"c1": {}, "c2": {}}
    for q in ("jitter", "shimmer", "hnr"):
        e = {a: round(float(np.mean([rows[v][a][q] for v in voices])), 5) for a in ARMS}
        for a in ("N2", "T", "F", "K", "K129", "K133"):
            d = np.array([rows[v]["N"][q] / max(rows[v][a][q], 1e-9) if q != "hnr" else rows[v]["N"][q] - rows[v][a][q] for v in voices])
            e[f"N_vs_{a}"] = [round(float(d.mean()), 3), R.boot(d)]
        out["c1"][q] = e
        print("C1", q, json.dumps(e), flush=True)
    gen = EV.load_gen()
    d480 = getattr(gen, "delay", 240) == 480
    ssl = R.Ssl()
    acc: dict = {s: [] for s in SIG}
    for v in voices:
        xn = R.load("N", v)
        fn, _ = pyworld.harvest(xn.astype(np.float64), SR, f0_floor=70.0, f0_ceil=600.0, frame_period=5.0)
        cn = R.cpp(xn, 0, 4000, fn)[0]
        hn = ssl(xn)[12]
        d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        f0, per = d["f0"].astype(np.float32), d["per"]
        if d480:
            f0, per = np.concatenate([f0[:1], f0[:-1]]), np.concatenate([per[:, :1], per[:, :-1]], 1)
        ym = torch.from_numpy(np.ascontiguousarray(T.to_y(d["env"], per, f0)[:29]))[None].to(EV.DEV).float()
        vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
        lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
        cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
        xi = np.random.default_rng(abs(hash(v)) % (2 ** 31)).standard_normal(len(f0)).astype(np.float32)
        for s in SIG:
            fj = (f0 * (1.0 + s * xi)).astype(np.float32)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(fj))[None].to(EV.DEV), xn, f0), np.float32)
            x = R.lag_align(w, xn)
            h = ssl(x)[12]
            n = min(len(h), len(hn))
            q = vq(x)
            acc[s].append({"cpp": R.cpp(x, 0, 4000)[0] - cn, "pesq": float(PE.wb_pesq_opt(xn, w)), "ssl12": float(1.0 - ((h[:n] * hn[:n]).sum(1) / (np.linalg.norm(h[:n], axis=1) * np.linalg.norm(hn[:n], axis=1) + 1e-9)).mean()), "jitter": q["jitter"], "shimmer": q["shimmer"], "hnr": q["hnr"]})
        print(v, json.dumps({s: [round(acc[s][-1]["cpp"], 2), round(acc[s][-1]["pesq"], 2), round(acc[s][-1]["jitter"], 4)] for s in SIG}), flush=True)
    for s in SIG:
        col = lambda k: np.array([r[k] for r in acc[s]])
        e = {k: round(float(col(k).mean()), 5) for k in ("cpp", "pesq", "ssl12", "jitter", "shimmer", "hnr")}
        e["cpp_ci"] = R.boot(col("cpp"))
        e["ssl12_minus_s0_ci"] = R.boot(col("ssl12") - np.array([r["ssl12"] for r in acc[0.0]]))
        out["c2"][str(s)] = e
        print("C2", s, json.dumps(e), flush=True)
    (ROOT / "results/snv_p134/jit.json").write_text(json.dumps({"summary": out, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
