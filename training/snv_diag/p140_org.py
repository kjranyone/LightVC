"""段 P140 step a(diag・学習なし): 合成の検証の声に入力側だけの乱し(倍の周期の成分・周期の揺れ・息の雑音・低い帯の切り落とし)を掛け、追跡器 t5 と製品の読み v4 の高さの跳びが本物の男声の水準まで増える型が在るかを測る。登録は results/snv_p140/prereg.yaml。
    cd training && SNV_DEV=cpu SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 CUDA_VISIBLE_DEVICES= uv run --no-sync python snv_diag/p140_org.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import snv_f0v4 as V4
import snv_p0_front as P

ROOT = Path(__file__).resolve().parents[2]
SR, H = P.SR, P.H
CONDS = ("clean", "am50", "am80", "jit3", "br5", "lc150_am50")


def am(x: np.ndarray, f0: np.ndarray, depth: float) -> np.ndarray:
    f = np.repeat(np.where(f0 > 0, f0, 0.0), H)[: len(x)].astype(np.float64)
    f = np.pad(f, (0, len(x) - len(f)))
    ph = 2.0 * np.pi * np.cumsum(0.5 * f) / SR
    return (x * (1.0 + depth * np.cos(ph) * (f > 0))).astype(np.float32)


def jit(x: np.ndarray, sd: float, g: np.random.Generator) -> np.ndarray:
    n = len(x)
    w = np.cumsum(g.normal(0.0, sd, n // 240 + 2))
    w = w - np.linspace(w[0], w[-1], len(w))
    d = np.interp(np.arange(n), np.arange(len(w)) * 240.0, w) * 240.0 * 0.05
    return np.interp(np.arange(n) + d, np.arange(n), x).astype(np.float32)


def breath(x: np.ndarray, f0: np.ndarray, snr_db: float, g: np.random.Generator) -> np.ndarray:
    v = np.repeat(f0 > 0, H)[: len(x)]
    v = np.pad(v, (0, len(x) - len(v)))
    nz = sosfilt(butter(2, 1500.0 / (SR / 2), "highpass", output="sos"), g.normal(0.0, 1.0, len(x)))
    e = np.sqrt(np.convolve(x.astype(np.float64) ** 2, np.ones(960) / 960.0, "same"))
    nz = nz / (np.sqrt(np.mean(nz ** 2)) + 1e-9) * e * 10.0 ** (-snr_db / 20.0)
    return (x + nz * v).astype(np.float32)


def perturb(x: np.ndarray, f0: np.ndarray, c: str, g: np.random.Generator) -> np.ndarray:
    if c == "clean":
        return x
    if c == "am50":
        return am(x, f0, 0.5)
    if c == "am80":
        return am(x, f0, 0.8)
    if c == "jit3":
        return jit(x, 0.03, g)
    if c == "br5":
        return breath(x, f0, 5.0, g)
    y = sosfilt(butter(4, 150.0 / (SR / 2), "highpass", output="sos"), x.astype(np.float64)).astype(np.float32)
    return am(y, f0, 0.5)


def read(x: np.ndarray, env: dict) -> np.ndarray:
    for k in ("SNV_F0V5", "SNV_F0V5_VETO", "SNV_F0V5_CONT"):
        os.environ.pop(k, None)
    os.environ.update(env)
    return V4.f0_dual_track(torch.from_numpy(x))[0].numpy().astype(np.float64)


def main() -> None:
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    voices = [v for v in val if v.startswith("em")] + [v for v in val if v.startswith("ef")][::5][:6]
    arms = {"v4": {}, "t5": {"SNV_F0V5": os.environ.get("P140_CK", "results/snv_p133_t5/last.pt")}}
    acc: dict = {}
    per: dict = {}
    for v in voices:
        sex = v[1]
        for j in (5, 6):
            x0 = librosa.load(str(ROOT / f"data/snv_e1/{v}/t0{j}.wav"), sr=SR, mono=True)[0].astype(np.float32)
            x0 = x0[: P.n_frames(len(x0)) * H]
            n = len(x0) // H
            ft = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t0{j}.npz")["f0"].astype(np.float64)
            ft = np.pad(ft, (0, max(0, n - len(ft))))[:n]
            c0 = V4.short_c0(x0, n, 20.0)[:n] * 10.0
            loud = (ft > 0) & (c0 >= c0.max() - 25.0)
            g = np.random.default_rng((140, int(v[2:]), j))
            for c in CONDS:
                x = perturb(x0, ft, c, g)
                for a, env in arms.items():
                    f = read(x, env)
                    f = np.pad(f, (0, max(0, n - len(f))))[:n]
                    best = None
                    for lag in (0, 1, 2, 3):
                        fs = np.r_[f[lag:], np.zeros(lag)]
                        vv = loud & (fs > 0)
                        ce = 1200.0 * np.log2(np.maximum(fs, 1.0) / np.maximum(ft, 1.0))
                        r = {"loud": int(loud.sum()), "uv": int((loud & (fs <= 0)).sum()), "gross": int((vv & (np.abs(ce) > 100)).sum()), "up": int((vv & (np.abs(ce - 1200) < 150)).sum()), "down": int((vv & (np.abs(ce + 1200) < 150)).sum())}
                        pr = vv[1:] & vv[:-1]
                        r["pairs"] = int(pr.sum())
                        r["jumps"] = int((pr & (np.abs(np.diff(np.log2(np.maximum(fs, 1.0)))) > 0.4)).sum())
                        if best is None or r["uv"] + r["gross"] < best["uv"] + best["gross"]:
                            best = r
                    for key in ((sex, c, a), (v, c, a)):
                        d = (acc if key[0] in "mf" else per).setdefault("|".join(key), {})
                        for q, z in best.items():
                            d[q] = d.get(q, 0) + z
        print(v, {c: round(per[f"{v}|{c}|t5"]["jumps"] / max(1, per[f"{v}|{c}|t5"]["pairs"]) * 200, 2) for c in CONDS}, flush=True)
    rate = lambda d: {"jumps_per_s": round(d["jumps"] / max(1, d["pairs"]) * 200, 2), "gross": round(d["gross"] / max(1, d["loud"]), 4), "uv": round(d["uv"] / max(1, d["loud"]), 4), "up": round(d["up"] / max(1, d["loud"]), 4), "down": round(d["down"] / max(1, d["loud"]), 4)}
    summ = {k: rate(d) for k, d in acc.items()}
    jm = {c: summ[f"m|{c}|t5"]["jumps_per_s"] for c in CONDS}
    ok = [c for c in CONDS if c != "clean" and jm[c] >= 4.0 and jm[c] >= 2.0 * jm["clean"]]
    out = {"summary": summ, "organism": ok, "branch": "A_org" if ok else "A_none", "per_voice_t5_jumps": {k: round(d["jumps"] / max(1, d["pairs"]) * 200, 2) for k, d in per.items() if k.endswith("|t5")}}
    for sex in "mf":
        for c in CONDS:
            print(sex, c, {a: summ[f"{sex}|{c}|{a}"] for a in arms}, flush=True)
    print(json.dumps({"organism": ok, "branch": out["branch"]}, ensure_ascii=False))
    (ROOT / ("results/snv_p140/org" + os.environ.get("P140_TAG", "") + ".json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
