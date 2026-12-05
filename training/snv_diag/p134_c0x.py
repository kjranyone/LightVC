"""段 P134 step f(new の物差し): 製品の変換の音量の行を「変換網の出力のゆっくりした成分 + 源の速い成分」(SNV_C0X=τ と同じ式)にした出力の、速い音量の動き(8 Hz 以上)が源の音のそれとどれだけ揃うか。検証の女声 30 声・results/snv_p134/feat の保存済みの条件を使う。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p134_c0x.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_swap as SW

EV, R, MK, ROOT = SW.EV, SW.R, SW.MK, SW.ROOT
TAUS = (0, 4, 10, 20)
SOS = butter(2, 8.0 / 100.0, output="sos")


def lp1(x: np.ndarray, tau: float) -> np.ndarray:
    b = 1.0 - math.exp(-1.0 / tau)
    o = np.empty_like(x)
    o[0] = x[0]
    for t in range(1, len(x)):
        o[t] = o[t - 1] + b * (x[t] - o[t - 1])
    return o


def loud(x: np.ndarray) -> np.ndarray:
    S = np.abs(librosa.stft(x, n_fft=1024, hop_length=R.H, center=True)) ** 2
    fq = np.fft.rfftfreq(1024, 1.0 / R.SR)
    return 10.0 * np.log10(S[(fq >= 50) & (fq < 8000)].sum(0) + 1e-10)


def fast_corr(w: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    a, b = loud(w), loud(s)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    act = b >= b.max() - 30.0
    fa, fb = a - sosfiltfilt(SOS, a), b - sosfiltfilt(SOS, b)
    best = -2.0
    for d in range(-2, 7):
        x, y, m = (fa[d:], fb[: n - d], act[: n - d]) if d >= 0 else (fa[:d], fb[-d:], act[-d:])
        best = max(best, float(np.corrcoef(x[m], y[m])[0, 1]))
    return best, float(np.sqrt((fa[act] ** 2).mean()) / (np.sqrt((fb[act] ** 2).mean()) + 1e-9))


@torch.no_grad()
def main() -> None:
    gen = EV.load_gen()
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    rows: dict = {}
    for v in voices:
        f = dict(np.load(ROOT / f"results/snv_p134/feat/{v}.npz"))
        xs = MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav")
        xn = R.load("N", v)
        hn = ssl(xn)[12]
        cn = R.cpp(xn, 0, 4000)[0]
        r: dict = {"nat_vs_src": fast_corr(xn, xs)}
        for tau in TAUS:
            y = f["yk"].copy()
            if tau:
                y[0] = lp1(f["yk"][0], tau) + f["src_y"][0] - lp1(f["src_y"][0], tau)
            f0 = f["f0k"]
            ym = torch.from_numpy(np.ascontiguousarray(y))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), None, None), np.float32)
            x = R.lag_align(w, xn)
            h = ssl(x)[12]
            m = min(len(h), len(hn))
            c, g = fast_corr(w, xs)
            d2 = lambda q: float(np.abs(np.diff(q, 2)).mean())
            r[str(tau)] = {"fast_corr": c, "fast_gain": g, "ssl12": float(1.0 - ((h[:m] * hn[:m]).sum(1) / (np.linalg.norm(h[:m], axis=1) * np.linalg.norm(hn[:m], axis=1) + 1e-9)).mean()), "cpp": R.cpp(x, 0, 4000)[0] - cn, "c0_d2_vs_src": d2(y[0]) / d2(f["src_y"][0]), "c0_d2_vs_teacher": d2(y[0]) / d2(f["yt"][0])}
        rows[v] = r
        print(v, json.dumps({t: [round(r[str(t)]["fast_corr"], 3), round(r[str(t)]["ssl12"], 4)] for t in TAUS}), round(r["nat_vs_src"][0], 3), flush=True)
    summ = {str(t): {k: round(float(np.mean([rows[v][str(t)][k] for v in voices])), 4) for k in rows[voices[0]]["0"]} for t in TAUS}
    for t in TAUS[1:]:
        summ[str(t)]["fast_corr_minus_product_ci"] = R.boot(np.array([rows[v][str(t)]["fast_corr"] - rows[v]["0"]["fast_corr"] for v in voices]))
    summ["nat_vs_src_fast_corr"] = round(float(np.mean([rows[v]["nat_vs_src"][0] for v in voices])), 4)
    print("SUMMARY", json.dumps(summ, indent=1), flush=True)
    (ROOT / "results/snv_p134/c0x.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
