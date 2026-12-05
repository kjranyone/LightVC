"""段 P133 step m2(diag): 8 番の話者の音に手を入れて(基音の持ち上げ・第 2 倍音の引き下げ・低い帯の棚)、追跡器の倍の読みがどれで消えるかを見る。網の 2 つの入力(スペクトルの側 x / 周期性の曲線の側 xl)の片方だけに入れた版も測る。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_probe8.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

import p130_where as W
import p133_dec as D
import p133_sub as S
import snv_f0v4 as V4
import train_snv_p132 as TP

P, ROOT = W.P, W.ROOT
SR, H = P.SR, P.H
NAMES = ("ear3", "ear4", "c1aaccb8")


def shape(x: np.ndarray, f0: np.ndarray, ops: tuple) -> np.ndarray:
    n_fft = 2048
    win = torch.hann_window(n_fft, dtype=torch.float64)
    X = torch.stft(torch.from_numpy(x).double(), n_fft, H, window=win, center=True, return_complex=True)
    fz = torch.zeros(X.shape[-1], dtype=torch.float64)
    m = min(len(f0), X.shape[-1])
    fz[:m] = torch.from_numpy(f0[:m]).double()
    for d in range(1, 4):
        fz = torch.where(fz > 0, fz, torch.roll(fz, d))
    fr = torch.arange(n_fft // 2 + 1, dtype=torch.float64)[:, None] * (SR / n_fft)
    gain = torch.ones(n_fft // 2 + 1, X.shape[-1], dtype=torch.float64)
    for k, db in ops:
        gain = gain * (1.0 + (10.0 ** (db / 20.0) - 1.0) * (fz > 0)[None] * torch.exp(-0.5 * ((fr - k * fz[None]) / (0.15 * fz[None].clamp(min=1.0))) ** 2))
    return torch.istft(X * gain, n_fft, H, window=win, center=True, length=len(x)).float().numpy()


def shelf(x: np.ndarray, db: float, fc: float) -> np.ndarray:
    X = np.fft.rfft(x.astype(np.float64))
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return np.fft.irfft(X * (1.0 + (10.0 ** (db / 20.0) - 1.0) / (1.0 + (f / fc) ** 4)), len(x)).astype(np.float32)


@torch.no_grad()
def main() -> None:
    nets = {k: D.load(v) for k, v in D.CKS.items()}
    out: dict = {}
    for name, u, _ in W.sources():
        if name not in NAMES:
            continue
        x = u["wav"]
        n = len(x) // H
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        loud = S.loud_of(x, h)
        os.environ.pop("SNV_F0V5", None)
        _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
        f4 = W.shift(fv4.numpy().astype(np.float64)[:n], -2)
        ok4 = (f4 > 0) & (np.abs(W.cents(f4, h)) <= 100.0)
        var = {"orig": x, "h1+15": shape(x, h, ((1.0, 15.0),)), "h2-12": shape(x, h, ((2.0, -12.0),)), "h1+15_h2-6": shape(x, h, ((1.0, 15.0), (2.0, -6.0))), "h3+12": shape(x, h, ((3.0, 12.0),)), "shelf150+15": shelf(x, 15.0, 150.0)}
        res: dict = {}
        for tk, M in nets.items():
            for vk, xv in var.items():
                for side in (("both",) if vk == "orig" else ("both", "spec", "sal")):
                    xs = xv if side in ("both", "spec") else x
                    xl = xv if side in ("both", "sal") else x
                    z = TP.run(M, torch.from_numpy(xs)[None].to(D.DEV), P.lowpass(torch.from_numpy(xl)).float()[None].to(D.DEV))[0].cpu()
                    f5 = W.shift(TP.decode(z[None], 0.8)[0].numpy().astype(np.float64)[:n], -1)
                    ce = W.cents(f5, h)
                    v = loud & (f5 > 0)
                    res[f"{tk}|{vk}|{side}"] = {"up": float((v & (np.abs(ce - 1200.0) < 150.0) & ok4).sum() / loud.sum()), "up_any": float((v & (np.abs(ce - 1200.0) < 150.0)).sum() / loud.sum()), "down": float((v & (np.abs(ce + 1200.0) < 150.0)).sum() / loud.sum()), "gross": float((v & (np.abs(ce) > 100.0)).sum() / loud.sum()), "voiced": float(v.sum() / loud.sum())}
                    print(name, tk, vk, side, json.dumps({a: round(b, 4) for a, b in res[f"{tk}|{vk}|{side}"].items()}), flush=True)
        out[name] = res
    (ROOT / "results/snv_p133/probe8.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
