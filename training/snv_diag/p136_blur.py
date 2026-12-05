"""段 P136 step a3(diag・理想の腕): 製品の出力を 正解 * 核 h + 誤差 e に分け、ぼけだけ(h * y)・誤差だけ(y + e)を粗い行 / 細かい行ごとに差し替えた腕の WavLM の分布のフレシェ距離の縮みを測る。登録は results/snv_p136/prereg.yaml。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p136_blur.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p136_kernel as KN
import p136_shift as SH

ROOT = SH.ROOT
H = {g: np.array(q["h"]) for g, q in json.loads((ROOT / "results/snv_p136/kernel.json").read_text()).items()}
CO, FI = slice(0, 7), slice(7, 25)
SPEC = {"BA": ("b", "b"), "BC": ("b", "t"), "BF": ("t", "b"), "NA": ("n", "n"), "NC": ("n", "t"), "NF": ("t", "n"), "DW": ("w", "k")}


def conv(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = y.shape[1]
    q = np.pad(y, ((0, 0), (12, 8)), mode="edge")
    return sum(h[i] * q[:, 12 - d: 12 - d + n] for i, d in enumerate(KN.TAPS))


def deconv(y: np.ndarray, h: np.ndarray, eps: float = 0.1) -> np.ndarray:
    n = y.shape[1]
    m = y.mean(1, keepdims=True)
    k = np.zeros(n)
    for i, d in enumerate(KN.TAPS):
        k[d % n] = h[i]
    Hf = np.fft.rfft(k)
    return np.fft.irfft(np.fft.rfft(y - m, axis=1) * np.conj(Hf) / (np.abs(Hf) ** 2 + eps), n, axis=1) + m


def build(f: dict, arm: str) -> tuple[np.ndarray, np.ndarray]:
    if arm == "T":
        return f["yt"], f["f0t"]
    y = f["yk"].copy()
    if arm == "K":
        return y, f["f0k"]
    yt, yk = f["yt"][:25].astype(np.float64), f["yk"][:25].astype(np.float64)
    act = yt[0] > yt[0].max() - 4.0
    mt, mk = yt[:, act].mean(1, keepdims=True), yk[:, act].mean(1, keepdims=True)
    hb = np.concatenate([conv(yt[sl] - mt[sl], H[g]) for g, sl in KN.G.items()], 0)
    v = {"t": yt, "k": yk, "b": hb + mk, "n": yt + (yk - mk - hb), "w": np.concatenate([deconv(yk[sl], H[g]) for g, sl in KN.G.items()], 0)}
    c, fi = SPEC[arm]
    y[CO], y[FI] = v[c][CO], v[fi][FI]
    return y, f["f0k"]


if __name__ == "__main__":
    SH.SPEC, SH.ARMS, SH.build = SPEC, ("K", "T") + tuple(SPEC), build
    SH.OUT = "blur.json"
    SH.main()
