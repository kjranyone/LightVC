"""段 P136 step a3(diag・描画なし): 製品の出力の包絡を、正解の包絡に行の組ごとの線形の核(−8〜+12 フレーム)を畳んだ形で当てはめ、核の重心(遅れ)と幅(ぼけ)と当てはまりを行の組ごとに出す。results/snv_p134/feat を読む。
    cd training && uv run --no-sync python snv_diag/p136_kernel.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
G = {"c0": slice(0, 1), "r1_6": slice(1, 7), "r7_12": slice(7, 13), "r13_24": slice(13, 25)}
TAPS = np.arange(-8, 13)


def main() -> None:
    fs = sorted((ROOT / "results/snv_p134/feat").glob("*.npz"))
    A = {g: np.zeros((len(TAPS), len(TAPS))) for g in G}
    b = {g: np.zeros(len(TAPS)) for g in G}
    tt = {g: 0.0 for g in G}
    for p in fs:
        f = np.load(p)
        yk, yt = f["yk"][:25].astype(np.float64), f["yt"][:25].astype(np.float64)
        n = yk.shape[1]
        act = yt[0] > yt[0].max() - 4.0
        ix = np.flatnonzero(act)
        ix = ix[(ix >= 12) & (ix < n - 8)]
        for g, sl in G.items():
            k = yk[sl] - yk[sl][:, act].mean(1, keepdims=True)
            t = yt[sl] - yt[sl][:, act].mean(1, keepdims=True)
            X = np.stack([t[:, ix - d] for d in TAPS], -1).reshape(-1, len(TAPS))
            y = k[:, ix].reshape(-1)
            A[g] += X.T @ X
            b[g] += X.T @ y
            tt[g] += float(y @ y)
    out: dict = {}
    for g in G:
        h = np.linalg.solve(A[g] + 1e-3 * np.trace(A[g]) / len(TAPS) * np.eye(len(TAPS)), b[g])
        r2 = float((2 * h @ b[g] - h @ A[g] @ h) / tt[g])
        w = np.abs(h) / np.abs(h).sum()
        c = float((w * TAPS).sum())
        out[g] = {"gain": round(float(h.sum()), 3), "centroid_frames": round(c, 2), "width_frames": round(float(np.sqrt((w * (TAPS - c) ** 2).sum())), 2), "r2": round(r2, 3), "h": [round(float(q), 3) for q in h]}
        print(g, {q: out[g][q] for q in ("gain", "centroid_frames", "width_frames", "r2")}, flush=True)
        print("   ", " ".join(f"{int(d):+d}:{q:.2f}" for d, q in zip(TAPS, h)), flush=True)
    (ROOT / "results/snv_p136/kernel.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
