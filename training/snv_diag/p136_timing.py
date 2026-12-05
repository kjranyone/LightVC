"""段 P136 step a4(diag・描画なし): 音量の行 c0 と粗い行 1〜6 の速い帯(8〜20 Hz・20 Hz より上)について、正解との相関を 製品の出力 と 源(擬似操作者の版)の包絡 で比べる。源は遅れ −4〜+8 フレームの最良で合わせる。results/snv_p134/feat を読む。
    cd training && uv run --no-sync python snv_diag/p136_timing.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parent.parent.parent
BANDS = {"lt8": (None, 8.0), "8_20": (8.0, 20.0), "gt20": (20.0, None)}
ROWS = {"c0": slice(0, 1), "r1_6": slice(1, 7)}


def band(x: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
    if lo is None:
        return sosfiltfilt(butter(2, hi / 100.0, output="sos"), x, axis=1)
    if hi is None:
        return sosfiltfilt(butter(2, lo / 100.0, btype="high", output="sos"), x, axis=1)
    return sosfiltfilt(butter(2, [lo / 100.0, hi / 100.0], btype="band", output="sos"), x, axis=1)


def sh(a: np.ndarray, d: int) -> np.ndarray:
    return a if d == 0 else np.concatenate([np.repeat(a[:, :1], d, 1), a[:, :-d]], 1) if d > 0 else np.concatenate([a[:, -d:], np.repeat(a[:, -1:], -d, 1)], 1)


def main() -> None:
    fs = sorted((ROOT / "results/snv_p134/feat").glob("*.npz"))
    acc: dict = {}
    lags = []
    for p in fs:
        f = np.load(p)
        yk, yt, ys = (f[q][:7].astype(np.float64) for q in ("yk", "yt", "src_y"))
        act = yt[0] > yt[0].max() - 4.0
        c = [float(np.corrcoef(band(sh(ys[:1], d), 8.0, None)[0, act], band(yt[:1], 8.0, None)[0, act])[0, 1]) for d in range(-4, 9)]
        d0 = int(np.argmax(c)) - 4
        lags.append(d0)
        ys = sh(ys, d0)
        for bn, (lo, hi) in BANDS.items():
            bk, bt, bsr = (band(q, lo, hi)[:, act] for q in (yk, yt, ys))
            if lo is None:
                bk, bt, bsr = (q - q.mean(1, keepdims=True) for q in (bk, bt, bsr))
            for rn, sl in ROWS.items():
                a = acc.setdefault(f"{rn}|{bn}", np.zeros(5))
                a += [(bk[sl] ** 2).sum(), (bt[sl] ** 2).sum(), (bk[sl] * bt[sl]).sum(), (bsr[sl] ** 2).sum(), (bsr[sl] * bt[sl]).sum()]
    out = {k: {"corr_K": round(float(a[2] / np.sqrt(a[0] * a[1])), 3), "corr_src": round(float(a[4] / np.sqrt(a[3] * a[1])), 3), "amount_K": round(float(np.sqrt(a[0] / a[1])), 3), "amount_src": round(float(np.sqrt(a[3] / a[1])), 3), "share_of_var": 0.0} for k, a in acc.items()}
    for rn in ROWS:
        tot = sum(acc[f"{rn}|{bn}"][1] for bn in BANDS)
        for bn in BANDS:
            out[f"{rn}|{bn}"]["share_of_var"] = round(float(acc[f"{rn}|{bn}"][1] / tot), 3)
    out["src_lag_frames"] = {"mean": round(float(np.mean(lags)), 2), "min": int(min(lags)), "max": int(max(lags))}
    for k, v in out.items():
        print(k, v, flush=True)
    (ROOT / "results/snv_p136/timing.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
