"""段 P134 step h0(diag): 変換網の出力の後ろに細部を戻す後段を置く場合の上限。K の条件の一部を教師の値に替えた理想の腕を、WavLM の分布のフレシェ距離で測る。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p134_oracle.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_swap as SW

EV, R, ROOT = SW.EV, SW.R, SW.ROOT
LY = (6, 12)
SOS = butter(2, 8.0 / 100.0, output="sos")
ARMS = ("K", "T", "A", "B", "C", "D", "E")


def lp(x: np.ndarray) -> np.ndarray:
    return sosfiltfilt(SOS, x.astype(np.float64), axis=1).astype(np.float32)


def build(f: dict, arm: str) -> tuple[np.ndarray, np.ndarray]:
    yk, yt = f["yk"], f["yt"]
    if arm == "T":
        return yt, f["f0t"]
    y, f0 = yk.copy(), f["f0k"]
    if arm in ("A", "D"):
        y[7:25] = yt[7:25]
    if arm == "B":
        y[7:25] = lp(yk[7:25]) + yt[7:25] - lp(yt[7:25])
    if arm == "C":
        y[1:25] = lp(yk[1:25]) + yt[1:25] - lp(yt[1:25])
    if arm == "D":
        f0 = f["f0t"]
    if arm == "E":
        y[0:25] = yt[0:25]
    return y, f0


@torch.no_grad()
def main() -> None:
    from sklearn.decomposition import PCA
    gen = EV.load_gen()
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    pool: dict = {l: {a: [] for a in ("N",) + ARMS} for l in LY}
    pair: dict = {a: [] for a in ARMS}
    for v in voices:
        xn = R.load("N", v)
        hn = ssl(xn)
        for l in LY:
            pool[l]["N"].append(hn[l][::2])
        f = dict(np.load(ROOT / f"results/snv_p134/feat/{v}.npz"))
        for a in ARMS:
            y, f0 = build(f, a)
            ym = torch.from_numpy(np.ascontiguousarray(y))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), None, None), np.float32)
            h = ssl(w)
            for l in LY:
                pool[l][a].append(h[l][::2])
            hp = ssl(R.lag_align(w, xn))[12]
            m = min(len(hp), len(hn[12]))
            pair[a].append(float(1.0 - ((hp[:m] * hn[12][:m]).sum(1) / (np.linalg.norm(hp[:m], axis=1) * np.linalg.norm(hn[12][:m], axis=1) + 1e-9)).mean()))
        print(v, flush=True)
    out: dict = {"ssl12_paired": {a: round(float(np.mean(q)), 4) for a, q in pair.items()}}
    g = np.random.default_rng(0)
    for l in LY:
        pc = PCA(64, random_state=0).fit(np.concatenate(pool[l]["N"]))
        fd = {a: R.frechet(pc.transform(np.concatenate(pool[l][a])), pc.transform(np.concatenate(pool[l]["N"]))) for a in ARMS}
        bs: dict = {a: [] for a in ARMS[2:]}
        for _ in range(200):
            idx = g.integers(0, len(voices), len(voices))
            zz = {a: pc.transform(np.concatenate([pool[l][a][i] for i in idx])) for a in ("N",) + ARMS}
            f2 = {a: R.frechet(zz[a], zz["N"]) for a in ARMS}
            for a in ARMS[2:]:
                bs[a].append((f2["K"] - f2[a]) / (f2["K"] - f2["T"]))
        out[str(l)] = {"fd": {a: round(q, 2) for a, q in fd.items()}, "close": {a: [round((fd["K"] - fd[a]) / (fd["K"] - fd["T"]), 3), [round(float(np.quantile(bs[a], 0.025)), 3), round(float(np.quantile(bs[a], 0.975)), 3)]] for a in ARMS[2:]}}
    print("SUMMARY", json.dumps(out, indent=1), flush=True)
    (ROOT / "results/snv_p134/oracle.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
