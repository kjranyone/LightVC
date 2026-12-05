"""段 P134 step g(diag): step d の成分ごとの差し替えを、WavLM のフレームの特徴の分布どうしのフレシェ距離(対でない物差し)で測り直す。保存済みの条件 results/snv_p134/feat を使う。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p134_swapfd.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_swap as SW

EV, R, ROOT = SW.EV, SW.R, SW.ROOT
LY = (6, 12)


@torch.no_grad()
def main() -> None:
    from sklearn.decomposition import PCA
    gen = EV.load_gen()
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    arms = ["K", "T"] + [f"{b}>{c}" for c in SW.NAMES for b in ("K", "T")]
    pool: dict = {l: {a: [] for a in ["N", "N2"] + arms} for l in LY}
    for v in voices:
        for a in ("N", "N2"):
            h = ssl(R.load(a, v))
            for l in LY:
                pool[l][a].append(h[l][::2])
        f = dict(np.load(ROOT / f"results/snv_p134/feat/{v}.npz"))
        A = {"K": {"y": f["yk"], "f0": f["f0k"]}, "T": {"y": f["yt"], "f0": f["f0t"]}}
        for a in arms:
            base, sw = (a.split(">") + [None])[:2]
            oth = "T" if base == "K" else "K"
            y = A[base]["y"].copy()
            f0 = A[base]["f0"]
            if sw in SW.COMP:
                y[SW.COMP[sw]] = A[oth]["y"][SW.COMP[sw]]
            if sw == "f0v":
                f0 = A[oth]["f0"]
            ym = torch.from_numpy(np.ascontiguousarray(y))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            h = ssl(np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), None, None), np.float32))
            for l in LY:
                pool[l][a].append(h[l][::2])
        print(v, flush=True)
    out: dict = {}
    for l in LY:
        cat = {a: np.concatenate(q) for a, q in pool[l].items()}
        pc = PCA(64, random_state=0).fit(cat["N"])
        z = {a: pc.transform(q) for a, q in cat.items()}
        fd = {a: R.frechet(z[a], z["N"]) for a in z if a != "N"}
        den = fd["K"] - fd["T"]
        e = {a: round(q, 2) for a, q in fd.items()}
        for c in SW.NAMES:
            e[f"close_{c}"] = round((fd["K"] - fd[f"K>{c}"]) / den, 3)
            e[f"open_{c}"] = round((fd[f"T>{c}"] - fd["T"]) / den, 3)
        g = np.random.default_rng(0)
        bs = {c: [] for c in SW.NAMES}
        nv = len(voices)
        for _ in range(200):
            idx = g.integers(0, nv, nv)
            zz = {a: pc.transform(np.concatenate([pool[l][a][i] for i in idx])) for a in ["N"] + arms}
            f2 = {a: R.frechet(zz[a], zz["N"]) for a in arms}
            d2 = f2["K"] - f2["T"]
            for c in SW.NAMES:
                bs[c].append(((f2["K"] - f2[f"K>{c}"]) / d2 + (f2[f"T>{c}"] - f2["T"]) / d2) / 2)
        for c in SW.NAMES:
            e[f"mean_{c}"] = [round((e[f"close_{c}"] + e[f"open_{c}"]) / 2, 3), [round(float(np.quantile(bs[c], 0.025)), 3), round(float(np.quantile(bs[c], 0.975)), 3)]]
        out[str(l)] = e
        print("SUMMARY", l, json.dumps(e), flush=True)
    (ROOT / "results/snv_p134/swapfd.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
