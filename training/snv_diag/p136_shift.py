"""段 P136 step a2(diag・理想の腕): 正解の残差(同じ発話の y_t − ŷ)を n フレーム遅らせて製品の出力に足し、WavLM の分布のフレシェ距離の縮みが時刻のずれでどう消えるかを測る。登録は results/snv_p136/prereg.yaml。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p136_shift.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_oracle as O
import p134_swap as SW

EV, R, ROOT = SW.EV, SW.R, SW.ROOT
LY = (6, 12)
SPEC = {"E0": (0, 0, 1.0), "D1": (0, 1, 1.0), "D2": (0, 2, 1.0), "D4": (0, 4, 1.0), "D8": (0, 8, 1.0), "D16": (0, 16, 1.0), "D40": (0, 40, 1.0), "A0": (7, 0, 1.0), "A2": (7, 2, 1.0), "A4": (7, 4, 1.0), "A8": (7, 8, 1.0), "G5": (0, 0, 0.5), "SL": (0, 0, 1.0)}
ARMS = ("K", "T") + tuple(SPEC)
OUT = "shift.json"


def build(f: dict, arm: str) -> tuple[np.ndarray, np.ndarray]:
    if arm == "T":
        return f["yt"], f["f0t"]
    y = f["yk"].copy()
    if arm != "K":
        r0, n, g = SPEC[arm]
        r = f["yt"][:25] - f["yk"][:25]
        r = O.lp(r) if arm == "SL" else r
        y[r0:25] += g * SW.shift(r, n)[r0:25]
    return y, f["f0k"]


@torch.no_grad()
def main() -> None:
    from sklearn.decomposition import PCA
    gen = EV.load_gen()
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    pool: dict = {l: {a: [] for a in ("N",) + ARMS} for l in LY}
    for v in voices:
        hn = ssl(R.load("N", v))
        for l in LY:
            pool[l]["N"].append(hn[l][::2])
        f = dict(np.load(ROOT / f"results/snv_p134/feat/{v}.npz"))
        for a in ARMS:
            y, f0 = build(f, a)
            y = y.astype(np.float32)
            ym = torch.from_numpy(np.ascontiguousarray(y.astype(np.float32)))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), None, None), np.float32)
            h = ssl(w)
            for l in LY:
                pool[l][a].append(h[l][::2])
        print(v, flush=True)
    g = np.random.default_rng(0)
    test = ARMS[2:]
    val: dict = {a: [] for a in test}
    bs: dict = {a: [] for a in test}
    out: dict = {}
    for l in LY:
        pc = PCA(64, random_state=0).fit(np.concatenate(pool[l]["N"]))
        z = {a: [pc.transform(x) for x in pool[l][a]] for a in pool[l]}
        fd = {a: R.frechet(np.concatenate(z[a]), np.concatenate(z["N"])) for a in ARMS}
        out[f"fd{l}"] = {a: round(q, 2) for a, q in fd.items()}
        cur: dict = {a: [] for a in test}
        for _ in range(200):
            ix = g.integers(0, len(voices), len(voices))
            zz = {a: np.concatenate([z[a][i] for i in ix]) for a in z}
            f2 = {a: R.frechet(zz[a], zz["N"]) for a in ARMS}
            for a in test:
                cur[a].append((f2["K"] - f2[a]) / (f2["K"] - f2["T"]))
        for a in test:
            val[a].append((fd["K"] - fd[a]) / (fd["K"] - fd["T"]))
            bs[a].append(np.array(cur[a]))
    out["fd_close"] = {a: {"value": round(float(np.mean(val[a])), 3), "by_layer": [round(float(q), 3) for q in val[a]], "ci": [round(float(np.quantile((bs[a][0] + bs[a][1]) / 2, q)), 3) for q in (0.025, 0.975)]} for a in test}
    if "D4" in bs:
        tol = (bs["D4"][0] + bs["D4"][1]) / (bs["E0"][0] + bs["E0"][1])
        out["tol_D4_over_E0"] = {"value": round(out["fd_close"]["D4"]["value"] / out["fd_close"]["E0"]["value"], 3), "ci": [round(float(np.quantile(tol, q)), 3) for q in (0.025, 0.975)]}
    print("SUMMARY", json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p136" / OUT).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
