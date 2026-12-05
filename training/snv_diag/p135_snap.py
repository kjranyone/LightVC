"""段 P135 step d(diag): 製品の出力の包絡を鍵にして、目標の参照の表(教師の包絡 t00〜t02)から最近傍のフレームを引き直した腕を、WavLM の分布のフレシェ距離・対の隔たり・動きの量で製品と比べる。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p135_snap.py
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
import p135_table as TB
import snv_p134_pf as PF

EV, R, ROOT = SW.EV, SW.R, SW.ROOT
LY = (6, 12)
ARMS = {"K": None, "T": None, "S1": ("full", 1), "S4": ("full", 4), "S16": ("full", 16), "S4_r12": ("rows0_12", 4)}
if __import__("os").environ.get("P135_ORACLE"):
    ARMS = {"K": None, "T": None, "O1": ("full", 1), "O4": ("full", 4), "O16": ("full", 16)}


@torch.no_grad()
def main() -> None:
    from sklearn.decomposition import PCA
    gen = EV.load_gen()
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    pool: dict = {l: {a: [] for a in ["N"] + list(ARMS)} for l in LY}
    pair: dict = {a: [] for a in ARMS}
    am: dict = {a: np.zeros(6) for a in ARMS}
    for v in voices:
        xn = R.load("N", v)
        hn = ssl(xn)
        for l in LY:
            pool[l]["N"].append(hn[l][::2])
        f = dict(np.load(ROOT / f"results/snv_p134/feat/{v}.npz"))
        ref = np.concatenate([TB.env(v, j) for j in (0, 1, 2)], 1) / 10.0
        ref = ref[:, ref[0] > ref[0].max() - 6.0]
        sd = ref.std(1, keepdims=True) + 1e-6
        act = f["yt"][0] > f["yt"][0].max() - 4.0
        for a, spec in ARMS.items():
            if a == "T":
                y, f0 = f["yt"], f["f0t"]
            else:
                y, f0 = f["yk"].copy(), f["f0k"]
                if spec:
                    sl = TB.KEYS[spec[0]]
                    key = f["yt"] if a.startswith("O") else y
                    q = torch.from_numpy((key[:25] / sd)[sl].T.copy()).to(EV.DEV)
                    b = torch.from_numpy((ref / sd)[sl].T.copy()).to(EV.DEV)
                    idx = torch.cdist(q, b).topk(spec[1], largest=False).indices.cpu().numpy()
                    y[:25] = ref[:, idx].mean(2)
            am[a] += PF.amounts(y[:25], act)
            ym = torch.from_numpy(np.ascontiguousarray(y.astype(np.float32)))[None].to(EV.DEV)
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
        print(v, {a: round(pair[a][-1], 4) for a in ARMS}, flush=True)
    names = ("lo_slow", "lo_fast", "mid_slow", "mid_fast", "hi_slow", "hi_fast")
    out: dict = {"ssl12_paired": {a: round(float(np.mean(q)), 4) for a, q in pair.items()}, "ssl12_minus_K_ci": {a: R.boot(np.array(pair[a]) - np.array(pair["K"])) for a in ARMS if a not in ("K", "T")},
                 "amount_vs_teacher": {a: {n: round(float(np.sqrt(x / y)), 3) for n, x, y in zip(names, am[a], am["T"])} for a in ARMS if a != "T"}}
    g = np.random.default_rng(0)
    bs: dict = {a: [] for a in ARMS if a not in ("K", "T")}
    for l in LY:
        pc = PCA(64, random_state=0).fit(np.concatenate(pool[l]["N"]))
        fd = {a: R.frechet(pc.transform(np.concatenate(pool[l][a])), pc.transform(np.concatenate(pool[l]["N"]))) for a in ARMS}
        cur = {a: [] for a in bs}
        for _ in range(200):
            idx = g.integers(0, len(voices), len(voices))
            zz = {a: pc.transform(np.concatenate([pool[l][a][i] for i in idx])) for a in ["N"] + list(ARMS)}
            f2 = {a: R.frechet(zz[a], zz["N"]) for a in ARMS}
            for a in cur:
                cur[a].append((f2["K"] - f2[a]) / (f2["K"] - f2["T"]))
        for a in bs:
            bs[a].append(np.array(cur[a]))
        out[f"fd{l}"] = {"fd": {a: round(q, 2) for a, q in fd.items()}, "close": {a: round((fd["K"] - fd[a]) / (fd["K"] - fd["T"]), 3) for a in bs}}
    out["fd_close_mean"] = {a: {"value": round((out["fd6"]["close"][a] + out["fd12"]["close"][a]) / 2, 3), "ci": [round(float(np.quantile((bs[a][0] + bs[a][1]) / 2, q)), 3) for q in (0.025, 0.975)]} for a in bs}
    print("SUMMARY", json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (ROOT / ("results/snv_p135/snap_oracle.json" if __import__("os").environ.get("P135_ORACLE") else "results/snv_p135/snap.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
