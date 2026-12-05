"""段 P134 step h の関門(new・keep_1): 検証の女声 30 声の保存済みの製品の出力(results/snv_p134/feat)に後段(P134_PF = 重み)を掛けて描き、WavLM の分布のフレシェ距離・対の隔たり・行ごとの動きの量・音量の行の 2 階差比を製品と比べる。
    cd training && P134_PF=results/snv_p134_pf/last.pt SNV_DEV=cuda uv run --no-sync python snv_diag/p134_pf_eval.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_swap as SW
import snv_p134_pf as PF

EV, R, ROOT = SW.EV, SW.R, SW.ROOT
CK = os.environ["P134_PF"]
TAG = Path(CK).parent.name
LY = (6, 12)
ARMS = ("K", "T", "P")


@torch.no_grad()
def main() -> None:
    from sklearn.decomposition import PCA
    gen = EV.load_gen()
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    pool: dict = {l: {a: [] for a in ("N",) + ARMS} for l in LY}
    pair: dict = {a: [] for a in ARMS}
    am: dict = {a: np.zeros(6) for a in ARMS}
    d2: dict = {a: [] for a in ARMS}
    wdir = ROOT / "results/snv_p134/wav" / ("PF_" + TAG)
    wdir.mkdir(parents=True, exist_ok=True)
    for v in voices:
        xn = R.load("N", v)
        hn = ssl(xn)
        for l in LY:
            pool[l]["N"].append(hn[l][::2])
        f = dict(np.load(ROOT / f"results/snv_p134/feat/{v}.npz"))
        yp = PF.apply(torch.from_numpy(f["yk"])[None].to(EV.DEV), CK)[0].cpu().numpy()
        A = {"K": (f["yk"], f["f0k"]), "T": (f["yt"], f["f0t"]), "P": (yp, f["f0k"])}
        act = f["yt"][0] > f["yt"][0].max() - 4.0
        for a, (y, f0) in A.items():
            am[a] += PF.amounts(y[:25], act)
            d2[a].append(float(np.abs(np.diff(y[0], 2)).mean()))
            ym = torch.from_numpy(np.ascontiguousarray(y))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), None, None), np.float32)
            if a == "P":
                sf.write(wdir / f"{v}.wav", np.clip(w, -0.99, 0.99), R.SR, subtype="PCM_16")
            h = ssl(w)
            for l in LY:
                pool[l][a].append(h[l][::2])
            hp = ssl(R.lag_align(w, xn))[12]
            m = min(len(hp), len(hn[12]))
            pair[a].append(float(1.0 - ((hp[:m] * hn[12][:m]).sum(1) / (np.linalg.norm(hp[:m], axis=1) * np.linalg.norm(hn[12][:m], axis=1) + 1e-9)).mean()))
        print(v, round(pair["K"][-1], 4), round(pair["P"][-1], 4), flush=True)
    names = ("lo_slow", "lo_fast", "mid_slow", "mid_fast", "hi_slow", "hi_fast")
    out: dict = {"ck": CK, "ssl12_paired": {a: round(float(np.mean(q)), 4) for a, q in pair.items()}, "ssl12_P_minus_K_ci": R.boot(np.array(pair["P"]) - np.array(pair["K"])),
                 "amount_vs_teacher": {a: {n: round(float(np.sqrt(x / y)), 3) for n, x, y in zip(names, am[a], am["T"])} for a in ("K", "P")},
                 "c0_d2_vs_teacher": {a: round(float(np.mean(np.array(d2[a]) / np.array(d2["T"]))), 3) for a in ("K", "P")}}
    g = np.random.default_rng(0)
    cl = []
    for l in LY:
        pc = PCA(64, random_state=0).fit(np.concatenate(pool[l]["N"]))
        fd = {a: R.frechet(pc.transform(np.concatenate(pool[l][a])), pc.transform(np.concatenate(pool[l]["N"]))) for a in ARMS}
        bs = []
        for _ in range(200):
            idx = g.integers(0, len(voices), len(voices))
            zz = {a: pc.transform(np.concatenate([pool[l][a][i] for i in idx])) for a in ("N",) + ARMS}
            f2 = {a: R.frechet(zz[a], zz["N"]) for a in ARMS}
            bs.append((f2["K"] - f2["P"]) / (f2["K"] - f2["T"]))
        cl.append(np.array(bs))
        out[f"fd{l}"] = {"fd": {a: round(q, 2) for a, q in fd.items()}, "close": round((fd["K"] - fd["P"]) / (fd["K"] - fd["T"]), 3), "ci": [round(float(np.quantile(bs, 0.025)), 3), round(float(np.quantile(bs, 0.975)), 3)]}
    mb = (cl[0] + cl[1]) / 2
    out["fd_close_mean"] = {"value": round((out["fd6"]["close"] + out["fd12"]["close"]) / 2, 3), "ci": [round(float(np.quantile(mb, 0.025)), 3), round(float(np.quantile(mb, 0.975)), 3)]}
    a_ok = all(0.8 <= out["amount_vs_teacher"]["P"][n] <= 1.2 for n in ("mid_slow", "mid_fast", "hi_slow", "hi_fast"))
    out["lines"] = {"fd_close": bool(out["fd_close_mean"]["value"] >= 0.15 and out["fd_close_mean"]["ci"][0] > 0.05), "amounts": bool(a_ok), "ssl12_not_worse": bool(out["ssl12_P_minus_K_ci"][0] <= 0), "c0_d2": bool(out["c0_d2_vs_teacher"]["P"] <= 1.25)}
    print("SUMMARY", json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (ROOT / f"results/{TAG}/pf_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
