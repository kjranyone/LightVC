"""段 P134 step d(diag): 製品の変換 K と教師の読みの写し T の間で、描画器に渡す条件を成分ごとに 1 つだけ差し替え、WavLM の対の隔たりの差をどの成分が運ぶかを測る。検証の女声 30 声・正解つきの対。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p134_swap.py
"""
from __future__ import annotations

import os

os.environ.setdefault("SNV_WIN_CAP_MS", "7.5")
os.environ.setdefault("SNV_W_YIN", "600")
os.environ.setdefault("SNV_TAU_UV", "500")
os.environ.setdefault("SNV_ENVC", "1")
os.environ.setdefault("SNV_ESM", "1")
os.environ.setdefault("SNV_WF16", "1")
os.environ.setdefault("SNV_KV16", "1")
os.environ.setdefault("SNV_FEAT", "data/snv_p_feat_v4")
os.environ.setdefault("SNV_RCK", "results/snv_p123_s/snap/ema_20k.pt")
os.environ["SNV_F0V4"] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pyworld
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import p134_make as MK
import p134_rule as R
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
COMP = {"c0": slice(0, 1), "lo": slice(1, 7), "mid": slice(7, 13), "hi": slice(13, 25), "per": slice(25, 29)}
NAMES = ("c0", "lo", "mid", "hi", "per", "f0v")
LY = (6, 12, 24)


def shift(a: np.ndarray, d: int) -> np.ndarray:
    return a if d == 0 else np.concatenate([np.repeat(a[..., :1], d, -1), a[..., :-d]], -1)


@torch.no_grad()
def main() -> None:
    gen = EV.load_gen()
    S = EV.Ens(MK.SYS["base"], gen)
    part = S.parts[0]
    d480 = getattr(gen, "delay", 240) == 480
    print("gen", {k: getattr(gen, k, None) for k in ("fast", "msub", "delay", "ylag")}, "f0_med", getattr(part, "f0_med", 0.0), flush=True)
    assert not (getattr(gen, "fast", 0) or getattr(gen, "msub", 0)) and not getattr(part, "f0_med", 0.0)
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    nv = int(os.environ.get("NV", "0"))
    voices = voices[:nv] if nv else voices
    rows: dict = {}
    for v in voices:
        xn = R.load("N", v)
        fn, _ = pyworld.harvest(xn.astype(np.float64), R.SR, f0_floor=70.0, f0_ceil=600.0, frame_period=5.0)
        cn = R.cpp(xn, 0, 4000, fn)[0]
        hn = ssl(xn)
        refs = [PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        st = S.structure("t" + v, refs)
        u = PE.raw_utt(MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav"))
        enr = [PE.raw_utt(MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
        k_st = float(12.0 * np.log2(med(refs) / med([part.prep(q) for q in enr])))
        wk, yo = S.convert(u, enr, st, k_st, with_y=True)
        src = part.prep(u)
        d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        f0t, per_t = d["f0"].astype(np.float32), d["per"]
        if d480:
            f0t, per_t = np.concatenate([f0t[:1], f0t[:-1]]), np.concatenate([per_t[:, :1], per_t[:, :-1]], 1)
        yt = T.to_y(d["env"], per_t, f0t)[:29].astype(np.float32)
        yk = yo[0, :29].float().cpu().numpy()
        f0k = (src["f0"] * 2 ** (k_st / 12)).astype(np.float32)
        n = min(yt.shape[1], yk.shape[1], len(f0t), len(f0k))
        act = yt[0, :n] > yt[0, :n].max() - 4.0
        lag = int(np.argmin([np.abs(shift(yt[0, :n], dd) - yk[0, :n])[act].mean() for dd in range(0, 5)]))
        A = {"K": {"y": yk[:, :n], "f0": f0k[:n]}, "T": {"y": shift(yt[:, :n], lag), "f0": shift(f0t[:n], lag)}}

        def draw(base: str, sw: str | None) -> np.ndarray:
            oth = "T" if base == "K" else "K"
            y = A[base]["y"].copy()
            f0 = A[base]["f0"]
            if sw in COMP:
                y[COMP[sw]] = A[oth]["y"][COMP[sw]]
            if sw == "f0v":
                f0 = A[oth]["f0"]
            ym = torch.from_numpy(np.ascontiguousarray(y))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            return np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), None, None), np.float32)

        def score(w: np.ndarray) -> dict:
            x = R.lag_align(w, xn)
            h = ssl(x)
            e = {}
            for l in LY:
                m = min(len(h[l]), len(hn[l]))
                p, q = h[l][:m], hn[l][:m]
                e[f"ssl{l}"] = float(1.0 - ((p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-9)).mean())
            e["cpp"] = R.cpp(x, 0, 4000)[0] - cn
            return e

        r: dict = {"lag": lag, "K_sys": score(np.asarray(wk, np.float32)), "K": score(draw("K", None)), "T": score(draw("T", None))}
        for c in NAMES:
            r[f"K>{c}"] = score(draw("K", c))
            r[f"T>{c}"] = score(draw("T", c))
        rows[v] = r
        for p in S.parts:
            p.pcache.clear()
        print(v, lag, json.dumps({a: round(e["ssl12"], 4) for a, e in r.items() if a != "lag"}), flush=True)
    summ: dict = {}
    col = lambda a, k: np.array([rows[v][a][k] for v in voices])
    for k in ("ssl6", "ssl12", "ssl24", "cpp"):
        e = {a: round(float(col(a, k).mean()), 4) for a in rows[voices[0]] if a != "lag"}
        if k != "cpp":
            den = col("K", k) - col("T", k)
            for c in NAMES:
                cl, op = col("K", k) - col(f"K>{c}", k), col(f"T>{c}", k) - col("T", k)
                e[f"close_{c}"] = [round(float(cl.mean() / den.mean()), 3), [round(q / float(den.mean()), 3) for q in R.boot(cl)]]
                e[f"open_{c}"] = [round(float(op.mean() / den.mean()), 3), [round(q / float(den.mean()), 3) for q in R.boot(op)]]
        summ[k] = e
        print("SUMMARY", k, json.dumps(e), flush=True)
    summ["lag_hist"] = np.bincount([rows[v]["lag"] for v in voices], minlength=5).tolist()
    print("lag_hist", summ["lag_hist"], flush=True)
    (ROOT / "results/snv_p134/swap.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
