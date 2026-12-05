"""段 P133 step i の続き(diag): 本物の男声 16 本で、追跡器 v5 と製品の追跡 v4 の倍 / 半分の外れを基準の高さの帯ごとに数え、v5 が倍に読むフレームで正しい級に確率が残っているかと、学習の族の高さの分布を出す。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_oct.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

import p130_where as W
import snv_f0v4 as V4
import snv_f0v5 as V5
import train_snv_p132 as TP

P, ROOT = W.P, W.ROOT
CK = "results/snv_p132_t3/last.pt"
BANDS = ((0.0, 90.0), (90.0, 110.0), (110.0, 140.0), (140.0, 200.0), (200.0, 1e9))


def cls(f: np.ndarray, ref: np.ndarray) -> np.ndarray:
    ce = W.cents(f, ref)
    o = np.full(len(f), 4)
    o[np.abs(ce) <= 100.0] = 0
    o[np.abs(ce - 1200.0) < 150.0] = 1
    o[np.abs(ce + 1200.0) < 150.0] = 2
    o[f <= 0] = 3
    return o


@torch.no_grad()
def main() -> None:
    acc = {b: {"n4ok": 0, "v5_up": 0, "v5_down": 0, "v5_uv": 0, "v5_other": 0, "n5ok": 0, "v4_up": 0, "v4_down": 0, "v4_uv": 0, "v4_other": 0, "loud": 0} for b in BANDS}
    mass: list = []
    per: dict = {}
    for name, u, _ in W.sources():
        x = u["wav"]
        n = len(x) // P.H
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        c = V4.short_c0(x, n, 20.0)[:n] * 10.0
        loud = (h > 0) & (c >= c.max() - 25.0)
        os.environ.pop("SNV_F0V5", None)
        _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
        os.environ["SNV_F0V5"] = CK
        z = V5.logits(torch.from_numpy(x))
        os.environ.pop("SNV_F0V5", None)
        f5 = W.shift(TP.decode(z[None], 0.8)[0].numpy().astype(np.float64)[:n], -1)
        f4 = W.shift(fv4.numpy().astype(np.float64)[:n], -2)
        p = W.shift(torch.softmax(z[1:, :n].double(), 0).numpy().T, 0)
        p = np.concatenate([p[1:], p[-1:]], 0)
        c5, c4 = cls(f5, h), cls(f4, h)
        nm = ("ok", "up", "down", "uv", "other")
        per[name] = {"med_hz": float(np.median(h[loud])), "v5": {nm[i]: float(((c5 == i) & loud).sum() / loud.sum()) for i in range(5)}, "v4": {nm[i]: float(((c4 == i) & loud).sum() / loud.sum()) for i in range(5)}}
        print(name, json.dumps(per[name]), flush=True)
        for b in BANDS:
            m = loud & (h >= b[0]) & (h < b[1])
            a = acc[b]
            a["loud"] += int(m.sum())
            a["n4ok"] += int((m & (c4 == 0)).sum())
            a["n5ok"] += int((m & (c5 == 0)).sum())
            for i, q in ((1, "up"), (2, "down"), (3, "uv"), (4, "other")):
                a[f"v5_{q}"] += int((m & (c4 == 0) & (c5 == i)).sum())
                a[f"v4_{q}"] += int((m & (c5 == 0) & (c4 == i)).sum())
        up = np.flatnonzero(loud & (c4 == 0) & (c5 == 1))
        bt = np.clip(np.round(TP.BPO * np.log2(np.maximum(h, 1.0) / TP.FMIN)).astype(int), 0, TP.NBIN - 1)
        for t in up:
            lo, hi = max(0, bt[t] - 3), min(TP.NBIN, bt[t] + 4)
            mass.append(float(p[t, lo:hi].sum()))
    out = {"per": per, "bands": {}}
    for b, a in acc.items():
        out["bands"][f"{int(b[0])}-{int(min(b[1], 9999))}"] = {"loud": a["loud"], "v5_given_v4ok": {q: a[f"v5_{q}"] / max(1, a["n4ok"]) for q in ("up", "down", "uv", "other")}, "v4_given_v5ok": {q: a[f"v4_{q}"] / max(1, a["n5ok"]) for q in ("up", "down", "uv", "other")}}
    mass_a = np.array(mass)
    out["v5_up_mass_at_true_bin"] = {"n": len(mass), "median": float(np.median(mass_a)), "q25": float(np.quantile(mass_a, 0.25)), "q75": float(np.quantile(mass_a, 0.75)), "share_over_0.2": float((mass_a > 0.2).mean()), "share_over_0.05": float((mass_a > 0.05).mean())}
    fam: dict = {"m": [], "f": []}
    for d in sorted((ROOT / "data/snv_p122_feat/e1").iterdir()):
        f = np.concatenate([np.load(q)["f0"] for q in sorted(d.glob("t0[0-2].npz"))])
        fam["m" if d.name.startswith("em") else "f"].append(f[f > 0])
    for g, fs in fam.items():
        al = np.concatenate(fs)
        med = np.array([np.median(q) for q in fs])
        out[f"family_{g}"] = {"voices": len(fs), "share_frames": {f"{int(b[0])}-{int(min(b[1], 9999))}": float(((al >= b[0]) & (al < b[1])).mean()) for b in BANDS}, "median_of_voice_median": float(np.median(med)), "voices_median_below_110": int((med < 110).sum()), "voices_median_below_125": int((med < 125).sum())}
    print(json.dumps({k: q for k, q in out.items() if k != "per"}, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p133/oct.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
