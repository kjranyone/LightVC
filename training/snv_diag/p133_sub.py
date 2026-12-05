"""段 P133 step l(diag): 追跡器 t3 の復号に 1 オクターブ下の周期性の判定を足した読み。δ は学習の組の澄んだ声で決める。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_sub.py
"""
from __future__ import annotations

import json
import os

import librosa
import numpy as np
import torch

import p130_where as W
import p133_dec as D
import snv_f0v4 as V4
import train_snv_p132 as TP

P, ROOT = W.P, W.ROOT
SR, H = P.SR, P.H
THR, S_MIN, Q = 0.8, 0.85, 0.998
OCT = TP.BPO


def read(M: torch.nn.Module, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z, sal = D.read(M, x)
    f = TP.decode(z[None], THR)[0].numpy().astype(np.float64)
    k = torch.softmax(z[1:], 0).argmax(0).numpy()
    n = min(len(f), len(sal))
    return f[:n], k[:n], sal[:n]


def gap(k: np.ndarray, sal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, nb = sal.shape
    t = np.arange(n)
    hi = np.max([sal[t, np.clip(k + j, 0, nb - 1)] for j in range(-2, 3)], 0)
    lo = np.max([sal[t, np.clip(k - OCT + j, 0, nb - 1)] for j in range(-2, 3)], 0)
    ok = k >= OCT + 2
    return np.where(ok, lo - hi, -9.0), np.where(ok, lo, -9.0)


def fix(f: np.ndarray, k: np.ndarray, sal: np.ndarray, delta: float) -> np.ndarray:
    g, lo = gap(k, sal)
    return np.where((f > 0) & (lo >= S_MIN) & (g >= delta), f / 2.0, f)


def loud_of(x: np.ndarray, ft: np.ndarray) -> np.ndarray:
    c = V4.short_c0(x, len(x) // H, 20.0)[: len(ft)] * 10.0
    return (ft > 0) & (c >= c.max() - 25.0)


@torch.no_grad()
def main() -> None:
    M = D.load(D.CKS["t3"])
    sp = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())
    gs, tot = [], 0
    for v in sp["train"][::8]:
        p = TP.TEACH / f"e1/{v}/t03.npz"
        w = ROOT / f"data/snv_e1/{v}/t03.wav"
        if not (p.exists() and w.exists()):
            continue
        x = librosa.load(str(w), sr=SR, mono=True)[0].astype(np.float32)
        x = x[: (len(x) // H) * H]
        ft = np.load(p)["f0"].astype(np.float64)
        f, k, sal = read(M, x)
        m = min(len(f), len(ft))
        f, k, sal, ft = f[:m], k[:m], sal[:m], ft[:m]
        good = loud_of(x, ft) & (f > 0) & (np.abs(W.cents(f, ft)) <= 100.0)
        g, lo = gap(k, sal)
        gs.append(np.where(lo >= S_MIN, g, -9.0)[good])
        tot += int(good.sum())
    gs = np.concatenate(gs)
    delta = max(float(np.quantile(gs, Q)), 0.02)
    out: dict = {"delta": delta, "calib_frames": tot, "calib_q": {str(q): float(np.quantile(gs, q)) for q in (0.9, 0.99, 0.995, 0.998, 0.999)}, "real16": {}, "err": {}}
    print("delta", json.dumps({k: out[k] for k in ("delta", "calib_frames", "calib_q")}), flush=True)
    for name, u, _ in W.sources():
        x = u["wav"]
        n = len(x) // H
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        loud = loud_of(x, h)
        os.environ.pop("SNV_F0V5", None)
        _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
        f4 = W.shift(fv4.numpy().astype(np.float64)[:n], -2)
        ok4 = (f4 > 0) & (np.abs(W.cents(f4, h)) <= 100.0)
        f, k, sal = read(M, x)
        r: dict = {"loud": int(loud.sum())}
        for dk, fr in (("plain", f), ("sub", fix(f, k, sal, delta))):
            f5 = W.shift(np.pad(fr, (0, max(0, n - len(fr))))[:n], -1)
            ce = W.cents(f5, h)
            v = loud & (f5 > 0)
            r[dk] = {"up_share": float((v & (np.abs(ce - 1200.0) < 150.0) & ok4).sum() / max(1, loud.sum())), "up_any": float((v & (np.abs(ce - 1200.0) < 150.0)).sum() / max(1, loud.sum())), "down_share": float((v & (np.abs(ce + 1200.0) < 150.0)).sum() / max(1, loud.sum())), "gross_share": float((v & (np.abs(ce) > 100.0)).sum() / max(1, loud.sum()))}
        fx = W.shift(np.pad(f, (0, max(0, n - len(f))))[:n], -1)
        up = loud & (fx > 0) & (np.abs(W.cents(fx, h) - 1200.0) < 150.0)
        g, lo = gap(k, sal)
        gg = W.shift(np.pad(np.where(lo >= S_MIN, g, -9.0), (0, max(0, n - len(g))))[:n], -1)
        r["gap_at_up"] = {"n": int(up.sum()), "q": [float(np.quantile(gg[up], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]} if up.sum() else {}
        out["real16"][name] = r
        print(name, json.dumps(r), flush=True)
    val = sp["val"]
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    jobs = [("syn", ROOT / f"data/snv_e1/{v}/t05.wav", TP.TEACH / f"e1/{v}/t05.npz") for v in val[::2]]
    jobs += [("real", ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav", None) for s in [q for q in man["speakers"] if q["split"] == "devA"][:16]]
    acc: dict = {}
    dis = [0, 0]
    for kind, wav, npz in jobs:
        x = librosa.load(str(wav), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x) // H
        x = x[: n * H]
        ft = np.load(npz)["f0"].astype(np.float64) if npz else W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        f, k, sal = read(M, x)
        m = min(n, len(ft), len(f))
        ft = ft[:m]
        vt = ft > 0
        mask = loud_of(x, ft) & D.inner_of(vt)
        fs = {"plain": f[:m], "sub": fix(f, k, sal, delta)[:m]}
        for dk, fr in fs.items():
            acc.setdefault((kind, dk), []).append((fr, ft, mask))
        if kind == "syn":
            dis[0] += int((fs["plain"] > 0).sum())
            dis[1] += int((fs["plain"] != fs["sub"]).sum())
    for (kind, dk), rows in acc.items():
        best = None
        for d in range(0, 4):
            nm = nv = g1 = g5 = 0
            for fr, ft, mask in rows:
                fsh = np.concatenate([fr[d:], np.zeros(d)])
                mm = mask & (fsh > 0)
                ce = np.abs(W.cents(fsh[mm], ft[mm]))
                nm += int(mask.sum())
                nv += int(mm.sum())
                g1 += int((ce > 100).sum())
                g5 += int((ce > 500).sum())
            r = {"lag": d, "frames": nm, "voiced": nv / max(1, nm), "gt100": g1 / max(1, nv), "octave": g5 / max(1, nv)}
            if best is None or r["gt100"] < best["gt100"]:
                best = r
        out["err"][f"{kind}|{dk}"] = best
        print("err", kind, dk, json.dumps(best), flush=True)
    out["changed_share_syn"] = dis[1] / max(1, dis[0])
    print("changed", out["changed_share_syn"], flush=True)
    (ROOT / "results/snv_p133/sub.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
