"""段 P133 step k(diag): (a) 追跡器の復号に因果の連続性(教師の級の移りの事前分布)を足した読みの誤り、(b) 倍に読む仕組み(低域通過の後で第 2 倍音が単独で立つ形)が合成の族に在るか・狭い共鳴の山で作れるか。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_dec.py
"""
from __future__ import annotations

import json
import math
import os

import librosa
import numpy as np
import torch

import p130_where as W
import snv_f0v4 as V4
import train_snv_p132 as TP

P, ROOT = W.P, W.ROOT
SR, H = P.SR, P.H
THR = 0.8
CKS = {"t3": "results/snv_p132_t3/last.pt", "t4": "results/snv_p133_t4/last.pt"}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CORE = 12


def prior() -> dict:
    sp = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())
    hist = np.zeros(TP.NBIN, np.float64)
    for v in sp["train"][::4]:
        for j in (3, 4):
            p = TP.TEACH / f"e1/{v}/t0{j}.npz"
            if not p.exists():
                continue
            f = np.load(p)["f0"].astype(np.float64)
            m = (f[1:] > 0) & (f[:-1] > 0)
            d = np.abs(TP.BPO * np.log2(np.maximum(f[1:], 1.0) / np.maximum(f[:-1], 1.0)))[m]
            hist += np.bincount(np.clip(np.round(d).astype(int), 0, TP.NBIN - 1), minlength=TP.NBIN)
    tot = hist.sum()
    core = hist[: CORE + 1]
    s = float((core * np.arange(CORE + 1)).sum() / core.sum())
    return {"n": int(tot), "scale_bins": max(s, 0.25), "eps": float(hist[CORE + 1:].sum() / tot), "share_0": float(hist[0] / tot), "share_le2": float(hist[:3].sum() / tot)}


def decode_cont(z: torch.Tensor, pr: dict) -> np.ndarray:
    lp = torch.log_softmax(z[1:].double(), 0).numpy().T
    pv = torch.sigmoid(z[TP.V_ROW].double()).numpy()
    p = np.exp(lp)
    n, nb = lp.shape
    s = pr["scale_bins"]
    zn = 1.0 + 2.0 * sum(math.exp(-k / s) for k in range(1, nb))
    l_core, l_tail = math.log((1.0 - pr["eps"]) / zn), math.log(max(pr["eps"], 1e-12) / nb)
    out = np.zeros(n, np.float64)
    dist = np.abs(np.arange(nb)[:, None] - np.arange(nb)[None, :]) / s
    a = None
    for t in range(n):
        if pv[t] < THR:
            a = None
            continue
        if a is None:
            a = lp[t].copy()
        else:
            m = (a[None, :] - dist).max(1)
            a = lp[t] + np.maximum(m + l_core, a.max() + l_tail)
            a -= a.max()
        k = int(a.argmax())
        lo, hi = max(0, k - 3), min(nb, k + 4)
        w = p[t, lo:hi]
        out[t] = TP.FMIN * 2.0 ** (float((w * np.arange(lo, hi)).sum() / max(w.sum(), 1e-12)) / TP.BPO)
    return out


def peak(x: np.ndarray, g: np.random.Generator) -> np.ndarray:
    from scipy.signal import lfilter
    fc = float(np.exp(g.uniform(math.log(120.0), math.log(450.0))))
    gain, q = float(g.uniform(12.0, 24.0)), float(np.exp(g.uniform(math.log(3.0), math.log(10.0))))
    A, w0 = 10.0 ** (gain / 40.0), 2.0 * math.pi * fc / SR
    al = math.sin(w0) / (2.0 * q)
    b = np.array([1.0 + al * A, -2.0 * math.cos(w0), 1.0 - al * A])
    a = np.array([1.0 + al / A, -2.0 * math.cos(w0), 1.0 - al / A])
    y = lfilter(b / a[0], a / a[0], x.astype(np.float64))
    return (y * (np.sqrt((x.astype(np.float64) ** 2).mean()) / (np.sqrt((y ** 2).mean()) + 1e-12))).astype(np.float32)


def load(ck: str) -> torch.nn.Module:
    st = torch.load(ROOT / ck, map_location="cpu", weights_only=False)
    M = TP.make(st["cfg"]["ch"], tuple(st["cfg"]["dil"]), bool(st["cfg"].get("pin"))).to(DEV).eval()
    M.load_state_dict(st["M"])
    return M


def read(M: torch.nn.Module, x: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    xt = torch.from_numpy(x)[None].to(DEV)
    z = TP.run(M, xt)[0].cpu()
    sal = M.salience(P.lowpass(torch.from_numpy(x)).float()[None].to(DEV))[0].cpu().numpy().T
    return z, sal


def sal_pair(sal: np.ndarray, h: np.ndarray, m: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.flatnonzero(m)
    bt = np.clip(np.round(TP.BPO * np.log2(np.maximum(h, 1.0) / TP.FMIN)).astype(int), 0, TP.NBIN - 1)
    ts = np.clip(idx + lag, 0, len(sal) - 1)
    s1 = np.array([sal[t, max(0, bt[i] - 2): bt[i] + 3].max() for i, t in zip(idx, ts)])
    s2 = np.array([sal[t, min(TP.NBIN - 1, bt[i] + 58): min(TP.NBIN, bt[i] + 63)].max() for i, t in zip(idx, ts)])
    return s1, s2


def harm_profile(x: np.ndarray, idx: np.ndarray, h: np.ndarray) -> list[float]:
    n = 4096
    rows = []
    for t in idx[:: max(1, len(idx) // 200)]:
        e = (t + 1) * H
        s = x[max(0, e - n): e]
        S = np.abs(np.fft.rfft(np.pad(s, (n - len(s), 0)) * np.hanning(n)))
        pk = lambda f: float(S[max(1, int(round(f * n / SR)) - 1): int(round(f * n / SR)) + 2].max())
        v = np.array([pk(k * h[t]) for k in range(1, 9)]) + 1e-9
        rows.append(20 * np.log10(v / v.max()))
    return [float(q) for q in np.median(np.array(rows), 0)] if rows else []


def inner_of(vt: np.ndarray) -> np.ndarray:
    inner = vt.copy()
    for d in range(1, 5):
        inner[d:] &= vt[:-d]
        inner[:-d] &= vt[d:]
    return inner


@torch.no_grad()
def main() -> None:
    pr = prior()
    print("prior", json.dumps(pr), flush=True)
    nets = {k: load(v) for k, v in CKS.items()}
    out: dict = {"prior": pr, "real16": {}, "err": {}, "mech": {}}
    dec = {"plain": lambda z: TP.decode(z[None], THR)[0].numpy().astype(np.float64), "cont": lambda z: decode_cont(z, pr)}
    for name, u, _ in W.sources():
        x = u["wav"]
        n = len(x) // H
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        c = V4.short_c0(x, n, 20.0)[:n] * 10.0
        loud = (h > 0) & (c >= c.max() - 25.0)
        os.environ.pop("SNV_F0V5", None)
        _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
        f4 = W.shift(fv4.numpy().astype(np.float64)[:n], -2)
        ok4 = (f4 > 0) & (np.abs(W.cents(f4, h)) <= 100.0)
        r: dict = {"loud": int(loud.sum()), "sec": n / 200.0}
        for tk, M in nets.items():
            z, sal = read(M, x)
            for dk, fn in dec.items():
                f5 = W.shift(fn(z)[:n], -1)
                ce = W.cents(f5, h)
                up = loud & (f5 > 0) & (np.abs(ce - 1200.0) < 150.0) & ok4
                a, b = f5[:-1], f5[1:]
                mj = (a > 0) & (b > 0)
                runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], up.astype(np.int8), [0]])) != 0))[::2]
                r[f"{tk}_{dk}"] = {"up_share": float(up.sum() / max(1, loud.sum())), "down_share": float((loud & (f5 > 0) & (np.abs(ce + 1200.0) < 150.0)).sum() / max(1, loud.sum())), "gross_share": float((loud & (f5 > 0) & (np.abs(ce) > 100.0)).sum() / max(1, loud.sum())), "jumps_per_s": float((np.abs(W.cents(b, a))[mj] > 600.0).sum() / (n / 200.0)), "up_run_median": float(np.median(runs)) if len(runs) else 0.0, "up_runs": int(len(runs))}
            if tk == "t3":
                f5 = W.shift(dec["plain"](z)[:n], -1)
                ce = W.cents(f5, h)
                up = loud & (f5 > 0) & (np.abs(ce - 1200.0) < 150.0)
                okf = loud & (f5 > 0) & (np.abs(ce) <= 100.0)
                s1, s2 = sal_pair(sal, h, loud, 1)
                r["mech"] = {"share_double_sal": float(((s2 >= 0.75) & (s1 >= 0.85)).mean()), "harm_up_db": harm_profile(x, np.flatnonzero(up), h), "harm_ok_db": harm_profile(x, np.flatnonzero(okf), h)}
        out["real16"][name] = r
        print(name, json.dumps(r), flush=True)
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    jobs = [("syn", ROOT / f"data/snv_e1/{v}/t05.wav", TP.TEACH / f"e1/{v}/t05.npz") for v in val[::2]]
    jobs += [("real", ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav", None) for s in [q for q in man["speakers"] if q["split"] == "devA"][:16]]
    acc: dict = {}
    dis = {"n": 0, "gt100": 0}
    for kind, wav, npz in jobs:
        x = librosa.load(str(wav), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x) // H
        x = x[: n * H]
        ft = np.load(npz)["f0"].astype(np.float64) if npz else W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        m = min(n, len(ft))
        ft = ft[:m]
        c = V4.short_c0(x, n, 20.0)[:m] * 10.0
        vt = ft > 0
        mask = vt & (c >= c.max() - 25.0) & inner_of(vt)
        for tk, M in nets.items():
            z, _ = read(M, x)
            fs = {dk: fn(z)[:m] for dk, fn in dec.items()}
            for dk, f in fs.items():
                acc.setdefault((kind, tk, dk), []).append((f, ft, mask))
            if tk == "t3" and kind == "syn":
                both = (fs["plain"] > 0) & (fs["cont"] > 0)
                dis["n"] += int(both.sum())
                dis["gt100"] += int((np.abs(W.cents(fs["plain"][both], fs["cont"][both])) > 100.0).sum())
    for (kind, tk, dk), rows in acc.items():
        best = None
        for d in range(0, 4):
            nm = nv = g1 = g5 = 0
            for f, ft, mask in rows:
                fsh = np.concatenate([f[d:], np.zeros(d)])
                mm = mask & (fsh > 0)
                ce = np.abs(W.cents(fsh[mm], ft[mm]))
                nm += int(mask.sum())
                nv += int(mm.sum())
                g1 += int((ce > 100).sum())
                g5 += int((ce > 500).sum())
            r = {"lag": d, "frames": nm, "voiced": nv / max(1, nm), "gt100": g1 / max(1, nv), "octave": g5 / max(1, nv)}
            if best is None or r["gt100"] < best["gt100"]:
                best = r
        out["err"][f"{kind}|{tk}|{dk}"] = best
        print("err", kind, tk, dk, json.dumps(best), flush=True)
    out["disagree_t3_plain_vs_cont_syn"] = dis["gt100"] / max(1, dis["n"])
    print("disagree", out["disagree_t3_plain_vs_cont_syn"], flush=True)
    males = [v for v in val if v.startswith("em")]
    g = np.random.default_rng(1335)
    mech: dict = {k: {"n": 0, "hit": 0, "loud": 0, "up": 0} for k in ("clean", "lowcut", "peak")}
    for v in males:
        x0 = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x0) // H
        x0 = x0[: n * H]
        ft = np.load(TP.TEACH / f"e1/{v}/t05.npz")["f0"].astype(np.float64)
        m = min(n, len(ft))
        ft = ft[:m]
        c = V4.short_c0(x0, n, 20.0)[:m] * 10.0
        loud = (ft > 0) & (c >= c.max() - 25.0)
        for k in mech:
            reps = 1 if k == "clean" else 3
            for _ in range(reps):
                x = x0 if k == "clean" else (TP.lowcut(x0, g) if k == "lowcut" else peak(x0, g))
                z, sal = read(nets["t3"], x)
                s1, s2 = sal_pair(sal[:m], ft, loud, 0)
                f5 = dec["plain"](z)[:m]
                ce = W.cents(f5, ft)
                mech[k]["n"] += len(s1)
                mech[k]["hit"] += int(((s2 >= 0.75) & (s1 >= 0.85)).sum())
                mech[k]["loud"] += int(loud.sum())
                mech[k]["up"] += int((loud & (f5 > 0) & (np.abs(ce - 1200.0) < 150.0)).sum())
    out["mech"] = {k: {"share_double_sal": r["hit"] / max(1, r["n"]), "t3_up_share": r["up"] / max(1, r["loud"]), "frames": r["loud"]} for k, r in mech.items()}
    print("mech", json.dumps(out["mech"]), flush=True)
    (ROOT / "results/snv_p133/dec.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
