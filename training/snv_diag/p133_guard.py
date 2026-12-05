"""段 P133 step o(diag): 追跡器 t3 の復号に、有声の島の途中の 1 オクターブ上への跳びだけを見る番を足した読み。本物の男声 16 本・devA の未使用の 60 人・合成の検証の声(普通の発話と音素の無い発声)。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_guard.py
"""
from __future__ import annotations

import json
import os

import librosa
import numpy as np
import torch

import p130_where as W
import p133_dec as D
import p133_sub as S
import snv_f0v4 as V4
import train_snv_p132 as TP

P, ROOT = W.P, W.ROOT
SR, H = P.SR, P.H
OCT, S_MIN, D_IN, D_HOLD, JUMP = TP.BPO, 0.85, 0.02, 0.0, (48, 72)
NV = ("scream_0", "laugh_0", "moan_0")


def guard(f: np.ndarray, k: np.ndarray, sal: np.ndarray) -> np.ndarray:
    out = f.copy()
    nb = sal.shape[1]
    prev, hold = -1, False
    for t in range(len(f)):
        if f[t] <= 0:
            prev, hold = -1, False
            continue
        kb = int(k[t])
        if prev >= 0 and JUMP[0] <= kb - prev <= JUMP[1] and kb >= OCT + 2:
            lo = float(sal[t, kb - OCT - 2: kb - OCT + 3].max())
            hi = float(sal[t, max(0, kb - 2): min(nb, kb + 3)].max())
            if lo >= S_MIN and lo - hi >= (D_HOLD if hold else D_IN):
                out[t] = f[t] / 2.0
                prev, hold = kb - OCT, True
                continue
        prev, hold = kb, False
    return out


def rates(f: np.ndarray, h: np.ndarray, loud: np.ndarray, lag: int) -> dict:
    n = len(h)
    f5 = W.shift(np.pad(f, (0, max(0, n - len(f))))[:n], -lag) if lag else np.pad(f, (0, max(0, n - len(f))))[:n]
    ce = W.cents(f5, h)
    v = loud & (f5 > 0)
    L = max(1, int(loud.sum()))
    return {"up_any": float((v & (np.abs(ce - 1200.0) < 150.0)).sum() / L), "down": float((v & (np.abs(ce + 1200.0) < 150.0)).sum() / L), "gross": float((v & (np.abs(ce) > 100.0)).sum() / L)}


@torch.no_grad()
def main() -> None:
    M = D.load(D.CKS["t3"])
    out: dict = {"real16": {}, "fresh": {}, "err": {}, "nv": {}}
    for name, u, _ in W.sources():
        x = u["wav"]
        n = len(x) // H
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        loud = S.loud_of(x, h)
        os.environ.pop("SNV_F0V5", None)
        _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
        f4 = W.shift(fv4.numpy().astype(np.float64)[:n], -2)
        ok4 = (f4 > 0) & (np.abs(W.cents(f4, h)) <= 100.0)
        f, k, sal = S.read(M, x)
        r: dict = {"loud": int(loud.sum())}
        for dk, fr in (("plain", f), ("guard", guard(f, k, sal))):
            r[dk] = rates(fr, h, loud, 1)
            f5 = W.shift(np.pad(fr, (0, max(0, n - len(fr))))[:n], -1)
            r[dk]["up"] = float((loud & (f5 > 0) & (np.abs(W.cents(f5, h) - 1200.0) < 150.0) & ok4).sum() / max(1, loud.sum()))
        out["real16"][name] = r
        print(name, json.dumps(r), flush=True)
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    devA = [q for q in man["speakers"] if q["split"] == "devA"]
    for s in devA[16:76]:
        x = librosa.load(str(ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav"), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x) // H
        x = x[: n * H]
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        loud = S.loud_of(x, h)
        f, k, sal = S.read(M, x)
        r = {"loud": int(loud.sum()), "plain": rates(f, h, loud, 1), "guard": rates(guard(f, k, sal), h, loud, 1)}
        out["fresh"][s["speaker"][:8]] = r
        print("fresh", s["speaker"][:8], json.dumps(r), flush=True)
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    jobs = [("syn", ROOT / f"data/snv_e1/{v}/t05.wav", TP.TEACH / f"e1/{v}/t05.npz") for v in val[::2]]
    jobs += [("real", ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav", None) for s in devA[:16]]
    jobs += [("nv", ROOT / f"data/snv_e1nv/{v}/{q}.wav", TP.TEACH / f"e1nv/{v}/{q}.npz") for v in val[::2] for q in NV]
    acc: dict = {}
    dis: dict = {}
    for kind, wav, npz in jobs:
        if not wav.exists() or (npz is not None and not npz.exists()):
            continue
        x = librosa.load(str(wav), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x) // H
        x = x[: n * H]
        ft = np.load(npz)["f0"].astype(np.float64) if npz else W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        f, k, sal = S.read(M, x)
        m = min(n, len(ft), len(f))
        ft = ft[:m]
        loud = S.loud_of(x, ft)
        mask = loud & D.inner_of(ft > 0)
        fs = {"plain": f[:m], "guard": guard(f, k, sal)[:m]}
        for dk, fr in fs.items():
            acc.setdefault((kind, dk), []).append((fr, ft, mask))
        d = dis.setdefault(kind, {"voiced": 0, "changed": 0, "good": 0, "good2bad": 0, "bad2good": 0})
        lag = 0 if kind != "real" else 1
        a, b = (np.concatenate([q[lag:], np.zeros(lag)]) for q in (fs["plain"], fs["guard"]))
        g0, g1 = (loud & (q > 0) & (np.abs(W.cents(q, ft)) <= 100.0) for q in (a, b))
        d["voiced"] += int((a > 0).sum())
        d["changed"] += int((a != b).sum())
        d["good"] += int(g0.sum())
        d["good2bad"] += int((g0 & ~g1).sum())
        d["bad2good"] += int((~g0 & g1).sum())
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
    out["changes"] = {k: d | {"changed_share": d["changed"] / max(1, d["voiced"]), "good2bad_share": d["good2bad"] / max(1, d["good"])} for k, d in dis.items()}
    print("changes", json.dumps(out["changes"]), flush=True)
    allr = list(out["real16"].items()) + list(out["fresh"].items())
    out["summary"] = {"item8_up": out["real16"]["ear3"]["guard"]["up"], "worst_down_increase": max((r["guard"]["down"] - r["plain"]["down"], n) for n, r in allr), "worst_gross_increase": max((r["guard"]["gross"] - r["plain"]["gross"], n) for n, r in allr),
                      "fresh_up_ge_2pct_plain": [(n, round(r["plain"]["up_any"], 4), round(r["guard"]["up_any"], 4)) for n, r in out["fresh"].items() if r["plain"]["up_any"] >= 0.02], "fresh_n": len(out["fresh"]),
                      "fresh_up_mean": [float(np.mean([r[a]["up_any"] for r in out["fresh"].values()])) for a in ("plain", "guard")], "fresh_down_mean": [float(np.mean([r[a]["down"] for r in out["fresh"].values()])) for a in ("plain", "guard")], "fresh_gross_mean": [float(np.mean([r[a]["gross"] for r in out["fresh"].values()])) for a in ("plain", "guard")]}
    print("summary", json.dumps(out["summary"], ensure_ascii=False), flush=True)
    (ROOT / "results/snv_p133/guard.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
