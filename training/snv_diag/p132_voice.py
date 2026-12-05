"""段 P132 step a(diag・results/snv_p132/prereg.yaml): いまある因果の信号の組み合わせで作る有声の読みを、教師の読み(harvest)と比べる。
    cd training && SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 uv run --no-sync python snv_diag/p132_voice.py
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent.parent
SR, H = 48000, 240
NV = ("cry_0", "laugh_0", "mixed_0", "moan_0", "pant_0", "scream_0", "sigh_0")


def cands(fn: np.ndarray, fv: np.ndarray, c: np.ndarray) -> dict:
    n = len(fn)
    L = np.empty(n)
    cur = c[0]
    for t in range(n):
        cur = max(c[t], cur - 0.03)
        L[t] = cur
    vs, vl = fn > 0, fv > 0
    out = {"strict": fn, "lenient": fv, "ep": np.where(~vl & vs, fn, fv)}
    g = {x: vl & (c >= L - x) for x in (20, 25, 30, 35)}
    for x, m in g.items():
        out[f"G{x}"] = np.where(m, fv, 0.0)
        out[f"U{x}"] = np.where(vs, fn, np.where(m, fv, 0.0))
    for N in (4, 8, 16, 32):
        last = -10 ** 6
        hm = np.zeros(n, bool)
        for t in range(n):
            if vs[t]:
                last = t
            hm[t] = vl[t] and (t - last) <= N
        out[f"H{N}"] = np.where(vs, fn, np.where(hm, fv, 0.0))
        out[f"H{N}G25"] = np.where(vs, fn, np.where(hm & g[25], fv, 0.0))
    return out


def job(a: tuple) -> tuple:
    import pyworld
    import torch

    torch.set_num_threads(1)
    import snv_f0v4 as V4
    import snv_p0_front as P

    kind, wav, npz = a
    x = librosa.load(wav, sr=SR, mono=True)[0].astype(np.float32)
    n = P.n_frames(len(x))
    x = x[: n * H]
    fn, fv, _ = V4.f0_dual_track(torch.from_numpy(x))
    fn, fv = fn.numpy(), fv.numpy()
    c = V4.short_c0(x, n, 20.0) * 10.0
    if npz:
        ft = np.load(npz)["f0"].astype(np.float32)
    else:
        f, _ = pyworld.harvest(x.astype(np.float64), SR, f0_floor=55.0, f0_ceil=500.0, frame_period=5.0)
        ft = f.astype(np.float32)
    m = min(n, len(ft))
    ft, c = ft[:m], c[:m]
    vt = ft > 0
    sil = ~vt & (c < c.max() - 40.0)
    act = ~vt & ~sil
    loud = vt & (c >= c.max() - 25.0)
    res = {}
    for name, f in cands(fn[:m], fv[:m], c).items():
        best = None
        for d in range(0, 5):
            fs = np.concatenate([f[d:], np.zeros(d, f.dtype)])
            v = fs > 0
            both = vt & v
            ce = np.abs(1200 * np.log2(np.maximum(fs[both], 1e-6) / ft[both]))
            r = (int((vt & ~v).sum()), int((sil & v).sum()), int((act & v).sum()), int((ce > 100).sum()), int(both.sum()), int((loud & ~v).sum()), int((ce > 500).sum()))
            agree = int((vt == v).sum()) - int((ce > 100).sum())
            if best is None or agree > best[0]:
                best = (agree, r)
        res[name] = best[1]
    return kind, int(vt.sum()), int(sil.sum()), int(act.sum()), res, int(loud.sum())


def main() -> None:
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    jobs = [("syn", str(ROOT / f"data/snv_e1/{v}/t{t:02d}.wav"), str(ROOT / f"data/snv_p122_feat/e1/{v}/t{t:02d}.npz")) for v in val for t in (5, 6)]
    jobs += [("nv", str(ROOT / f"data/snv_e1nv/{v}/{k}.wav"), str(ROOT / f"data/snv_p122_feat/e1nv/{v}/{k}.npz")) for v in val[::3] for k in NV if (ROOT / f"data/snv_e1nv/{v}/{k}.wav").exists()]
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    jobs += [("real", str(ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav"), "") for s in [q for q in man["speakers"] if q["split"] == "devA"][:16]]
    acc: dict = {}
    with ProcessPoolExecutor(int(os.environ.get("NW", "10"))) as ex:
        for kind, nv, ns, na, res, nl in ex.map(job, jobs, chunksize=2):
            a = acc.setdefault(kind, {"vt": 0, "sil": 0, "act": 0, "loud": 0, "c": {}})
            a["vt"] += nv
            a["loud"] += nl
            a["sil"] += ns
            a["act"] += na
            for k, r in res.items():
                a["c"][k] = [p + q for p, q in zip(a["c"].get(k, [0] * 7), r)]
    out: dict = {}
    for kind, a in acc.items():
        out[kind] = {k: {"miss": r[0] / max(1, a["vt"]), "false_sil": r[1] / max(1, a["sil"]), "false_act": r[2] / max(1, a["act"]), "gross": r[3] / max(1, r[4]), "miss_loud": r[5] / max(1, a["loud"]), "octave": r[6] / max(1, r[4])} for k, r in a["c"].items()}
        print(kind, "frames voiced / silent / active-unvoiced", a["vt"], a["sil"], a["act"])
        for k, r in out[kind].items():
            print(f"  {k:10s} miss {r['miss']:.3f}  false_sil {r['false_sil']:.3f}  false_act {r['false_act']:.3f}  gross {r['gross']:.3f}  miss_loud {r['miss_loud']:.3f}  octave {r['octave']:.3f}")
    s = out["syn"]
    b = s["strict"]
    out["pass"] = [k for k, r in s.items() if r["miss"] <= 0.10 and r["false_sil"] <= b["false_sil"] + 0.01 and r["false_act"] <= b["false_act"] + 0.05 and r["gross"] <= b["gross"] + 0.01 and out["nv"][k]["miss"] <= out["nv"]["strict"]["miss"]]
    print("PASS", out["pass"])
    (ROOT / "results/snv_p132/voice2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
