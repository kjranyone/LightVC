"""段 P132(diag): 追跡器の高さの外れを、音量の在るフレーム・有声の区間の内側 / 端で分ける(腕 t2・厳しい側・寛容な側)。
    cd training && SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 uv run --no-sync python snv_diag/p132_err.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pyworld
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import snv_f0v4 as V4
import train_snv_p132 as TP

ROOT, SR, H = TP.ROOT, TP.SR, TP.H
TAG = __import__("os").environ.get("P132_TAG", "snv_p132_t3")
EDGES = (20, 50, 100, 300, 500)


def main() -> None:
    dev = "cuda"
    st = torch.load(ROOT / f"results/{TAG}/last.pt", map_location="cpu", weights_only=False)
    M = TP.make(st["cfg"]["ch"], tuple(st["cfg"]["dil"]), True).to(dev).eval()
    M.load_state_dict(st["M"])
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    jobs = [("syn", ROOT / f"data/snv_e1/{v}/t05.wav", TP.TEACH / f"e1/{v}/t05.npz") for v in val[::2]]
    jobs += [("real", ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav", None) for s in [q for q in man["speakers"] if q["split"] == "devA"][:16]]
    acc: dict = {}
    for kind, wav, npz in jobs:
        x = librosa.load(str(wav), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x) // H
        x = x[: n * H]
        with torch.no_grad():
            z = TP.run(M, torch.from_numpy(x)[None].to(dev))
            fnet = TP.decode(z, 0.8)[0].cpu().numpy()
            sal = M.salience(TP.P.lowpass(torch.from_numpy(x)).float()[None].to(dev))[0].cpu().numpy()
        fn, fv, _ = V4.f0_dual_track(torch.from_numpy(x))
        ft = np.load(npz)["f0"].astype(np.float32) if npz else pyworld.harvest(x.astype(np.float64), SR, f0_floor=55.0, f0_ceil=500.0, frame_period=5.0)[0].astype(np.float32)
        c = V4.short_c0(x, n, 20.0) * 10.0
        m = min(n, len(ft))
        vt = ft[:m] > 0
        loud = vt & (c[:m] >= c[:m].max() - 25.0)
        inner = vt.copy()
        for d in range(1, 5):
            inner[d:] &= vt[:-d]
            inner[:-d] &= vt[d:]
        kb = np.clip(np.round(TP.BPO * np.log2(np.maximum(ft[:m], 1.0) / TP.FMIN)).astype(int), 0, TP.NBIN - 1)
        near = np.stack([sal[np.clip(kb + j, 0, TP.NBIN - 1), np.arange(m)] for j in range(-5, 6)], 0)
        fsal = TP.FMIN * 2 ** ((kb + near.argmax(0) - 5) / TP.BPO)
        for name, f in (("net", fnet), ("strict", fn.numpy()), ("lenient", fv.numpy()), ("salience_near_teacher", fsal)):
            for d in ((0, 1, 2, 3) if name != "salience_near_teacher" else (0, 1, 2)):
                fs = np.concatenate([f[d:m], np.zeros(d, np.float32)])
                for reg, mask in (("loud_inner", loud & inner), ("loud_edge", loud & ~inner), ("quiet", vt & ~loud)):
                    mm = mask & (fs > 0)
                    ce = np.abs(1200 * np.log2(np.maximum(fs[mm], 1e-6) / ft[:m][mm]))
                    a = acc.setdefault((kind, name, d, reg), {"n": 0, "h": np.zeros(len(EDGES) + 1, int), "tot": 0})
                    a["n"] += int(mm.sum())
                    a["tot"] += int(mask.sum())
                    a["h"] += np.histogram(ce, bins=(0,) + EDGES + (1e9,))[0]
    out = {}
    for (kind, name, d, reg), a in sorted(acc.items()):
        h = a["h"] / max(1, a["n"])
        out[f"{kind}|{name}|lag{d}|{reg}"] = {"frames": a["tot"], "voiced_by_tracker": a["n"] / max(1, a["tot"]), "gt100": float(h[3:].sum()), "gt500": float(h[5]), "lt20": float(h[0]), "20_50": float(h[1]), "50_100": float(h[2])}
    best = {}
    for k, r in out.items():
        kind, name, lag, reg = k.split("|")
        b = best.setdefault((kind, name, reg), (lag, r))
        if r["gt100"] < b[1]["gt100"]:
            best[(kind, name, reg)] = (lag, r)
    for (kind, name, reg), (lag, r) in sorted(best.items()):
        print(f"{kind:4s} {name:22s} {reg:10s} {lag} frames {r['frames']:6d} voiced {r['voiced_by_tracker']:.3f} >100c {r['gt100']:.3f} >500c {r['gt500']:.3f} <20c {r['lt20']:.3f} 20-50 {r['20_50']:.3f} 50-100 {r['50_100']:.3f}")
    (ROOT / f"results/{TAG}/err.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
