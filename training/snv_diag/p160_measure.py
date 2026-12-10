"""段 P160 step a の物差し(results/snv_p160/prereg.yaml・current/paper_snv.md 段 P160)。
演奏: A と X の MFCC の DTW の道の上で、両方が有声のフレームの高さ(半音)の相関 c_f0・音量の相関 c_e・道の対角からのずれ dev(ms)。
構造: ECAPA + LDA で 30 声の参照の中の 1 位 → hit_B・src_A。線 J_perf・J_time・J_id と分かれ道を書く。
    cd training && uv run --no-sync python snv_diag/p160_measure.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pyworld
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from snv_a0b_measure import proj
from snv_n0_measure import trim

ROOT = Path(__file__).resolve().parent.parent.parent
O = ROOT / "results/snv_p160"
NAMES = ["A_ind", "B_ind", "B100", "B090", "B080", "B070", "B060"]
TNAME = {"B100": 1.0, "B090": 0.9, "B080": 0.8, "B070": 0.7, "B060": 0.6}
SR = 16000
HOP = 80


def feats(p: str) -> dict:
    y = librosa.load(p, sr=SR, mono=True)[0].astype(np.float64)
    f0 = pyworld.harvest(y, SR, frame_period=5.0, f0_floor=60.0, f0_ceil=1000.0)[0]
    y32 = y.astype(np.float32)
    m = librosa.feature.mfcc(y=y32, sr=SR, n_mfcc=20, n_fft=400, hop_length=HOP, center=True)
    m = m - m.mean(1, keepdims=True)
    e = 20.0 * np.log10(librosa.feature.rms(y=y32, frame_length=400, hop_length=HOP, center=True)[0] + 1e-6)
    n = min(len(f0), m.shape[1], len(e))
    return {"f0": f0[:n], "m": m[:, :n], "e": e[:n], "y": y32}


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 20 or a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def perf(a: dict, x: dict) -> dict:
    wp = librosa.sequence.dtw(X=a["m"], Y=x["m"], metric="cosine")[1][::-1]
    i, j = wp[:, 0], wp[:, 1]
    na, nx = a["m"].shape[1], x["m"].shape[1]
    dev = float(np.mean(np.abs(j - i * (nx - 1) / max(na - 1, 1)))) * 1000.0 * HOP / SR
    fa, fx = a["f0"][i], x["f0"][j]
    v = (fa > 0) & (fx > 0)
    ea, ex = a["e"][i], x["e"][j]
    act = (ea > ea.max() - 40.0) & (ex > ex.max() - 40.0)
    return {"c_f0": corr(12.0 * np.log2(fa[v]), 12.0 * np.log2(fx[v])) if v.sum() >= 20 else float("nan"),
            "c_e": corr(ea[act], ex[act]), "dev": dev, "both_voiced": float(v.mean())}


def job(d: str) -> dict:
    dd = Path(d)
    a = feats(str(dd / "A.wav"))
    out = {"perf": {}}
    for nm in NAMES:
        out["perf"][nm] = perf(a, feats(str(dd / f"{nm}.wav")))
    return out


def main() -> int:
    plan = json.loads((O / "plan.json").read_text())
    voices, pairs = plan["voices"], plan["pairs"]
    dirs = [O / "wav" / f"{p['k']:02d}_{p['A']}_{p['B']}" for p in pairs]
    miss = [str(d) for d in dirs if not (d / "A_ind.wav").exists() or not (d / "B_ind.wav").exists()]
    assert not miss, miss[:3]
    with ProcessPoolExecutor(14) as ex:
        rs = list(ex.map(job, [str(d) for d in dirs]))
    from speechbrain.inference.speaker import EncoderClassifier
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ec = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ROOT / "training/hf_models/spkrec-ecapa"), run_opts={"device": dev})
    Tz = np.load(ROOT / "data/snv_e1_feat/ecapa_lda_T.npz")
    Tt = (Tz["mu"], Tz["scalings"])

    @torch.no_grad()
    def emb(y16: np.ndarray) -> np.ndarray:
        e = ec.encode_batch(torch.from_numpy(trim(y16)).float()[None].to(dev)).reshape(-1)
        return proj(torch.nn.functional.normalize(e, dim=0).cpu().numpy(), Tt)

    ld = lambda p: librosa.load(str(p), sr=SR, mono=True)[0].astype(np.float32)
    Er = {v: emb(np.concatenate([ld(ROOT / f"data/snv_e1/{v}/t0{j}.wav") for j in (0, 1, 2)])) for v in voices}
    top = lambda e: max(voices, key=lambda u: float(e @ Er[u]))
    for p, d, r in zip(pairs, dirs, rs):
        r["id"] = {nm: top(emb(ld(d / f"{nm}.wav"))) for nm in ["A"] + NAMES}
    g = np.random.default_rng(0)
    ci = lambda x: [round(float(np.quantile([x[g.integers(0, len(x), len(x))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
    arr = lambda nm, k: np.array([r["perf"][nm][k] for r in rs], np.float64)
    summ: dict = {}
    for nm in NAMES:
        cf, ce, dv = arr(nm, "c_f0"), arr(nm, "c_e"), arr(nm, "dev")
        hitB = float(np.mean([r["id"][nm] == p["B"] for p, r in zip(pairs, rs)]))
        srcA = float(np.mean([r["id"][nm] == p["A"] for p, r in zip(pairs, rs)]))
        summ[nm] = {"c_f0_med": round(float(np.nanmedian(cf)), 4), "c_e_med": round(float(np.nanmedian(ce)), 4), "dev_med_ms": round(float(np.median(dv)), 2),
                    "hit_B": round(hitB, 4), "src_A": round(srcA, 4), "both_voiced_med": round(float(np.median(arr(nm, "both_voiced"))), 3), "n_nan_c_f0": int(np.isnan(cf).sum())}
    summ["A_self_hit"] = round(float(np.mean([r["id"]["A"] == p["A"] for p, r in zip(pairs, rs)])), 4)
    lines: dict = {}
    base = arr("B_ind", "c_f0")
    for nm, tsw in TNAME.items():
        dd = arr(nm, "c_f0") - base
        ok = ~np.isnan(dd)
        lo_hi = ci(dd[ok])
        jp = (summ[nm]["c_f0_med"] - summ["B_ind"]["c_f0_med"] >= 0.15) and lo_hi[0] > 0.05
        jt = summ[nm]["dev_med_ms"] <= 10.0
        ji = summ[nm]["hit_B"] >= summ["B_ind"]["hit_B"] - 0.10 and summ[nm]["src_A"] <= summ["B_ind"]["src_A"] + 0.05
        lines[nm] = {"t": tsw, "d_c_f0_med": round(summ[nm]["c_f0_med"] - summ["B_ind"]["c_f0_med"], 4), "d_c_f0_mean_ci": lo_hi, "J_perf": bool(jp), "J_time": bool(jt), "J_id": bool(ji)}
    go = [nm for nm, q in lines.items() if q["J_perf"] and q["J_time"] and q["J_id"]]
    if go:
        branch, pick = "S_go", min(go, key=lambda nm: TNAME[nm])
    elif any(q["J_perf"] for q in lines.values()):
        branch, pick = "S_tie", None
    else:
        branch, pick = "S_none", None
    out = {"summary": summ, "lines": lines, "branch": branch, "pick": pick, "per_pair": [{"k": p["k"], "A": p["A"], "B": p["B"], **r} for p, r in zip(pairs, rs)]}
    (O / "measure.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"summary": summ, "lines": lines, "branch": branch, "pick": pick}, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
