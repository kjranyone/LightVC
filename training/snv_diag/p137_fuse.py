"""段 P137 step a(diag・描画なし): 製品の読み v4 と学習した追跡器 t3 の融合(F1 = v4 優先・F2 = t3 が主で v4 の倍のフレームだけ v4)の、話者ごとの倍 / 半分 / 粗い誤り・有声の率・無声での誤った有声。本物の男声 16 本と devA の 17〜76 番目。登録は results/snv_p137/prereg.yaml。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p137_fuse.py
"""
from __future__ import annotations

import json
import os

import librosa
import numpy as np
import torch

import p130_where as W
import p133_dec as D
import p133_guard as G
import p133_sub as S
import snv_f0v4 as V4

P, ROOT = W.P, W.ROOT
SR, H = P.SR, P.H
VAR = ("t3", "v4", "F1", "F2")


def one(M: torch.nn.Module, x: np.ndarray) -> dict:
    n = len(x) // H
    h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
    loud = S.loud_of(x, h)
    c = V4.short_c0(x, n, 20.0)[:n] * 10.0
    act_uv = (h <= 0) & (c >= c.max() - 25.0)
    os.environ.pop("SNV_F0V5", None)
    _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
    f4 = W.shift(np.pad(fv4.numpy().astype(np.float64), (0, max(0, n - len(fv4))))[:n], -2)
    f, _, _ = S.read(M, x)
    f5 = W.shift(np.pad(f, (0, max(0, n - len(f))))[:n], -1)
    both = (f4 > 0) & (f5 > 0)
    veto = both & (np.abs(W.cents(f5, f4) - 1200.0) < 150.0)
    fs = {"t3": f5, "v4": f4, "F1": np.where(f4 > 0, f4, f5), "F2": np.where(veto, f4, f5)}
    out: dict = {"loud": int(loud.sum()), "veto": float((veto & loud).sum() / max(1, loud.sum()))}
    for k, q in fs.items():
        r = G.rates(q, h, loud, 0)
        r["voiced"] = float((loud & (q > 0)).sum() / max(1, loud.sum()))
        r["false"] = float((act_uv & (q > 0)).sum() / max(1, act_uv.sum()))
        out[k] = r
    return out


@torch.no_grad()
def main() -> None:
    M = D.load(D.CKS["t3"])
    out: dict = {"real16": {}, "fresh": {}}
    for name, u, _ in W.sources():
        out["real16"][name] = one(M, u["wav"])
        print(name, json.dumps({k: {q: round(v, 4) for q, v in out["real16"][name][k].items()} for k in VAR}), flush=True)
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    for s in [q for q in man["speakers"] if q["split"] == "devA"][16:76]:
        x = librosa.load(str(ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav"), sr=SR, mono=True)[0].astype(np.float32)
        out["fresh"][s["speaker"][:8]] = one(M, x[: len(x) // H * H])
    allr = list(out["real16"].items()) + list(out["fresh"].items())
    fr = list(out["fresh"].values())
    summ: dict = {}
    for k in VAR:
        summ[k] = {"up_ge_2pct": [(n, round(r[k]["up_any"], 4)) for n, r in allr if r[k]["up_any"] >= 0.02], "ear3_up": round(out["real16"]["ear3"][k]["up_any"], 4),
                   "down_worst_increase_vs_t3": max((round(r[k]["down"] - r["t3"]["down"], 4), n) for n, r in allr),
                   "fresh60": {q: round(float(np.mean([r[k][q] for r in fr])), 4) for q in ("up_any", "down", "gross", "voiced", "false")},
                   "real16": {q: round(float(np.mean([r[k][q] for r in out["real16"].values()])), 4) for q in ("up_any", "down", "gross", "voiced", "false")},
                   "gross_worst_increase_vs_t3": max((round(r[k]["gross"] - r["t3"]["gross"], 4), n) for n, r in allr)}
    t3 = summ["t3"]
    for k in ("F1", "F2"):
        q = summ[k]
        q["lines"] = {"L1": bool(len(q["up_ge_2pct"]) <= 1 and q["ear3_up"] <= 0.015), "L2": bool(q["down_worst_increase_vs_t3"][0] <= 0.01), "L3": bool(q["fresh60"]["gross"] <= t3["fresh60"]["gross"] + 0.005),
                      "L4": bool(q["fresh60"]["voiced"] >= t3["fresh60"]["voiced"] - 0.01), "L5": bool(np.mean([r[k]["false"] for _, r in allr]) <= np.mean([r["t3"]["false"] for _, r in allr]) + 0.01)}
    out["summary"] = summ
    print("summary", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p137/fuse.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
