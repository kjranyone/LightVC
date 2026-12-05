"""段 P133 step q の関門: 追跡器(P133_CK)の話者ごとの倍 / 半分 / 粗い誤り。本物の男声 16 本と devA の 17〜76 番目。追跡器 t3 の値(results/snv_p133/guard.json の plain)と比べる。
    cd training && P133_CK=results/snv_p133_t5/last.pt P133_TAG=snv_p133_t5 SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_spk.py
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
CK, TAG = os.environ["P133_CK"], os.environ["P133_TAG"]


@torch.no_grad()
def main() -> None:
    M = D.load(CK)
    base = json.loads((ROOT / "results/snv_p133/guard.json").read_text())
    out: dict = {"real16": {}, "fresh": {}}
    for name, u, _ in W.sources():
        x = u["wav"]
        n = len(x) // H
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        loud = S.loud_of(x, h)
        os.environ.pop("SNV_F0V5", None)
        _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
        f4 = W.shift(fv4.numpy().astype(np.float64)[:n], -2)
        ok4 = (f4 > 0) & (np.abs(W.cents(f4, h)) <= 100.0)
        f, _, _ = S.read(M, x)
        r = G.rates(f, h, loud, 1)
        f5 = W.shift(np.pad(f, (0, max(0, n - len(f))))[:n], -1)
        r["up"] = float((loud & (f5 > 0) & (np.abs(W.cents(f5, h) - 1200.0) < 150.0) & ok4).sum() / max(1, loud.sum()))
        r["voiced"] = float((loud & (f5 > 0)).sum() / max(1, loud.sum()))
        r["t3"] = base["real16"][name]["plain"]
        out["real16"][name] = r
        print(name, json.dumps(r), flush=True)
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    for s in [q for q in man["speakers"] if q["split"] == "devA"][16:76]:
        x = librosa.load(str(ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav"), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x) // H
        x = x[: n * H]
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        loud = S.loud_of(x, h)
        f, _, _ = S.read(M, x)
        r = G.rates(f, h, loud, 1)
        f5 = W.shift(np.pad(f, (0, max(0, n - len(f))))[:n], -1)
        r["voiced"] = float((loud & (f5 > 0)).sum() / max(1, loud.sum()))
        r["t3"] = base["fresh"][s["speaker"][:8]]["plain"]
        out["fresh"][s["speaker"][:8]] = r
    allr = list(out["real16"].items()) + list(out["fresh"].items())
    fr = list(out["fresh"].values())
    out["summary"] = {"item8_up": out["real16"]["ear3"]["up"], "item8_up_t3": out["real16"]["ear3"]["t3"]["up"],
                      "speakers_up_any_ge_2pct": [(n, round(r["up_any"], 4), round(r["t3"]["up_any"], 4)) for n, r in allr if r["up_any"] >= 0.02],
                      "speakers_up_any_ge_2pct_t3": [(n, round(r["t3"]["up_any"], 4), round(r["up_any"], 4)) for n, r in allr if r["t3"]["up_any"] >= 0.02],
                      "fresh60_up_any_mean": float(np.mean([r["up_any"] for r in fr])), "fresh60_up_any_mean_t3": float(np.mean([r["t3"]["up_any"] for r in fr])),
                      "worst_down_increase": max((round(r["down"] - r["t3"]["down"], 4), n) for n, r in allr),
                      "fresh60_gross_mean": float(np.mean([r["gross"] for r in fr])), "fresh60_gross_mean_t3": float(np.mean([r["t3"]["gross"] for r in fr])),
                      "fresh60_down_mean": float(np.mean([r["down"] for r in fr])), "fresh60_down_mean_t3": float(np.mean([r["t3"]["down"] for r in fr])),
                      "fresh60_voiced_mean": float(np.mean([r["voiced"] for r in fr])), "real16_gross_mean": float(np.mean([r["gross"] for r in out["real16"].values()])), "real16_gross_mean_t3": float(np.mean([r["t3"]["gross"] for r in out["real16"].values()]))}
    print("summary", json.dumps(out["summary"], ensure_ascii=False, indent=1), flush=True)
    (ROOT / f"results/{TAG}/spk.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
