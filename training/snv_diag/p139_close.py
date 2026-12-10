"""段 P138 step e(diag): results/snv_p134/wav/<腕>/<声>.wav を WavLM-large の 6 / 12 層のフレシェ距離で元の音 N と比べ、製品の変換 K = 0・教師の読みの写し T = 1 の縮みを出す。登録は results/snv_p138/prereg.yaml。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p139_close.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_swap as SW

R, ROOT = SW.R, SW.ROOT
W = ROOT / "results/snv_p134/wav"
LY = (6, 12)
ARMS = tuple(os.environ.get("P142_ARMS", "N,K,T,K133,K138C,K138F,K138R").split(","))


def main() -> None:
    voices = sorted(p.stem for p in (W / "N").glob("*.wav"))
    arms = [a for a in ARMS if all((W / a / f"{v}.wav").exists() for v in voices)]
    ssl = R.Ssl()
    pool: dict = {l: {a: [] for a in arms} for l in LY}
    pair: dict = {a: [] for a in arms if a != "N"}
    for v in voices:
        xn = sf.read(W / "N" / f"{v}.wav", dtype="float32")[0]
        hn = ssl(xn)
        for a in arms:
            w = xn if a == "N" else sf.read(W / a / f"{v}.wav", dtype="float32")[0]
            h = hn if a == "N" else ssl(w)
            for l in LY:
                pool[l][a].append(h[l][::2])
            if a != "N":
                hp = ssl(R.lag_align(w, xn))[12]
                m = min(len(hp), len(hn[12]))
                pair[a].append(float(1.0 - ((hp[:m] * hn[12][:m]).sum(1) / (np.linalg.norm(hp[:m], axis=1) * np.linalg.norm(hn[12][:m], axis=1) + 1e-9)).mean()))
        print(v, {a: round(pair[a][-1], 4) for a in pair}, flush=True)
    g = np.random.default_rng(0)
    test = [a for a in arms if a not in ("N", "K", "T")]
    out: dict = {"voices": len(voices), "ssl12_paired": {a: round(float(np.mean(q)), 4) for a, q in pair.items()}}
    ref = os.environ.get("P139_PAIR_REF")
    if ref and ref in pair:
        gp = np.random.default_rng(1)
        for a2 in pair:
            if a2 in (ref, "T", "K"):
                continue
            d = np.array(pair[a2]) - np.array(pair[ref])
            bs = np.array([d[gp.integers(0, len(d), len(d))].mean() for _ in range(4000)])
            out[f"paired_{a2}_minus_{ref}"] = {"diff": round(float(d.mean()), 4), "se": round(float(bs.std()), 4), "ci": [round(float(np.quantile(bs, q)), 4) for q in (0.025, 0.975)], "voices_better": int((d < 0).sum())}
    gq = np.random.default_rng(2)
    for ab in filter(None, os.environ.get("P139_PAIRS", "").split(",")):
        a2, r2 = ab.split(":")
        if a2 in pair and r2 in pair:
            d = np.array(pair[a2]) - np.array(pair[r2])
            bq = np.array([d[gq.integers(0, len(d), len(d))].mean() for _ in range(4000)])
            out[f"paired_{a2}_minus_{r2}"] = {"diff": round(float(d.mean()), 4), "se": round(float(bq.std()), 4), "ci": [round(float(np.quantile(bq, q)), 4) for q in (0.025, 0.975)], "voices_better": int((d < 0).sum())}
    out["pair_by_voice"] = {a: [round(q, 5) for q in pair[a]] for a in pair}
    val: dict = {a: [] for a in test}
    bs: dict = {a: [] for a in test}
    for l in LY:
        pc = PCA(64, random_state=0).fit(np.concatenate(pool[l]["N"]))
        z = {a: [pc.transform(x) for x in pool[l][a]] for a in arms}
        fd = {a: R.frechet(np.concatenate(z[a]), np.concatenate(z["N"])) for a in arms if a != "N"}
        out[f"fd{l}"] = {a: round(q, 2) for a, q in fd.items()}
        cur: dict = {a: [] for a in test}
        for a in test:
            val[a].append((fd["K"] - fd[a]) / (fd["K"] - fd["T"]))
        for _ in range(200):
            ix = g.integers(0, len(voices), len(voices))
            zz = {a: np.concatenate([z[a][i] for i in ix]) for a in arms}
            f2 = {a: R.frechet(zz[a], zz["N"]) for a in arms if a != "N"}
            for a in test:
                cur[a].append((f2["K"] - f2[a]) / (f2["K"] - f2["T"]))
        for a in test:
            bs[a].append(np.array(cur[a]))
    out["fd_close"] = {a: {"value": round(float(np.mean(val[a])), 3), "by_layer": [round(float(q), 3) for q in val[a]], "ci": [round(float(np.quantile((bs[a][0] + bs[a][1]) / 2, q)), 3) for q in (0.025, 0.975)]} for a in test}
    for a, b in (("K138F", "K133"), ("K138R", "K138F"), ("K138F", "K138C")) + tuple((q, "K142_ABE") for q in test if q.startswith("K142_") and q != "K142_ABE") + (("K143_K64A", "K142_A"),):
        if a in test and b in test:
            d = (bs[a][0] + bs[a][1]) / 2 - (bs[b][0] + bs[b][1]) / 2
            out[f"{a}_minus_{b}"] = {"value": round(out["fd_close"][a]["value"] - out["fd_close"][b]["value"], 3), "ci": [round(float(np.quantile(d, q)), 3) for q in (0.025, 0.975)]}
    print("SUMMARY", json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (ROOT / os.environ.get("P139_CLOSE_OUT", "results/snv_p138/close.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
