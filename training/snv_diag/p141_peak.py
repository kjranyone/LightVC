"""段 P141 step a(diag・学習なし): 追跡器 t5 が有声と読むフレームのうち、基準が無声と読むフレームと跳びのフレームを、高さの事後分布の尖り m7(最大の級の ± 3 級の質量)で見分けられるか。閾は合成の検証の声だけで決める。登録は results/snv_p141/prereg.yaml。
    cd training && SNV_DEV=cpu CUDA_VISIBLE_DEVICES= SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V5=results/snv_p133_t5/last.pt uv run --no-sync python snv_diag/p141_peak.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p133_item8 as I8
import snv_f0v5 as F5
import train_snv_p132 as TP

W, V4, P = I8.W, I8.V4, I8.P
ROOT = Path(__file__).resolve().parents[2]
SR, H = P.SR, P.H
THR = 0.8


def read(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = F5.logits(torch.from_numpy(x))
    f = TP.decode(z[None], THR)[0].numpy().astype(np.float64)
    pr = torch.softmax(z[1:].double(), 0).numpy()
    k = pr.argmax(0)
    m7 = np.array([pr[max(0, q - 3): q + 4, t].sum() for t, q in enumerate(k)])
    return f, torch.sigmoid(z[TP.V_ROW].double()).numpy(), m7


def frames(x: np.ndarray, ref: np.ndarray) -> dict:
    n = len(x) // H
    f, pv, m7 = read(x)
    f, m7 = np.r_[f[1:], 0.0][:n], np.r_[m7[1:], 0.0][:n]
    f, m7 = np.pad(f, (0, max(0, n - len(f))))[:n], np.pad(m7, (0, max(0, n - len(m7))))[:n]
    c = V4.short_c0(x, n, 20.0)[:n] * 10.0
    act = c >= c.max() - 25.0
    return {"f": f, "m7": m7, "ref": ref[:n], "act": act}


def auc(a: np.ndarray, b: np.ndarray) -> float:
    r = np.argsort(np.argsort(np.r_[a, b])) + 1.0
    return float((r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / max(1, len(a) * len(b)))


def rates(fs: list[dict], tau: float) -> dict:
    v = nj = pairs = fv = loud = miss = gross = 0
    for d in fs:
        f = np.where(d["m7"] >= tau, d["f"], 0.0)
        own, rv = f > 0, d["ref"] > 0
        L = rv & d["act"]
        v += int(own.sum())
        fv += int((own & ~rv).sum())
        loud += int(L.sum())
        miss += int((L & ~own).sum())
        ce = np.abs(1200.0 * np.log2(np.maximum(f, 1.0) / np.maximum(d["ref"], 1.0)))
        gross += int((L & own & (ce > 100)).sum())
        pr = own[1:] & own[:-1] & L[1:] & L[:-1]
        pairs += int(pr.sum())
        nj += int((pr & (np.abs(np.diff(np.log2(np.maximum(f, 1.0)))) > 0.4)).sum())
    return {"false_voiced_share": round(fv / max(1, v), 4), "jumps_per_s_loud": round(nj / max(1, pairs) * 200, 2), "miss_loud": round(miss / max(1, loud), 4), "gross_loud": round(gross / max(1, loud), 4)}


def main() -> None:
    lw = lambda p: librosa.load(str(p), sr=SR, mono=True)[0].astype(np.float32)
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    syn = []
    for v in val:
        x = lw(ROOT / f"data/snv_e1/{v}/t05.wav")
        x = x[: P.n_frames(len(x)) * H]
        ft = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")["f0"].astype(np.float64)
        syn.append(frames(x, np.pad(ft, (0, max(0, len(x) // H - len(ft))))))
    good = np.concatenate([d["m7"][(d["ref"] > 0) & d["act"] & (d["f"] > 0)] for d in syn])
    tau = float(np.quantile(good, 0.01))
    print("syn frames", len(good), "tau", round(tau, 4), "quantiles", np.round(np.quantile(good, [0.001, 0.01, 0.05, 0.5]), 4), flush=True)
    real4 = []
    for sp in I8.SPS:
        x = np.fromfile(I8.IN / sp / "in.f32", np.float32)
        x = x[: P.n_frames(len(x)) * H]
        real4.append(frames(x, W.harvest(x, 55.0, 500.0, len(x) // H).astype(np.float64)))
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    dev = []
    for s in [q for q in man["speakers"] if q["split"] == "devA"][16:76]:
        x = lw(ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav")
        x = x[: P.n_frames(len(x)) * H]
        dev.append(frames(x, W.harvest(x, 55.0, 500.0, len(x) // H).astype(np.float64)))

    def classes(fs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        g, b = [], []
        for d in fs:
            own, rv = d["f"] > 0, d["ref"] > 0
            ce = np.abs(1200.0 * np.log2(np.maximum(d["f"], 1.0) / np.maximum(d["ref"], 1.0)))
            jp = np.zeros(len(own), bool)
            pr = own[1:] & own[:-1]
            jp[1:] = pr & (np.abs(np.diff(np.log2(np.maximum(d["f"], 1.0)))) > 0.4)
            g.append(d["m7"][own & rv & (ce < 100) & ~jp])
            b.append(d["m7"][own & (~rv | jp)])
        return np.concatenate(g), np.concatenate(b)

    out: dict = {"tau": round(tau, 4), "syn": {"base": rates(syn, 0.0), "gated": rates(syn, tau)}}
    for nm, fs in (("real4", real4), ("dev60", dev)):
        g, b = classes(fs)
        out[nm] = {"n_good": len(g), "n_bad": len(b), "auc": round(auc(g, b), 4), "m7_good_q": np.round(np.quantile(g, [0.01, 0.1, 0.5]), 3).tolist(), "m7_bad_q": np.round(np.quantile(b, [0.1, 0.5, 0.9]), 3).tolist(), "base": rates(fs, 0.0), "gated": rates(fs, tau)}
        print(nm, json.dumps(out[nm]), flush=True)
    g, b = classes(real4 + dev)
    out["auc_all"] = round(auc(g, b), 4)
    r4, d6 = out["real4"], out["dev60"]
    sep = out["auc_all"] >= 0.80
    eff = r4["gated"]["jumps_per_s_loud"] <= 0.5 * r4["base"]["jumps_per_s_loud"] and r4["gated"]["false_voiced_share"] <= (2.0 / 3.0) * r4["base"]["false_voiced_share"] and d6["gated"]["miss_loud"] - d6["base"]["miss_loud"] <= 0.02
    out["lines"] = {"separable": bool(sep), "effective": bool(eff)}
    out["branch"] = "A_gate" if sep and eff else "A_none"
    print(json.dumps({k: out[k] for k in ("tau", "auc_all", "lines", "branch", "syn")}, ensure_ascii=False))
    (ROOT / "results/snv_p141/peak.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
