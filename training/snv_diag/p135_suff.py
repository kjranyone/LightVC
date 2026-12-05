"""段 P135 step b(diag): 組 a・b・e と 3 組の平均の出力の包絡の取りこぼし(1 − 正解との相関²)と動きの量の比を、帯 × 行ごとに、同じ声と声を跨ぐ条件で測る。検証の女声 30 声・発話 t05。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p135_suff.py
"""
from __future__ import annotations

import os

os.environ.setdefault("SNV_WIN_CAP_MS", "7.5")
os.environ.setdefault("SNV_W_YIN", "600")
os.environ.setdefault("SNV_TAU_UV", "500")
os.environ.setdefault("SNV_ENVC", "1")
os.environ.setdefault("SNV_ESM", "1")
os.environ.setdefault("SNV_WF16", "1")
os.environ.setdefault("SNV_KV16", "1")
os.environ.setdefault("SNV_FEAT", "data/snv_p_feat_v4")
os.environ.setdefault("SNV_RCK", "results/snv_p123_s/snap/ema_20k.pt")
os.environ["SNV_F0V4"] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import p134_make as MK
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
B = {"lt2": (None, 2.0), "2_8": (2.0, 8.0), "8_20": (8.0, 20.0), "gt20": (20.0, None)}
G = {"c0": slice(0, 1), "r1_6": slice(1, 7), "r7_12": slice(7, 13), "r13_24": slice(13, 25)}
SYSN = ("a", "b", "e", "ens")


def band(x: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
    lp = lambda y, fc: sosfiltfilt(butter(2, fc / 100.0, output="sos"), y.astype(np.float64), axis=1)
    a = x if hi is None else lp(x, hi)
    return a - (lp(x, lo) if lo else 0.0)


def sums(yk: np.ndarray, yt: np.ndarray) -> dict:
    act = yt[0] > yt[0].max() - 40.0
    out = {}
    for bn, (lo, hi) in B.items():
        k, t = band(yk, lo, hi)[:, act], band(yt, lo, hi)[:, act]
        if lo is None:
            k, t = k - k.mean(1, keepdims=True), t - t.mean(1, keepdims=True)
        for gn, sl in G.items():
            out[f"{gn}|{bn}"] = [float((k[sl] ** 2).sum()), float((t[sl] ** 2).sum()), float((k[sl] * t[sl]).sum())]
    return out


def lost(s: dict, keys: list[str]) -> float:
    kk, tt, kt = (sum(s[q][i] for q in keys) for i in range(3))
    return 1.0 - kt * kt / (kk * tt)


@torch.no_grad()
def main() -> None:
    gen = EV.load_gen()
    S = EV.Ens(MK.SYS["base"], gen)
    voices = json.loads((ROOT / "results/snv_p134/wav/meta_base.json").read_text())["voices"]
    nv = int(os.environ.get("NV", "0"))
    voices = voices[:nv] if nv else voices
    rows: dict = {}
    for v in voices:
        refs = [PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        st = S.structure("t" + v, refs)
        d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        yt = T.to_y(d["env"], d["per"], d["f0"].astype(np.float32))[:25] * 10.0
        r: dict = {}
        for cond in ("self", "cross"):
            if cond == "self":
                u, enr = PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t05.wav")), refs
            else:
                u = PE.raw_utt(MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav"))
                enr = [PE.raw_utt(MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
            med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
            k_st = float(12.0 * np.log2(med(refs) / med([S.parts[0].prep(q) for q in enr])))
            ys = [p.convert(u, enr, s, k_st, with_y=True, draw=False)[1][0, :25].float().cpu().numpy() * 10.0 for p, s in zip(S.parts, st)]
            ys.append(sum(ys) / len(ys))
            n = min(yt.shape[1], ys[0].shape[1])
            r[cond] = {nm: sums(y[:, :n], yt[:, :n]) for nm, y in zip(SYSN, ys)}
            for p in S.parts:
                p.pcache.clear()
        rows[v] = r
        pk = [f"{g}|{b}" for g in ("r7_12", "r13_24") for b in ("lt2", "2_8")]
        print(v, json.dumps({c: {nm: round(lost(r[c][nm], pk), 3) for nm in SYSN} for c in r}), flush=True)
    summ: dict = {}
    g = np.random.default_rng(0)
    pk = [f"{gn}|{bn}" for gn in ("r7_12", "r13_24") for bn in ("lt2", "2_8")]
    for cond in ("self", "cross"):
        tab = {}
        for nm in SYSN:
            tot = {q: [sum(rows[v][cond][nm][q][i] for v in voices) for i in range(3)] for q in rows[voices[0]][cond][nm]}
            tab[nm] = {q: {"lost": round(1.0 - t[2] * t[2] / (t[0] * t[1]), 4), "ratio": round(float(np.sqrt(t[0] / t[1])), 3)} for q, t in tot.items()}
            tab[nm]["primary_lost_r7_24_lt8"] = round(lost(tot, pk), 4)
        per = {nm: np.array([lost(rows[v][cond][nm], pk) for v in voices]) for nm in SYSN}
        bs = lambda d: [round(float(np.quantile([d[g.integers(0, len(d), len(d))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
        tab["b_minus_a"] = {"mean": round(float((per["b"] - per["a"]).mean()), 4), "ci": bs(per["b"] - per["a"]), "a_mean": round(float(per["a"].mean()), 4)}
        tab["e_minus_a"] = {"mean": round(float((per["e"] - per["a"]).mean()), 4), "ci": bs(per["e"] - per["a"])}
        tab["ens_minus_a"] = {"mean": round(float((per["ens"] - per["a"]).mean()), 4), "ci": bs(per["ens"] - per["a"])}
        summ[cond] = tab
        print("SUMMARY", cond, json.dumps({nm: tab[nm]["primary_lost_r7_24_lt8"] for nm in SYSN}), json.dumps({k: tab[k] for k in ("b_minus_a", "e_minus_a", "ens_minus_a")}), flush=True)
    (ROOT / "results/snv_p135/suff.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
