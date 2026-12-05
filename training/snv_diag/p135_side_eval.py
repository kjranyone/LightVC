"""段 P135 step g の関門: 製品の組 a・対照(学び足しだけ)・脇の道つき、の単独の回路を、検証の女声 30 声で比べる。条件の上の取りこぼし(同じ声 / 声を跨ぐ)と、声を跨ぐ変換を描いた音の分布のフレシェ距離・対の隔たり。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p135_side_eval.py
"""
from __future__ import annotations

import os

os.environ.setdefault("SNV_WIN_CAP_MS", "7.5")
os.environ.setdefault("SNV_W_YIN", "600")
os.environ.setdefault("SNV_TAU_UV", "500")
os.environ.setdefault("SNV_ENVC", "1")
os.environ.setdefault("SNV_ESM", "1")
os.environ.setdefault("SNV_FEAT", "data/snv_p_feat_v4")
os.environ.setdefault("SNV_RCK", "results/snv_p123_s/snap/ema_20k.pt")
os.environ["SNV_F0V4"] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import p134_make as MK
import p134_rule as R
import snv_p1_eval as EV
import train_snv_p1 as T
from p135_suff import B, G, lost, sums
import snv_p134_pf as PF

ROOT = EV.ROOT
GATE = "+mask:snv_p126_gate_i80+fb:anch"
ALL = {"a": "snv_p125a_c", "ctrl": "diag_p135_ctrl", "side": "diag_p135_side", "dev": "diag_p135_dev", "key": "diag_p135_key", "adv": os.environ.get("P135_ADV", "diag_p136_adv")}
ARM = os.environ.get("P135_ARM", "side")
SYS = {k: ALL[k] for k in os.environ.get("P135_SYS", "a,ctrl,side").split(",")}
LY = (6, 12)


@torch.no_grad()
def main() -> None:
    from sklearn.decomposition import PCA
    gen = EV.load_gen()
    Ss = {k: EV.System(v + GATE, gen) for k, v in SYS.items() if (ROOT / "results" / v / "last.pt").exists()}
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    nv = int(os.environ.get("NV", "0"))
    voices = voices[:nv] if nv else voices
    rows: dict = {}
    pool: dict = {l: {a: [] for a in ["N", "T"] + list(Ss)} for l in LY}
    pair: dict = {a: [] for a in Ss}
    am: dict = {a: np.zeros(6) for a in ["T"] + list(Ss)}
    d2: dict = {a: [] for a in ["T"] + list(Ss)}
    for v in voices:
        xn = R.load("N", v)
        hn = ssl(xn)
        ht = ssl(R.load("T", v))
        for l in LY:
            pool[l]["N"].append(hn[l][::2])
            pool[l]["T"].append(ht[l][::2])
        refs = [PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        yt = T.to_y(d["env"], d["per"], d["f0"].astype(np.float32))[:25] * 10.0
        us = PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t05.wav"))
        ux = PE.raw_utt(MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav"))
        enr_x = [PE.raw_utt(MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        r: dict = {}
        actT = yt[0] > yt[0].max() - 40.0
        am["T"] += PF.amounts(yt / 10.0, actT)
        d2["T"].append(float(np.abs(np.diff(yt[0] / 10.0, 2)).mean()))
        for nm, S in Ss.items():
            st = S.structure("t" + v, refs)
            med = lambda q: float(np.median(np.concatenate([z["f0"][z["f0"] > 0] for z in q])))
            for cond, u, enr in (("self", us, refs), ("cross", ux, enr_x)):
                k_st = float(12.0 * np.log2(med(refs) / med([S.prep(q) for q in enr])))
                w, yo = S.convert(u, enr, st, k_st, with_y=True, draw=cond == "cross")
                y = yo[0, :25].float().cpu().numpy() * 10.0
                n = min(yt.shape[1], y.shape[1])
                r[f"{nm}|{cond}"] = sums(y[:, :n], yt[:, :n])
                if cond == "cross":
                    am[nm] += PF.amounts(np.concatenate([y[:, :n], np.repeat(y[:, n - 1:n], max(0, yt.shape[1] - n), 1)], 1) / 10.0, actT)
                    d2[nm].append(float(np.abs(np.diff(y[0] / 10.0, 2)).mean()))
                    w = np.asarray(w, np.float32)
                    h = ssl(w)
                    for l in LY:
                        pool[l][nm].append(h[l][::2])
                    hp = ssl(R.lag_align(w, xn))[12]
                    m = min(len(hp), len(hn[12]))
                    pair[nm].append(float(1.0 - ((hp[:m] * hn[12][:m]).sum(1) / (np.linalg.norm(hp[:m], axis=1) * np.linalg.norm(hn[12][:m], axis=1) + 1e-9)).mean()))
            S.pcache.clear()
        rows[v] = r
        print(v, {a: round(pair[a][-1], 4) for a in Ss}, flush=True)
    pk = [f"{g}|{b}" for g in ("r7_12", "r13_24") for b in ("lt2", "2_8")]
    ck = [f"{g}|{b}" for g in ("c0", "r1_6") for b in ("lt2", "2_8")]
    g = np.random.default_rng(0)
    bsf = lambda dd: [round(float(np.quantile([dd[g.integers(0, len(dd), len(dd))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
    names = ("lo_slow", "lo_fast", "mid_slow", "mid_fast", "hi_slow", "hi_fast")
    out: dict = {"lost": {}, "ssl12_paired": {a: round(float(np.mean(q)), 4) for a, q in pair.items()},
                 "amount_vs_teacher": {a: {nm: round(float(np.sqrt(x / t)), 3) for nm, x, t in zip(names, am[a], am["T"])} for a in Ss},
                 "c0_d2_vs_teacher": {a: round(float(np.mean(np.array(d2[a]) / np.array(d2["T"]))), 3) for a in Ss}}
    for key in rows[voices[0]]:
        tot = {q: [sum(rows[v][key][q][i] for v in voices) for i in range(3)] for q in rows[voices[0]][key]}
        out["lost"][key] = {"fine_lt8": round(lost(tot, pk), 4), "coarse_lt8": round(lost(tot, ck), 4), "by": {q: [round(1.0 - t[2] * t[2] / (t[0] * t[1]), 3), round(float(np.sqrt(t[0] / t[1])), 3)] for q, t in tot.items()}}
    for base in ("a", "ctrl"):
        if base in Ss and ARM in Ss:
            for cond in ("self", "cross"):
                dd = np.array([lost(rows[v][f"{ARM}|{cond}"], pk) - lost(rows[v][f"{base}|{cond}"], pk) for v in voices])
                out[f"fine_{ARM}_minus_{base}_{cond}"] = [round(float(dd.mean()), 4), bsf(dd)]
            out[f"ssl12_{ARM}_minus_{base}"] = bsf(np.array(pair[ARM]) - np.array(pair[base]))
    bs: dict = {}
    for l in LY:
        pc = PCA(64, random_state=0).fit(np.concatenate(pool[l]["N"]))
        fd = {a: R.frechet(pc.transform(np.concatenate(pool[l][a])), pc.transform(np.concatenate(pool[l]["N"]))) for a in pool[l] if a != "N"}
        out[f"fd{l}"] = {a: round(q, 2) for a, q in fd.items()}
        if ARM in Ss:
            for base in ("a", "ctrl"):
                if base not in Ss:
                    continue
                cur = []
                for _ in range(200):
                    idx = g.integers(0, len(voices), len(voices))
                    zz = {a: pc.transform(np.concatenate([pool[l][a][i] for i in idx])) for a in ("N", "T", base, ARM)}
                    f2 = {a: R.frechet(zz[a], zz["N"]) for a in ("T", base, ARM)}
                    cur.append((f2[base] - f2[ARM]) / (f2[base] - f2["T"]))
                bs.setdefault(base, []).append(np.array(cur))
                out[f"fd{l}"][f"close_vs_{base}"] = round((fd[base] - fd[ARM]) / (fd[base] - fd["T"]), 3)
    for base, q in bs.items():
        mb = (q[0] + q[1]) / 2
        out[f"fd_close_mean_vs_{base}"] = {"value": round(float(np.mean([out[f'fd{l}'][f'close_vs_{base}'] for l in LY])), 3), "ci": [round(float(np.quantile(mb, 0.025)), 3), round(float(np.quantile(mb, 0.975)), 3)]}
    print("SUMMARY", json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (ROOT / f"results/{ALL[ARM]}/eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
