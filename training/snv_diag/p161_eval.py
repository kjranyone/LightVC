"""段 P161(results/snv_p161/prereg.yaml): p159_eval と同じ計算で、合わせ読みの回路 j・単独の組 a の対照 ka・3 組の平均の対照 kE・製品 P を検証の女声 30 声で比べる。
対の隔たりは版 x16 の源(cross)と元の声の源(self)の両方・声ごとの値を残し、P161_PAIRS の組ごとに声で束ねた区間を出す。取りこぼし(7〜24 行・8 Hz 未満)も組ごとに。
    cd training && SNV_GUARD=1 SNV_DEV=cuda SNV_FEAT=data/snv_p_feat_v5t5f SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_ENVC=0 SNV_WF16=1 SNV_KV16=1 uv run --no-sync python snv_diag/p161_eval.py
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
JK = lambda k: f"diag_p161_j+mask:snv_p126_gate_i80+jk:{k}+fb:anch"
ALL = {"ka": "snv_p154a_k" + GATE, "kE": "ens:" + "|".join(f"snv_p154{q}_k{GATE}" for q in "abe"), "j": "diag_p161_j" + GATE, "P": "ens:" + "|".join(f"snv_p144{q}_c{GATE}" for q in "abe"),
       "jnb": JK("101"), "jne": JK("110"), "ja": JK("100"),
       "j4": "diag_p163_j4" + GATE, "j4nx": "diag_p163_j4+mask:snv_p126_gate_i80+jk:1110+fb:anch",
       "jb": "diag_p164_jb" + GATE, "jE2": "ens:" + "|".join(f"{t}{GATE}" for t in ("diag_p161_j", "diag_p164_jb")),
       "jE3": "ens:" + "|".join(f"{t}{GATE}" for t in ("diag_p161_j", "diag_p164_jb", "diag_p163_j4")), "jE_s": "ens:" + "|".join(f"{t}{GATE}" for t in ("diag_p161_j", "diag_p163_j4")),
       "jf": "diag_p165_jf" + GATE, "jfnx": "diag_p165_jf+mask:snv_p126_gate_i80+jk:1110+fb:anch",
       "js1": "diag_p166_js1" + GATE, "jS": "ens:" + "|".join(f"{t}{GATE}" for t in ("diag_p161_j", "diag_p164_jb", "diag_p166_js1")),
       "jEf": "ens:" + "|".join(f"{t}{GATE}" for t in ("diag_p161_j", "diag_p164_jb", "diag_p165_jf")),
       "jSf": "ens:" + "|".join(f"{t}{GATE}" for t in ("diag_p161_j", "diag_p164_jb", "diag_p166_js1", "diag_p165_jf")),
       "je": "diag_p167_je" + GATE, "jT": "ens:" + "|".join(f"{t}{GATE}" for t in ("diag_p161_j", "diag_p164_jb", "diag_p167_je")),
       "jT4": "ens:" + "|".join(f"{t}{GATE}" for t in ("diag_p161_j", "diag_p164_jb", "diag_p167_je", "diag_p166_js1")),
       "jbf": "diag_p168_jbf" + GATE, "jef": "diag_p168_jef" + GATE, "jTf": "ens:" + "|".join(f"{t}{GATE}" for t in ("diag_p165_jf", "diag_p168_jbf", "diag_p168_jef")),
       "jf_fz": "diag_p169_jf_fz" + GATE, "jbf_fz": "diag_p169_jbf_fz" + GATE, "jef_fz": "diag_p169_jef_fz" + GATE, "jTf_fz": "ens:" + "|".join(f"diag_p169_{t}_fz{GATE}" for t in ("jf", "jbf", "jef")),
       "jf_xz": "diag_p170_jf_xz" + GATE, "jbf_xz": "diag_p170_jbf_xz" + GATE, "jef_xz": "diag_p170_jef_xz" + GATE, "jTf_xz": "ens:" + "|".join(f"diag_p170_{t}_xz{GATE}" for t in ("jf", "jbf", "jef")),
       **{f"{t}_xz{s}": f"diag_p170_{t}_xz{s}" + GATE for t in ("jf", "jbf", "jef") for s in ("03", "01")},
       **{f"jTf_xz{s}": "ens:" + "|".join(f"diag_p170_{t}_xz{s}{GATE}" for t in ("jf", "jbf", "jef")) for s in ("03", "01")},
       "a1": "snv_p144a_c" + GATE, **{f"a_{t}": f"diag_p174_a_{t}" + GATE for t in ("cyc", "adv", "adv2", "ctl")}}
SYS = {k: ALL[k] for k in os.environ.get("P161_SYS", "ka,kE,j,P").split(",")}
PAIRS = [q.split(":") for q in os.environ.get("P161_PAIRS", "j:kE,j:ka,kE:ka,j:P,kE:P").split(",")]
J = os.environ.get("P161_J", "diag_p161_j")
SYS = {k: v.replace("diag_p161_j", J) for k, v in SYS.items()}


def exists(tag: str) -> bool:
    return all((ROOT / "results" / t.partition("+")[0] / "last.pt").exists() for t in (tag[4:].split("|") if tag.startswith("ens:") else [tag]))


def conv(S, u: dict, enr: list, st, k: float):
    return S.convert(u, enr, st, k, with_y=True) if isinstance(S, EV.Ens) else S.convert(u, enr, st, k, with_y=True, draw=True)


def clear(S) -> None:
    for p in (S.parts if isinstance(S, EV.Ens) else [S]):
        p.pcache.clear()
LY = (6, 12)


@torch.no_grad()
def main() -> None:
    from sklearn.decomposition import PCA
    gen = EV.load_gen()
    Ss = {k: EV.System(v, gen) for k, v in SYS.items() if exists(v)}
    print("systems", {k: v for k, v in SYS.items() if k in Ss}, flush=True)
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    nv = int(os.environ.get("NV", "0"))
    voices = voices[:nv] if nv else voices
    rows: dict = {}
    pool: dict = {l: {a: [] for a in ["N", "T"] + list(Ss)} for l in LY}
    pair: dict = {f"{a}|{c}": [] for a in Ss for c in ("self", "cross")}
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
                w, yo = conv(S, u, enr, st, k_st)
                y = yo[0, :25].float().cpu().numpy() * 10.0
                n = min(yt.shape[1], y.shape[1])
                r[f"{nm}|{cond}"] = sums(y[:, :n], yt[:, :n])
                w = np.asarray(w, np.float32)
                hp = ssl(R.lag_align(w, xn))[12]
                m = min(len(hp), len(hn[12]))
                pair[f"{nm}|{cond}"].append(float(1.0 - ((hp[:m] * hn[12][:m]).sum(1) / (np.linalg.norm(hp[:m], axis=1) * np.linalg.norm(hn[12][:m], axis=1) + 1e-9)).mean()))
                if cond == "cross":
                    am[nm] += PF.amounts(np.concatenate([y[:, :n], np.repeat(y[:, n - 1:n], max(0, yt.shape[1] - n), 1)], 1) / 10.0, actT)
                    d2[nm].append(float(np.abs(np.diff(y[0] / 10.0, 2)).mean()))
                    h = ssl(w)
                    for l in LY:
                        pool[l][nm].append(h[l][::2])
            clear(S)
        rows[v] = r
        print(v, {k: round(q[-1], 4) for k, q in pair.items()}, flush=True)
    pk = [f"{g}|{b}" for g in ("r7_12", "r13_24") for b in ("lt2", "2_8")]
    ck = [f"{g}|{b}" for g in ("c0", "r1_6") for b in ("lt2", "2_8")]
    g = np.random.default_rng(0)
    bsf = lambda dd: [round(float(np.quantile([dd[g.integers(0, len(dd), len(dd))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
    names = ("lo_slow", "lo_fast", "mid_slow", "mid_fast", "hi_slow", "hi_fast")
    out: dict = {"lost": {}, "ssl12_paired": {k: round(float(np.mean(q)), 4) for k, q in pair.items()},
                 "amount_vs_teacher": {a: {nm: round(float(np.sqrt(x / t)), 3) for nm, x, t in zip(names, am[a], am["T"])} for a in Ss},
                 "c0_d2_vs_teacher": {a: round(float(np.mean(np.array(d2[a]) / np.array(d2["T"]))), 3) for a in Ss}}
    for key in rows[voices[0]]:
        tot = {q: [sum(rows[v][key][q][i] for v in voices) for i in range(3)] for q in rows[voices[0]][key]}
        out["lost"][key] = {"fine_lt8": round(lost(tot, pk), 4), "coarse_lt8": round(lost(tot, ck), 4), "by": {q: [round(1.0 - t[2] * t[2] / (t[0] * t[1]), 3), round(float(np.sqrt(t[0] / t[1])), 3)] for q, t in tot.items()}}
    out["pair_by_voice"] = {k: [round(x, 5) for x in q] for k, q in pair.items()}
    for x, y in PAIRS:
        if x in Ss and y in Ss:
            for cond in ("self", "cross"):
                dd = np.array(pair[f"{x}|{cond}"]) - np.array(pair[f"{y}|{cond}"])
                out[f"pair_{x}_minus_{y}_{cond}"] = {"diff": round(float(dd.mean()), 4), "ci": bsf(dd), "voices_better": int((dd < 0).sum())}
                ff = np.array([lost(rows[v][f"{x}|{cond}"], pk) - lost(rows[v][f"{y}|{cond}"], pk) for v in voices])
                out[f"fine_{x}_minus_{y}_{cond}"] = [round(float(ff.mean()), 4), bsf(ff)]
    for l in LY:
        pc = PCA(64, random_state=0).fit(np.concatenate(pool[l]["N"]))
        out[f"fd{l}"] = {a: round(R.frechet(pc.transform(np.concatenate(pool[l][a])), pc.transform(np.concatenate(pool[l]["N"]))), 2) for a in pool[l] if a != "N"}
    print("SUMMARY", json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (ROOT / os.environ.get("P161_OUT", "results/snv_p161/eval.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
