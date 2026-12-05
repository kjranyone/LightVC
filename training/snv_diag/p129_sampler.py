"""段 P129 step b(SGD なし): 回路の出力の残りを因果に標本する頭 Ks(帯ごとの回帰係数 + 2 次のベクトル自己回帰)と後段 Kgv を、描画器 2 つで比べる。
事前登録 = results/snv_p129/prereg.yaml(step_b)。出力 = results/snv_p129/sampler.npz・sampler_rows.json。
    cd training && SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_FEAT=data/snv_p_feat_v4 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 \
        SNV_F0V4=1 SNV_GUARD=1 uv run --no-sync python snv_diag/p129_sampler.py [fit|eval|all]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import p128_tex as PT
import p129_detail as PD
import snv_n2c_tex as TX
import snv_p0_front as P
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
OUT = ROOT / "results/snv_p129"
YC = ROOT / "data/snv_p128_y"
C0_ACT = 0.2
RIDGE = 1e-4
ARMS = ("T", "Kfull", "Kgvfull", "Ksfull")
GRP = ("std", "dstd", "flat")


def classes(c0: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    return np.where(c0 < C0_ACT, 2, np.where(voiced, 0, 1)).astype(np.int64)


def fit() -> dict:
    voices = sorted(p.name for p in (T.FEAT / "e1").iterdir() if p.is_dir())
    tr, _ = T.split(voices)
    sel = tr[:: max(1, len(tr) // 120)][:120]
    pairs = []
    num, den = np.zeros((3, 24)), np.zeros((3, 24))
    for v in sel:
        us = {j: T.load_utt(T.FEAT / f"e1/{v}/t0{j}.npz") for j in range(10)}
        m = PT.ref_mean([us[j] for j in (0, 1, 2)])
        for j in range(3, 10):
            f = YC / f"e1/{v}/t0{j}.npz"
            if not f.exists():
                continue
            yh, y = np.load(f)["y"].astype(np.float32), us[j]["y"]
            n = min(y.shape[1], yh.shape[1])
            vm = us[j]["f0"][:n] > 0
            py, ph = PT.parts(y[1:25, :n], m), PT.parts(yh[1:25, :n], m)
            num += (py * ph)[:, :, vm].sum(-1)
            den += (ph * ph)[:, :, vm].sum(-1)
            pairs.append((y[1:25, :n], yh[:, :n], m, vm))
    beta = (num / den).T
    es, cs = [], []
    for y, yh, m, vm in pairs:
        es.append((y - PT.regain(yh[1:25], m, beta)).astype(np.float64))
        cs.append(classes(yh[0], vm))
    xtx, xty = np.zeros((48, 48)), np.zeros((48, 24))
    for e, c in zip(es, cs):
        k = c[2:] < 2
        X = np.concatenate([e[:, 1:-1], e[:, :-2]], 0)[:, k]
        xtx += X @ X.T
        xty += X @ e[:, 2:][:, k].T
    A = np.linalg.solve(xtx + RIDGE * np.trace(xtx) / 48 * np.eye(48), xty).T
    cov, cnt = np.zeros((2, 24, 24)), np.zeros(2)
    for e, c in zip(es, cs):
        u = e[:, 2:] - A @ np.concatenate([e[:, 1:-1], e[:, :-2]], 0)
        for k in (0, 1):
            q = c[2:] == k
            cov[k] += u[:, q] @ u[:, q].T
            cnt[k] += q.sum()
    L = np.stack([np.linalg.cholesky(cov[k] / cnt[k] + 1e-9 * np.eye(24)) for k in (0, 1)], 0)
    comp = np.zeros((48, 48))
    comp[:24], comp[24:, :24] = A, np.eye(24)
    rad = float(np.abs(np.linalg.eigvals(comp)).max())
    np.savez(OUT / "sampler.npz", beta=beta.astype(np.float32), A=A.astype(np.float32), L=L.astype(np.float32), c0_act=np.float32(C0_ACT))
    info = {"fit_voices": len(sel), "fit_utts": len(pairs), "frames_by_class": cnt.tolist(), "spectral_radius": round(rad, 5), "stable": bool(rad < 1.0),
            "beta_by_group": {rn: [round(float(beta[sl, i].mean()), 3) for i in range(3)] for rn, sl in PT.ROWG.items()},
            "innov_rms_by_group": {rn: [round(float(np.sqrt(np.diag(L[k] @ L[k].T)[sl].mean())), 4) for k in (0, 1)] for rn, sl in PT.ROWG.items()}}
    print("FIT", json.dumps(info), flush=True)
    return info


def sample(sp: dict, cls: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    A1, A2, L = sp["A"][:, :24].astype(np.float64), sp["A"][:, 24:].astype(np.float64), sp["L"].astype(np.float64)
    e = np.zeros((24, len(cls) + 2))
    for t, k in enumerate(cls):
        x = A1 @ e[:, t + 1] + A2 @ e[:, t]
        e[:, t + 2] = x + (L[k] @ rng.standard_normal(24) if k < 2 else 0.0)
    return e[:, 2:]


def r_b(Z: dict, arm: str, idx: np.ndarray) -> float:
    b = lambda key, sl: float(np.abs(Z[key][idx][:, sl].mean(0)).mean())
    return float(np.mean([(b("old|Kfull", TX.GROUPS[g]) - b(arm, TX.GROUPS[g])) / (b("old|Kfull", TX.GROUPS[g]) - b("old|T", TX.GROUPS[g])) for g in GRP]))


@torch.no_grad()
def evaluate(info: dict) -> None:
    os.environ["SNV_F0V4"] = "1"
    gens = {}
    for name, ck in PD.RCKS.items():
        os.environ["SNV_RCK"] = ck
        gens[name] = EV.load_gen()
    S = EV.Ens(PT.SYS, gens["old"])
    scale = np.load(ROOT / "results/snv_n2c/tex_scale.npy")
    gain = np.load(ROOT / "results/snv_p128/gv_gain.npy").astype(np.float64)
    sp = dict(np.load(OUT / "sampler.npz"))
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    _, va = T.split(voices)
    val = [v for v in va if v.startswith("ef")]
    nv = int(os.environ.get("NV", "0"))
    if nv:
        val = val[:nv]
    rng = np.random.default_rng(0)
    Z: dict = {f"{g}|{a}": [] for g in gens for a in ARMS}
    R: dict = {f"{g}|{a}": {"tex": [], "pesq": []} for g in gens for a in ARMS}
    am = {a: np.zeros((24, 3)) for a in ("K", "Kgv", "Ks", "nat")}
    for v in val:
        c = PT.cross(S, v)
        d_h = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        fh0 = d_h["f0"].astype(np.float32)
        fh = np.concatenate([fh0[:1], fh0[:-1]])
        per_t = np.concatenate([d_h["per"][:, :1], d_h["per"][:, :-1]], 1)
        y_t = T.to_y(d_h["env"], per_t, fh)
        n = min(c["ys"][0].shape[-1], y_t.shape[1], len(fh), c["tc"]["y"].shape[1])
        f0 = fh[:n]
        vm = c["tc"]["f0"][:n] > 0
        tn = y_t[:29, :n].astype(np.float32)
        kn = (sum(c["ys"]) / 3)[0, :, :n].cpu().numpy().astype(np.float32)
        kg = PT.regain(kn[1:25], c["m"], gain)
        ks = (PT.regain(kn[1:25], c["m"], sp["beta"].astype(np.float64)) + sample(sp, classes(kn[0], f0 > 0), rng)).astype(np.float32)
        for a, e in (("K", kn[1:25]), ("Kgv", kg), ("Ks", ks), ("nat", c["tc"]["y"][1:25, :n])):
            am[a] += PT.amount(e, c["m"], vm)
        arms = {"T": tn, "Kfull": kn, "Kgvfull": np.concatenate([kn[:1], kg, kn[25:]], 0), "Ksfull": np.concatenate([kn[:1], ks, kn[25:]], 0)}
        vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
        lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
        x = c["x_tgt"][: n * P.H]
        st_x = TX.tex_stats(PT.to16(x))
        for gname, gen in gens.items():
            for an, yn in arms.items():
                ym = torch.from_numpy(yn.astype(np.float32))[None].to(EV.DEV)
                cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
                w = np.asarray(EV.draw(gen, cond, torch.from_numpy(f0)[None].to(EV.DEV), None), np.float32)
                z = (TX.tex_stats(PT.to16(w[: n * P.H])) - st_x) / scale
                Z[f"{gname}|{an}"].append(z)
                R[f"{gname}|{an}"]["tex"].append(float(np.abs(z).mean()))
                R[f"{gname}|{an}"]["pesq"].append(PE.wb_pesq_opt(x, w))
        print(v, json.dumps({k: [round(e["tex"][-1], 3), round(e["pesq"][-1], 2)] for k, e in R.items() if "T" not in k}), flush=True)
    Z = {k: np.stack(z, 0) for k, z in Z.items()}
    full = np.arange(len(val))
    brng = np.random.default_rng(0)
    bidx = [brng.integers(0, len(val), len(val)) for _ in range(2000)]
    base = np.array(R["old|Kfull"]["pesq"])
    summ = {}
    for k in Z:
        bs = [r_b(Z, k, i) for i in bidx] if k not in ("old|Kfull", "old|T") else [0.0]
        dp = np.array(R[k]["pesq"]) - base
        summ[k] = {"tex": round(float(np.mean(R[k]["tex"])), 4), "pesq": round(float(np.mean(R[k]["pesq"])), 4), "pesq_minus_base": round(float(dp.mean()), 4), "pesq_ci95": PT.boot(dp),
                   "r_B": round(r_b(Z, k, full), 4), "r_B_ci95": [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)],
                   "groups": {g: e for g, e in PD.sys_tex(Z[k]).items()}}
        summ[k]["rB_pass"] = bool(summ[k]["r_B"] >= 0.70 and summ[k]["r_B_ci95"][0] > 0.50)
        summ[k]["tripwire"] = bool(summ[k]["pesq_minus_base"] < -0.40)
    grid = {a: PT.grid_summary(am[a], am["nat"]) for a in ("K", "Kgv", "Ks")}
    cells = [grid["Ks"][f"{rn}|{b}"] for rn in PT.ROWG for b in PT.BN]
    lines = {"stable": info.get("stable"), "amounts": {"cells": cells, "pass": bool(all(0.85 <= q <= 1.15 for q in cells))},
             "rB": {k: [e["r_B"], e["r_B_ci95"], e["rB_pass"]] for k, e in summ.items()}, "tripwire": {k: e["tripwire"] for k, e in summ.items()}}
    res = {"prereg": "results/snv_p129/prereg.yaml", "fit": info, "val_voices": val, "summary": summ, "amount_grid": grid, "lines": lines, "rows": R}
    for k, e in summ.items():
        print("SUM", k.ljust(12), e["tex"], e["pesq"], e["pesq_minus_base"], e["r_B"], e["r_B_ci95"], {g: w["B"] for g, w in e["groups"].items()}, flush=True)
    print("GRID", json.dumps(grid, ensure_ascii=False), flush=True)
    print("LINES", json.dumps(lines, ensure_ascii=False), flush=True)
    (OUT / ("sampler_rows.json" if not nv else "sampler_rows_smoke.json")).write_text(json.dumps(res, ensure_ascii=False, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    fi = OUT / "sampler_fit.json"
    if mode in ("fit", "all"):
        fi.write_text(json.dumps(fit(), ensure_ascii=False, indent=1))
    if mode in ("eval", "all"):
        evaluate(json.loads(fi.read_text()))


if __name__ == "__main__":
    main()
