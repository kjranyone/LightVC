"""段 P135 step f(diag): 話者の対の間の包絡の線形の写像を、内容の級ごとの平均の対応から登録だけで決め、源のフレームの級の平均からのずれを目標の側へ運んで製品の出力に足す。検証の女声 30 声・源 = 版 x16。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p135_transport.py
"""
from __future__ import annotations

import os

os.environ.setdefault("SNV_FEAT", "data/snv_p_feat_v4")

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_swap as SW
import snv_cmn as CM
import snv_p134_pf as PF
import train_snv_p1 as T
from p135_suff import lost, sums

EV, R, ROOT = SW.EV, SW.R, SW.ROOT
XF = ROOT / "data/snv_p_feat_x16_v4"
LY = (6, 12)
ARMS = ("K", "T", "HYB", "HYB7", "LINF")
LAM = 0.05


def class_means(Pl: torch.nn.Module, refs: list[dict]) -> tuple:
    ry, rv, rm, _ = EV.struct_inputs(refs)
    st = Pl.mean_of(ry, rv, rm)
    g = CM.posterior(Pl.white(ry, rv, st).transpose(1, 2), Pl.cb, Pl.cb_s2)[0] * (rv[0] * rm[0].float())[:, None]
    n = g.sum(0)
    M = (g.T @ ry[0, :25].T) / n.clamp(min=1e-6)[:, None]
    return st, M.double().cpu().numpy(), n.double().cpu().numpy()


def fit_map(Mo: np.ndarray, Mt: np.ndarray, no: np.ndarray, nt: np.ndarray) -> tuple:
    ok = (no >= 5) & (nt >= 5)
    w = np.sqrt(no * nt)[ok]
    A, B = Mo[ok], Mt[ok]
    ma, mb = (w[:, None] * A).sum(0) / w.sum(), (w[:, None] * B).sum(0) / w.sum()
    Ac, Bc = (A - ma) * np.sqrt(w)[:, None], (B - mb) * np.sqrt(w)[:, None]
    G = Ac.T @ Ac
    W = np.linalg.solve(G + LAM * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Ac.T @ Bc).T
    return W, ma, mb, int(ok.sum())


@torch.no_grad()
def main() -> None:
    from sklearn.decomposition import PCA
    gen = EV.load_gen()
    Sa = EV.System("snv_p125a_c", gen)
    Pl = Sa.Pl
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    pool: dict = {l: {a: [] for a in ("N",) + ARMS} for l in LY}
    pair: dict = {a: [] for a in ARMS}
    acc: dict = {a: [] for a in ARMS if a != "T"}
    am: dict = {a: np.zeros(6) for a in ARMS}
    info = []
    for v in voices:
        xn = R.load("N", v)
        hn = ssl(xn)
        for l in LY:
            pool[l]["N"].append(hn[l][::2])
        f = dict(np.load(ROOT / f"results/snv_p134/feat/{v}.npz"))
        refs_t = [T.load_utt(T.FEAT / "e1" / v / f"t0{j}.npz") for j in (0, 1, 2)]
        refs_o = [T.load_utt(XF / "e1" / v / f"t0{j}.npz") for j in (0, 1, 2)]
        st_t, Mt, nt = class_means(Pl, refs_t)
        st_o, Mo, no = class_means(Pl, refs_o)
        W, ma, mb, nk = fit_map(Mo, Mt, no, nt)
        ys = torch.from_numpy(f["src_y"])[None].to(EV.DEV)
        vs = torch.from_numpy((f["src_f0"] > 0).astype(np.float32))[None].to(EV.DEV)
        g = CM.posterior(Pl.white(ys, vs, st_o).transpose(1, 2), Pl.cb, Pl.cb_s2)[0].double().cpu().numpy()
        yo = f["src_y"][:25].astype(np.float64)
        dev = (yo - (g @ Mo).T) * (f["src_f0"] > 0)[None]
        lin = W @ (yo - ma[:, None]) + mb[:, None]
        A = {"K": f["yk"].copy(), "T": f["yt"].copy(), "HYB": f["yk"].copy(), "HYB7": f["yk"].copy(), "LINF": f["yk"].copy()}
        A["HYB"][:25] += (W @ dev).astype(np.float32)
        A["HYB7"][7:25] += (W @ dev)[7:25].astype(np.float32)
        A["LINF"][7:25] = lin[7:25].astype(np.float32)
        info.append({"classes_used": nk, "w_diag_mean": float(np.diag(W).mean()), "w_offdiag_rms": float(np.sqrt(((W - np.diag(np.diag(W))) ** 2).mean()))})
        act = f["yt"][0] > f["yt"][0].max() - 4.0
        for a in ARMS:
            y = A[a]
            f0 = f["f0t"] if a == "T" else f["f0k"]
            am[a] += PF.amounts(y[:25], act)
            if a != "T":
                acc[a].append(sums(y[:25] * 10.0, f["yt"][:25] * 10.0))
            ym = torch.from_numpy(np.ascontiguousarray(y.astype(np.float32)))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), None, None), np.float32)
            h = ssl(w)
            for l in LY:
                pool[l][a].append(h[l][::2])
            hp = ssl(R.lag_align(w, xn))[12]
            m = min(len(hp), len(hn[12]))
            pair[a].append(float(1.0 - ((hp[:m] * hn[12][:m]).sum(1) / (np.linalg.norm(hp[:m], axis=1) * np.linalg.norm(hn[12][:m], axis=1) + 1e-9)).mean()))
        print(v, nk, {a: round(pair[a][-1], 4) for a in ARMS}, flush=True)
    pk = [f"{g}|{b}" for g in ("r7_12", "r13_24") for b in ("lt2", "2_8")]
    names = ("lo_slow", "lo_fast", "mid_slow", "mid_fast", "hi_slow", "hi_fast")
    out: dict = {"map": {k: round(float(np.mean([q[k] for q in info])), 3) for k in info[0]}, "lost_primary": {}, "lost_by": {}, "ssl12_paired": {a: round(float(np.mean(q)), 4) for a, q in pair.items()},
                 "ssl12_minus_K_ci": {a: R.boot(np.array(pair[a]) - np.array(pair["K"])) for a in ARMS if a not in ("K", "T")}, "amount_vs_teacher": {a: {n: round(float(np.sqrt(x / y)), 3) for n, x, y in zip(names, am[a], am["T"])} for a in ARMS if a != "T"}}
    for a, rs in acc.items():
        tot = {q: [sum(r[q][i] for r in rs) for i in range(3)] for q in rs[0]}
        out["lost_primary"][a] = round(lost(tot, pk), 4)
        out["lost_by"][a] = {q: round(1.0 - t[2] * t[2] / (t[0] * t[1]), 3) for q, t in tot.items() if q.split("|")[1] in ("lt2", "2_8")}
    g = np.random.default_rng(0)
    bs: dict = {a: [] for a in ARMS if a not in ("K", "T")}
    for l in LY:
        pc = PCA(64, random_state=0).fit(np.concatenate(pool[l]["N"]))
        fd = {a: R.frechet(pc.transform(np.concatenate(pool[l][a])), pc.transform(np.concatenate(pool[l]["N"]))) for a in ARMS}
        cur = {a: [] for a in bs}
        for _ in range(200):
            idx = g.integers(0, len(voices), len(voices))
            zz = {a: pc.transform(np.concatenate([pool[l][a][i] for i in idx])) for a in ("N",) + ARMS}
            f2 = {a: R.frechet(zz[a], zz["N"]) for a in ARMS}
            for a in cur:
                cur[a].append((f2["K"] - f2[a]) / (f2["K"] - f2["T"]))
        for a in bs:
            bs[a].append(np.array(cur[a]))
        out[f"fd{l}"] = {a: round(q, 2) for a, q in fd.items()}
    out["fd_close_mean"] = {a: {"value": round(float(np.mean([(out[f'fd{l}']['K'] - out[f'fd{l}'][a]) / (out[f'fd{l}']['K'] - out[f'fd{l}']['T']) for l in LY])), 3), "ci": [round(float(np.quantile((bs[a][0] + bs[a][1]) / 2, q)), 3) for q in (0.025, 0.975)]} for a in bs}
    print("SUMMARY", json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p135/transport.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
