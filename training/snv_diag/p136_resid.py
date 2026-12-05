"""段 P136 step a(diag・学習なし): 製品の声を跨ぐ変換の出力(条件つき平均)に、目標の参照から文脈の合う残差の区間を因果に繋いで足し、WavLM の分布のフレシェ距離の縮み・c0 の 2 階差比・動きの量を製品と比べる。登録は results/snv_p136/prereg.yaml。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p136_resid.py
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

import p134_swap as SW
import snv_p134_pf as PF
from p135_suff import lost, sums

EV, R, MK, PE, ROOT = SW.EV, SW.R, SW.MK, SW.PE, SW.ROOT
OUT = ROOT / "results/snv_p136"
LY = (6, 12)
LAGS = (0, 3, 6, 12)
KR = 13
XF = 4
WV = 2.0
THR = 4.0
LAM = {"l1": 0.15, "l2": 0.6, "l3": 2.4}
ROWS = {"r7": slice(7, 25), "r0": slice(0, 25)}
ARMS = ("K", "T", "S_r7_l1", "S_r7_l2", "S_r7_l3", "S_r0_l1", "S_r0_l2", "S_r0_l3", "X_r7_l1", "X_r0_l1", "C_r7", "C_r0", "O_r0")


def phi(y: np.ndarray, v: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = y[:KR] / sd
    n = z.shape[1]
    parts = [np.concatenate([np.repeat(z[:, :1], l, 1), z[:, : n - l]], 1) if l else z for l in LAGS]
    return np.concatenate(parts + [WV * v[None]], 0).T.astype(np.float32)


def ens_y(S: object, src: dict, stat: list, st: list, k: float) -> np.ndarray:
    yo = sum(p.convert(src, stat, s, k, with_y=True, draw=False)[1][:, :29] for p, s in zip(S.parts, st)) / len(S.parts)
    return yo[0].float().cpu().numpy()


def table(S: object, v: str) -> dict:
    p = OUT / "tab" / f"{v}.npz"
    if p.exists():
        return dict(np.load(p))
    part = S.parts[0]
    refs = [PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
    refx = [PE.raw_utt(MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
    med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
    thr = max(float(u["y"][0].max()) for u in refs) - THR
    act_all = np.concatenate([u["y"][:KR][:, u["y"][0] > thr] for u in refs], 1)
    sd = (act_all.std(1, keepdims=True) + 1e-6).astype(np.float32)
    acc: dict = {q: [] for q in ("rS", "rX", "pS", "pX", "pO", "valid", "cont", "vr", "lagS", "lagX")}
    for j in range(3):
        oth = [i for i in range(3) if i != j]
        st = S.structure(f"t{v}|loo{j}", [refs[i] for i in oth])
        yt_raw, vt_raw = refs[j]["y"][:25], refs[j]["v"]
        m = yt_raw.shape[1]
        for kind, inp in (("S", refs), ("X", refx)):
            enr = [inp[i] for i in oth]
            k_st = 0.0 if kind == "S" else float(12.0 * np.log2(med([refs[i] for i in oth]) / med([part.prep(q) for q in enr])))
            yh = ens_y(S, inp[j], enr, st, k_st)
            n = min(m, yh.shape[1])
            a = yt_raw[0, :n] > thr
            lag = int(np.argmin([np.abs(SW.shift(yt_raw[0, :n], d) - yh[0, :n])[a].mean() for d in range(0, 5)]))
            yt, vt = SW.shift(yt_raw[:, :n], lag), SW.shift(vt_raw[:n], lag)
            pad = lambda x: np.concatenate([x, np.zeros(x.shape[:-1] + (m - n,), x.dtype)], -1)
            acc["r" + kind].append(pad((yt - yh[:25, :n]).astype(np.float32)))
            acc["p" + kind].append(np.concatenate([phi(yh[:25, :n], vt, sd), np.zeros((m - n, KR * len(LAGS) + 1), np.float32)], 0))
            acc["lag" + kind].append(lag)
            if kind == "S":
                acc["pO"].append(np.concatenate([phi(yt, vt, sd), np.zeros((m - n, KR * len(LAGS) + 1), np.float32)], 0))
                ok = pad(a & (np.arange(n) >= LAGS[-1]))
                acc["valid"].append(ok)
                acc["cont"].append(np.concatenate([ok[1:], [False]]))
                acc["vr"].append(pad(vt))
        for q in S.parts:
            q.pcache.clear()
    out = {"rS": np.concatenate(acc["rS"], 1), "rX": np.concatenate(acc["rX"], 1), "pS": np.concatenate(acc["pS"], 0), "pX": np.concatenate(acc["pX"], 0), "pO": np.concatenate(acc["pO"], 0), "valid": np.concatenate(acc["valid"]), "cont": np.concatenate(acc["cont"]), "vr": np.concatenate(acc["vr"]), "sd": sd, "thr": np.float32(thr), "lagS": np.array(acc["lagS"]), "lagX": np.array(acc["lagX"])}
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **out)
    return out


def select(q: np.ndarray, act: np.ndarray, tab: np.ndarray, valid: np.ndarray, cont: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    d = torch.cdist(torch.from_numpy(q).to(EV.DEV), torch.from_numpy(tab).to(EV.DEV)) ** 2 / q.shape[1]
    d = d.masked_fill(~torch.from_numpy(valid).to(EV.DEV)[None], float("inf"))
    dmin, jmin = (x.cpu().numpy() for x in d.min(1))
    d = d.cpu().numpy()
    idx, cost = np.full(len(q), -1, np.int64), np.zeros(len(q), np.float32)
    p = -1
    for t in range(len(q)):
        if not act[t]:
            p = -1
            continue
        j = int(jmin[t])
        if p >= 0 and cont[p] and d[t, p + 1] - lam <= dmin[t]:
            j = p + 1
        idx[t], cost[t], p = j, d[t, j], j
    return idx, cost


def control(idx: np.ndarray, vq: np.ndarray, valid: np.ndarray, cont: np.ndarray, vr: np.ndarray, g: np.random.Generator) -> np.ndarray:
    pool = {b: np.flatnonzero(valid & ((vr > 0.5) == b)) for b in (False, True)}
    out = np.full(len(idx), -1, np.int64)
    p = -1
    for t in range(len(idx)):
        if idx[t] < 0:
            p = -1
            continue
        keep = p >= 0 and cont[p] and idx[t] == idx[t - 1] + 1
        cand = pool[bool(vq[t] > 0.5)]
        p = p + 1 if keep else int(cand[g.integers(0, len(cand))]) if len(cand) else int(np.flatnonzero(valid)[g.integers(0, int(valid.sum()))])
        out[t] = p
    return out


def assemble(idx: np.ndarray, res: np.ndarray) -> np.ndarray:
    r = np.zeros((res.shape[0], len(idx)), np.float32)
    prev = np.zeros(res.shape[0], np.float32)
    off, age, p = np.zeros(res.shape[0], np.float32), XF, -1
    for t in range(len(idx)):
        j = int(idx[t])
        if j < 0:
            prev = 0.5 * prev
            r[:, t], p = prev, -1
            continue
        if p < 0 or j != p + 1:
            off, age = prev - res[:, j - 1], 0
        age = min(age + 1, XF + 1)
        prev = res[:, j] + off * (1.0 - age / (XF + 1))
        r[:, t], p = prev, j
    return r


def runs(idx: np.ndarray) -> float:
    a = idx[idx >= 0]
    if len(a) < 2:
        return 0.0
    return float(len(a) / (1 + int((np.diff(a) != 1).sum())))


@torch.no_grad()
def main() -> None:
    from sklearn.decomposition import PCA
    gen = EV.load_gen()
    S = EV.Ens(MK.SYS["base"], gen)
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    nv = int(os.environ.get("NV", "0"))
    voices = voices[:nv] if nv else voices
    pool: dict = {l: {a: [] for a in ("N",) + ARMS} for l in LY}
    pair: dict = {a: [] for a in ARMS}
    am: dict = {a: np.zeros(6) for a in ARMS}
    d2: dict = {a: [] for a in ARMS}
    rl: dict = {a: [] for a in ARMS}
    cs: dict = {a: [] for a in ARMS}
    sm: dict = {a: [] for a in ARMS}
    rng = np.random.default_rng(0)
    for v in voices:
        xn = R.load("N", v)
        hn = ssl(xn)
        for l in LY:
            pool[l]["N"].append(hn[l][::2])
        f = dict(np.load(ROOT / f"results/snv_p134/feat/{v}.npz"))
        tb = table(S, v)
        yk, n = f["yk"], f["yk"].shape[1]
        vq = (f["f0k"] > 0).astype(np.float32)
        act = yk[0] > float(tb["thr"])
        actT = f["yt"][0] > f["yt"][0].max() - 4.0
        qk, qo = phi(yk[:25], vq, tb["sd"]), phi(f["yt"][:25], (f["f0t"] > 0).astype(np.float32), tb["sd"])
        sel: dict = {}
        for kind in ("S", "X"):
            for ln, lam in LAM.items():
                if kind == "X" and ln != "l1":
                    continue
                sel[f"{kind}_{ln}"] = select(qk, act, tb["p" + kind], tb["valid"], tb["cont"], lam)
        sel["O_l1"] = select(qo, act, tb["pO"], tb["valid"], tb["cont"], LAM["l1"])
        sel["C_l1"] = (control(sel["S_l1"][0], vq, tb["valid"], tb["cont"], tb["vr"], rng), np.zeros(n, np.float32))
        for a in ARMS:
            if a == "T":
                y, f0 = f["yt"], f["f0t"]
            else:
                y, f0 = yk.copy(), f["f0k"]
                if a != "K":
                    kind, rows = a.split("_")[0], a.split("_")[1]
                    ln = a.split("_")[2] if a.count("_") == 2 else "l1"
                    idx, cost = sel[f"{kind}_{ln}"]
                    res = tb["rX"] if kind == "X" else tb["rS"]
                    r = assemble(idx, res)
                    y[ROWS[rows]] += r[ROWS[rows]]
                    rl[a].append(runs(idx))
                    cs[a].append(float(cost[idx >= 0].mean()) if (idx >= 0).any() else 0.0)
            am[a] += PF.amounts(y[:25], actT)
            d2[a].append(float(np.abs(np.diff(y[0], 2)).mean()))
            sm[a].append(sums(y[:25] * 10.0, f["yt"][:25] * 10.0))
            ym = torch.from_numpy(np.ascontiguousarray(y.astype(np.float32)))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), None, None), np.float32)
            if os.environ.get("P136_WAV") and a in os.environ["P136_WAV"].split(","):
                import soundfile as sf
                (OUT / "wav" / a).mkdir(parents=True, exist_ok=True)
                sf.write(OUT / "wav" / a / f"{v}.wav", np.clip(w, -0.99, 0.99), R.SR, subtype="PCM_16")
            h = ssl(w)
            for l in LY:
                pool[l][a].append(h[l][::2])
            hp = ssl(R.lag_align(w, xn))[12]
            m = min(len(hp), len(hn[12]))
            pair[a].append(float(1.0 - ((hp[:m] * hn[12][:m]).sum(1) / (np.linalg.norm(hp[:m], axis=1) * np.linalg.norm(hn[12][:m], axis=1) + 1e-9)).mean()))
        print(v, {a: round(pair[a][-1], 4) for a in ("K", "S_r7_l1", "S_r0_l1", "O_r0")}, "run", round(rl["S_r7_l1"][-1], 1), round(rl["S_r7_l2"][-1], 1), flush=True)
    names = ("lo_slow", "lo_fast", "mid_slow", "mid_fast", "hi_slow", "hi_fast")
    pk = [f"{g}|{b}" for g in ("r7_12", "r13_24") for b in ("lt2", "2_8")]
    out: dict = {"ssl12_paired": {a: round(float(np.mean(q)), 4) for a, q in pair.items()},
                 "amount_vs_teacher": {a: {nm: round(float(np.sqrt(x / y)), 3) for nm, x, y in zip(names, am[a], am["T"])} for a in ARMS if a != "T"},
                 "c0_d2_vs_teacher": {a: round(float(np.mean(np.array(d2[a]) / np.array(d2["T"]))), 3) for a in ARMS if a != "T"},
                 "run_len": {a: round(float(np.mean(q)), 1) for a, q in rl.items() if q}, "cost": {a: round(float(np.mean(q)), 4) for a, q in cs.items() if q},
                 "lost_fine_lt8": {a: round(lost({q: [sum(s[q][i] for s in sm[a]) for i in range(3)] for q in sm[a][0]}, pk), 4) for a in ARMS if a != "T"}}
    g = np.random.default_rng(0)
    test = [a for a in ARMS if a not in ("K", "T")]
    bs: dict = {a: [] for a in test}
    val: dict = {a: [] for a in test}
    for l in LY:
        pc = PCA(64, random_state=0).fit(np.concatenate(pool[l]["N"]))
        z = {a: [pc.transform(x) for x in pool[l][a]] for a in pool[l]}
        fd = {a: R.frechet(np.concatenate(z[a]), np.concatenate(z["N"])) for a in ARMS}
        out[f"fd{l}"] = {a: round(q, 2) for a, q in fd.items()}
        for a in test:
            val[a].append((fd["K"] - fd[a]) / (fd["K"] - fd["T"]))
        cur: dict = {a: [] for a in test}
        for _ in range(200):
            ix = g.integers(0, len(voices), len(voices))
            zz = {a: np.concatenate([z[a][i] for i in ix]) for a in z}
            f2 = {a: R.frechet(zz[a], zz["N"]) for a in ARMS}
            for a in test:
                cur[a].append((f2["K"] - f2[a]) / (f2["K"] - f2["T"]))
        for a in test:
            bs[a].append(np.array(cur[a]))
    out["fd_close"] = {a: {"value": round(float(np.mean(val[a])), 3), "by_layer": [round(float(q), 3) for q in val[a]], "ci": [round(float(np.quantile((bs[a][0] + bs[a][1]) / 2, q)), 3) for q in (0.025, 0.975)]} for a in test}
    for rows in ("r7", "r0"):
        dd = (bs[f"S_{rows}_l1"][0] + bs[f"S_{rows}_l1"][1]) / 2 - (bs[f"C_{rows}"][0] + bs[f"C_{rows}"][1]) / 2
        out[f"S_minus_C_{rows}"] = {"value": round(out["fd_close"][f"S_{rows}_l1"]["value"] - out["fd_close"][f"C_{rows}"]["value"], 3), "ci": [round(float(np.quantile(dd, q)), 3) for q in (0.025, 0.975)]}
    print("SUMMARY", json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (OUT / ("resid.json" if not nv else "resid_smoke.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))


def unit() -> None:
    res = np.arange(50, dtype=np.float32)[None] * 0.1
    idx = np.array([-1, -1, 10, 11, 12, 13, 14, 15, 30, 31, 32, 33, 34, 35, 36, -1, -1])
    r = assemble(idx, res)[0]
    assert abs(r[7] - 1.5) < 1e-6 and abs(r[14] - 3.6) < 1e-6, r
    assert abs(r[2] - 0.2 * 1.0 - 0.8 * 0.0) < 0.21 and np.abs(np.diff(r[7:10])).max() < 0.5, r
    assert abs(runs(idx) - 6.5) < 1e-6
    y = np.random.default_rng(0).normal(size=(25, 40)).astype(np.float32)
    p = phi(y, np.ones(40, np.float32), np.ones((KR, 1), np.float32))
    assert p.shape == (40, KR * len(LAGS) + 1) and np.allclose(p[20, KR:2 * KR], y[:KR, 17])
    print("unit ok")


if __name__ == "__main__":
    unit() if os.environ.get("P136_UNIT") else main()
