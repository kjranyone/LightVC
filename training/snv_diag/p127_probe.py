"""段 P127 step b(診断・声ごとの小さな当てはめ・results/snv_p127/prereg.yaml):
符号の道の各段(源の前段の包絡 → CPC の文脈 → PCA 32 → 白くして級で正規化した符号)から、同じ声の包絡を声ごとの因果の探りで当て、回路 C の出力と比べる。
    cd training && SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_FEAT=data/snv_p_feat_v4 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 \
      SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p127_probe.py
NV=n で先頭の n 声だけ(試走)。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import snv_p0_front as P
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
G = "+mask:snv_p126_gate_i80+fb:anch"
MEM = ("snv_p125a_c", "snv_p125b_c", "snv_p125e_c")
SYS = "ens:" + "|".join(f"{t}{G}" for t in MEM)
LAGS = (0, 1, 2, 3, 4, 6, 8, 12)
BANDS = {"lt8": (0.0, 8.0), "8_20": (8.0, 20.0), "20_100": (20.0, 100.01)}
FR = EV.SR / P.H
STAGES = ("none", "y", "ctx", "pca", "code")
SETS = {"ref3": (0, 1, 2), "all9": (0, 1, 2, 3, 4, 6, 7, 8, 9)}
TEST = 5
LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
PESQ_PROBES = (("none", "all9", "ridge"), ("y", "all9", "ridge"), ("ctx", "all9", "ridge"), ("pca", "all9", "ridge"), ("code", "all9", "ridge"), ("code", "ref3", "ridge"), ("code", "all9", "mlp"), ("ctx", "all9", "mlp"))


def band(z: np.ndarray, lo: float, hi: float) -> np.ndarray:
    n = z.shape[-1]
    Z = np.fft.rfft(z - z.mean(-1, keepdims=True), axis=-1)
    f = np.fft.rfftfreq(n, 1.0 / FR)
    Z[..., ~((f >= lo) & (f < hi))] = 0
    return np.fft.irfft(Z, n, axis=-1)


def lagstack(z: np.ndarray) -> np.ndarray:
    idx = np.arange(z.shape[1])
    return np.concatenate([z[:, np.maximum(idx - l, 0)] for l in LAGS], 0)


def lag_test() -> None:
    z = np.arange(40, dtype=np.float32).reshape(2, 20) ** 1.5
    s = lagstack(z)
    assert s.shape == (2 * len(LAGS), 20)
    for i, l in enumerate(LAGS):
        blk = s[2 * i : 2 * i + 2]
        assert np.array_equal(blk[:, l:], z[:, : 20 - l]), l
        assert (l == 0) == np.array_equal(blk, z), l
    print("lag_test ok", flush=True)


def metrics(pred: np.ndarray, tgt: np.ndarray) -> dict:
    out = {"l1_25": round(float(np.abs(pred - tgt).mean()), 5), "l1_env": round(float(np.abs(pred[1:] - tgt[1:]).mean()), 5)}
    for bn, (lo, hi) in BANDS.items():
        kb, tb = band(pred[1:25], lo, hi), band(tgt[1:25], lo, hi)
        out[f"corr_{bn}"] = round(float(np.corrcoef(kb.ravel(), tb.ravel())[0, 1]), 4)
        out[f"ratio_{bn}"] = round(float(np.sqrt((kb**2).mean() / (tb**2).mean())), 4)
        out[f"err_{bn}"] = round(float(((kb - tb) ** 2).mean()), 6)
    return out


@torch.no_grad()
def stages(p: EV.System, u: dict, stat: list[dict], k: float) -> dict:
    s = p.prep(u)
    y = torch.from_numpy(s["y"])[None].to(EV.DEV)
    v = torch.from_numpy(s["v"])[None].to(EV.DEV)
    yin = torch.from_numpy(p.warp(p.cy(s))["y"])[None].to(EV.DEV) if (p.aw or p.cs or p.envc) else y
    st = p.op_stat(stat)
    c = p.Pl.ctx(yin, v)
    lf = torch.from_numpy(s["lf"])[None].to(EV.DEV) + k * T.LN2_12 * v
    f = lambda z: z[0].float().cpu().numpy()
    return {"y": f(y[:, :25]), "ctx": f(c), "pca": f(p.Pl.stack(c, st[0])), "code": f(p.Pl.feat(yin, v, st)), "aux": np.stack([f(lf), f(v)], 0), "_code_t": p.Pl.feat(yin, v, st), "_lf": lf, "_v": v}


def feats(sd: dict, stage: str, n: int) -> np.ndarray:
    z = sd["aux"][:, :n] if stage == "none" else np.concatenate([sd[stage][:, :n], sd["aux"][:, :n]], 0)
    return lagstack(z).T.astype(np.float32)


def ridge(Xs: list[torch.Tensor], Ys: list[torch.Tensor], Xt: torch.Tensor) -> tuple[torch.Tensor, float]:
    def fit(X: torch.Tensor, Y: torch.Tensor, lam: float):
        mu, sd, my = X.mean(0), X.std(0).clamp(min=1e-4), Y.mean(0)
        Z = ((X - mu) / sd).double()
        A = Z.T @ Z + lam * Z.shape[0] * torch.eye(Z.shape[1], dtype=torch.float64, device=Z.device)
        W = torch.linalg.solve(A, Z.T @ (Y - my).double()).float()
        return lambda Q: ((Q - mu) / sd) @ W + my

    nf = min(3, len(Xs))
    folds = [list(range(i, len(Xs), nf)) for i in range(nf)]
    best, bl = None, LAMS[0]
    for lam in LAMS:
        e = 0.0
        for fo in folds:
            tr = [i for i in range(len(Xs)) if i not in fo]
            g = fit(torch.cat([Xs[i] for i in tr]), torch.cat([Ys[i] for i in tr]), lam)
            e += float(sum(((g(Xs[i]) - Ys[i]) ** 2).sum() for i in fo))
        if best is None or e < best:
            best, bl = e, lam
    return fit(torch.cat(Xs), torch.cat(Ys), bl)(Xt), bl


def mlp(Xs: list[torch.Tensor], Ys: list[torch.Tensor], Xt: torch.Tensor) -> torch.Tensor:
    torch.manual_seed(0)
    X, Y = torch.cat(Xs), torch.cat(Ys)
    mu, sd, my = X.mean(0), X.std(0).clamp(min=1e-4), Y.mean(0)
    Z = (X - mu) / sd
    net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, Y.shape[1])).to(X.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    g = torch.Generator(device="cpu").manual_seed(0)
    with torch.enable_grad():
        for _ in range(600):
            i = torch.randint(0, Z.shape[0], (2048,), generator=g).to(X.device)
            loss = ((net(Z[i]) - (Y[i] - my)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return net.eval()((Xt - mu) / sd) + my


@torch.no_grad()
def main() -> None:
    lag_test()
    out = ROOT / "results/snv_p127"
    out.mkdir(parents=True, exist_ok=True)
    os.environ["SNV_F0V4"] = "1"
    gen = EV.load_gen()
    S = EV.Ens(SYS, gen)
    lw = lambda p: librosa.load(p, sr=EV.SR, mono=True)[0].astype(np.float32)
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    nv = int(os.environ.get("NV", "0"))
    val = val[:nv] if nv else val
    print("voices", len(val), val, flush=True)
    med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
    td = lambda a: torch.from_numpy(a).to(EV.DEV)
    rows: dict = {}
    for v in val:
        cu = {j: PE.raw_utt(lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in range(10)}
        xu = {j: PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in range(10)}
        refs, enr_x = [cu[j] for j in (0, 1, 2)], [xu[j] for j in (0, 1, 2)]
        st = S.structure("t" + v, refs)
        k_x = float(12.0 * np.log2(med(refs) / med([S.parts[0].prep(q) for q in enr_x])))
        x_tgt = lw(ROOT / f"data/snv_e1/{v}/t05.wav")
        d_h = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        fh = d_h["f0"].astype(np.float32)
        fh = np.concatenate([fh[:1], fh[:-1]])
        y_t = T.to_y(d_h["env"], np.concatenate([d_h["per"][:, :1], d_h["per"][:, :-1]], 1), fh)
        conds = {"self": (cu, refs, 0.0), "cross": (xu, enr_x, k_x)}
        r: dict = {"k_x": round(k_x, 3)}
        nt = min(cu[TEST]["y"].shape[1], xu[TEST]["y"].shape[1], y_t.shape[1], len(fh))
        ytc = cu[TEST]["y"][:25, :nt]
        Tm = td(y_t[:29, :nt])[None]
        f0 = fh[:nt]
        vv = td((f0 > 0).astype(np.float32))[None]
        lf = td(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None]

        def pesq_env(env25: np.ndarray) -> float:
            ym = torch.cat([Tm[:, :1], td(env25[1:25].astype(np.float32))[None], Tm[:, 25:]], 1)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, td(f0)[None], None), np.float32)
            return PE.wb_pesq_opt(x_tgt[: nt * P.H], w)

        r["pesq_T"] = pesq_env(y_t[:25, :nt])
        r["pesq_causal_copy_env"] = pesq_env(ytc)
        for cn, (us, stat, k) in conds.items():
            rc: dict = {}
            couts = []
            for mi, (p, s_) in enumerate(zip(S.parts, st)):
                yo = p.convert(us[TEST], stat, s_, k, with_y=True, draw=False)[1][0, :25, :nt].float().cpu().numpy()
                couts.append(yo)
                sdt = stages(p, us[TEST], stat, k)
                ym = p.C(p.Pl.proj(sdt["_code_t"].transpose(1, 2)).transpose(1, 2), sdt["_lf"], sdt["_v"], s_)[0, :25, :nt].float().cpu().numpy()
                m: dict = {"C": metrics(yo, ytc), "C_vs_manual_maxabs": round(float(np.abs(yo - ym).max()), 5)}
                if mi == 0:
                    m["C"]["pesq_kenv"] = pesq_env(yo)
                sds = {j: stages(p, us[j], stat, k) for j in SETS["all9"]}
                for sg in STAGES:
                    Xt = td(feats(sdt, sg, nt))
                    for sn, js in SETS.items():
                        Xs, Ys = [], []
                        for j in js:
                            n = min(sds[j]["aux"].shape[1], cu[j]["y"].shape[1])
                            Xs.append(td(feats(sds[j], sg, n)))
                            Ys.append(td(cu[j]["y"][:25, :n].T.astype(np.float32)))
                        pr, lam = ridge(Xs, Ys, Xt)
                        pr = pr.T.cpu().numpy()
                        e = metrics(pr, ytc) | {"lam": lam}
                        if mi == 0 and (sg, sn, "ridge") in PESQ_PROBES:
                            e["pesq_kenv"] = pesq_env(pr)
                        m[f"{sg}|{sn}|ridge"] = e
                        if sn == "all9" and sg in ("ctx", "code", "pca"):
                            pm = mlp(Xs, Ys, Xt).T.cpu().numpy()
                            e = metrics(pm, ytc)
                            if mi == 0 and (sg, sn, "mlp") in PESQ_PROBES:
                                e["pesq_kenv"] = pesq_env(pm)
                            m[f"{sg}|{sn}|mlp"] = e
                rc[MEM[mi]] = m
                p.pcache.clear()
            mean = np.mean(couts, 0)
            rc["ens"] = {"C": metrics(mean, ytc) | {"pesq_kenv": pesq_env(mean)}}
            r[cn] = rc
        rows[v] = r
        print(v, json.dumps(r, ensure_ascii=False), flush=True)
        (out / "probe_rows.json").write_text(json.dumps({"voices": list(rows), "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
