"""段 P129 step a(学習なし・diag): 足りない包絡の動きの正体(高さの位相で決まる成分の割合 S)と、質感の統計 TEX の差の同じ向きのずれの分。
事前登録 = results/snv_p129/prereg.yaml。出力 = results/snv_p129/detail.json。
    cd training && SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_FEAT=data/snv_p_feat_v4 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 \
        SNV_F0V4=1 SNV_GUARD=1 uv run --no-sync python snv_diag/p129_detail.py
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
import snv_n2c_tex as TX
import snv_p0_front as P
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
OUT = ROOT / "results/snv_p129"
FR = PT.FR
WIN, HOPW = 24, 12
RG = {"c0": slice(0, 1), "r1_6": slice(1, 7), "r7_12": slice(7, 13), "r13_24": slice(13, 25), "r7_24": slice(7, 25)}
BANDS = ("mid", "fast")
RCKS = {"old": "results/snv_p123_s/snap/ema_20k.pt", "new": "results/snv_p128_y/snap/ema_20k.pt"}
ARMS = ("T", "K", "Kfull", "Kgvfull", "Tdef")


def bands(y: np.ndarray) -> np.ndarray:
    l8, l20 = PT.lp(y, PT.FC[0]), PT.lp(y, PT.FC[1])
    return np.stack([l20 - l8, y - l20], 0)


def phase(f0: np.ndarray, semis: float) -> np.ndarray:
    return 2.0 * np.pi * np.cumsum(f0.astype(np.float64) * 2.0 ** (semis / 12.0) / FR)


def fit(b: np.ndarray, f0: np.ndarray, semis: float) -> tuple[np.ndarray, np.ndarray]:
    ph = phase(f0, semis)
    v = f0 > 0
    sse, sst = np.zeros(b.shape[:2]), np.zeros(b.shape[:2])
    for s in range(0, len(f0) - WIN + 1, HOPW):
        if not v[s:s + WIN].all():
            continue
        p = ph[s:s + WIN]
        X = np.stack([np.cos(p), np.sin(p), np.cos(2 * p), np.sin(2 * p), np.ones(WIN)], 1)
        Y = b[:, :, s:s + WIN].reshape(-1, WIN).T
        r = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
        sse += (r**2).sum(0).reshape(b.shape[:2])
        sst += ((Y - Y.mean(0)) ** 2).sum(0).reshape(b.shape[:2])
    return sse, sst


def acc(y: np.ndarray, f0: np.ndarray, inj: float | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    b = bands(y[:25].astype(np.float64))
    if inj is not None:
        rms = np.sqrt((b[1][:, f0 > 0] ** 2).mean(1, keepdims=True))
        b[1] = np.sqrt(2.0) * rms * np.cos(phase(f0, inj)[None] + rng.uniform(0, 2 * np.pi, (25, 1)))
    e0, t0 = fit(b, f0, 0.0)
    e1, _ = fit(b, f0, 1.0)
    e2, _ = fit(b, f0, -1.0)
    return np.stack([e0, 0.5 * (e1 + e2), t0], 0)


def share(a: np.ndarray) -> dict:
    out = {}
    for rn, sl in RG.items():
        for i, bn in enumerate(BANDS):
            e, en, t = (float(a[j, i, sl].sum()) for j in range(3))
            r2, r2n = 1.0 - e / max(t, 1e-12), 1.0 - en / max(t, 1e-12)
            out[f"{rn}|{bn}"] = {"r2": round(r2, 4), "r2_null": round(r2n, 4), "S": round((r2 - r2n) / max(1.0 - r2n, 1e-9), 4)}
    return out


def boot_s(per: list[np.ndarray], key: tuple[slice, int]) -> list[float]:
    rng = np.random.default_rng(0)
    sl, i = key
    A = np.stack([a[:, i, sl].sum(-1) for a in per], 0)
    out = []
    for _ in range(2000):
        e, en, t = A[rng.integers(0, len(A), len(A))].sum(0)
        out.append((en - e) / max(en, 1e-12))
    return [round(float(np.quantile(out, 0.025)), 4), round(float(np.quantile(out, 0.975)), 4)]


def harmonic_wave(f0: np.ndarray, octave: float) -> np.ndarray:
    f = np.repeat(f0.astype(np.float64) * 2.0**octave, P.H)
    ph = 2.0 * np.pi * np.cumsum(f / EV.SR)
    w = sum(np.sin(h * ph) / h * (h * f < 10000) for h in range(1, 21)) * (f > 0)
    rng = np.random.default_rng(1)
    return (0.1 * w + 1e-4 * rng.standard_normal(len(w))).astype(np.float32)


def sys_tex(Z: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    m = np.abs(Z.mean(0))
    nul = np.mean([np.abs((Z * rng.choice([-1.0, 1.0], (len(Z), 1))).mean(0)) for _ in range(200)], 0)
    return {g: {"tex": round(float(np.abs(Z[:, sl]).mean()), 4), "B": round(float(m[sl].mean()), 4), "B_null": round(float(nul[sl].mean()), 4), "signed": round(float(Z[:, sl].mean()), 4)} for g, sl in TX.GROUPS.items()}


@torch.no_grad()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["SNV_F0V4"] = "1"
    gens = {}
    for name, ck in RCKS.items():
        os.environ["SNV_RCK"] = ck
        gens[name] = EV.load_gen()
    S = EV.Ens(PT.SYS, gens["old"])
    scale = np.load(ROOT / "results/snv_n2c/tex_scale.npy")
    gain = np.load(ROOT / "results/snv_p128/gv_gain.npy").astype(np.float64)
    ratio = np.clip(1.0 / gain, 0.5, 1.0)
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    _, va = T.split(voices)
    val = [v for v in va if v.startswith("ef")]
    nv = int(os.environ.get("NV", "0"))
    if nv:
        val = val[:nv]
    rng = np.random.default_rng(0)
    A: dict = {k: [] for k in ("truth", "product", "inject", "inject_off", "front_same", "front_oct_down")}
    Z: dict = {f"{g}|{a}": [] for g in RCKS for a in ARMS}
    res: dict = {"prereg": "results/snv_p129/prereg.yaml", "val_voices": val}
    for v in val:
        c = PT.cross(S, v)
        d_h = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        fh0 = d_h["f0"].astype(np.float32)
        fh = np.concatenate([fh0[:1], fh0[:-1]])
        per_t = np.concatenate([d_h["per"][:, :1], d_h["per"][:, :-1]], 1)
        y_t = T.to_y(d_h["env"], per_t, fh)
        n = min(c["ys"][0].shape[-1], y_t.shape[1], len(fh), c["tc"]["y"].shape[1])
        f0 = fh[:n]
        kn = (sum(c["ys"]) / 3)[0, :, :n].cpu().numpy().astype(np.float32)
        yt = c["tc"]["y"][:, :n]
        A["truth"].append(acc(yt, fh0[:n]))
        A["product"].append(acc(kn, fh0[:n]))
        A["inject"].append(acc(yt, fh0[:n], 0.0, rng))
        A["inject_off"].append(acc(yt, fh0[:n], 2.0, rng))
        if len(A["front_same"]) < 8:
            for key, oc in (("front_same", 0.0), ("front_oct_down", -1.0)):
                u = PE.raw_utt(harmonic_wave(fh0[:n], oc))
                m = min(n, u["y"].shape[1])
                A[key].append(acc(u["y"][:, :m], fh0[:m] * 2.0**oc))
        tn = y_t[:29, :n].astype(np.float32)
        kg = PT.regain(kn[1:25], c["m"], gain)
        env_of = lambda e: np.concatenate([tn[:1], e, tn[25:]], 0)
        arms = {"T": tn, "K": env_of(kn[1:25]), "Kfull": kn, "Kgvfull": np.concatenate([kn[:1], kg, kn[25:]], 0), "Tdef": env_of(PT.regain(tn[1:25], c["m"], ratio))}
        vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
        lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
        st_x = TX.tex_stats(PT.to16(c["x_tgt"][: n * P.H]))
        for gname, gen in gens.items():
            for an, yn in arms.items():
                ym = torch.from_numpy(yn.astype(np.float32))[None].to(EV.DEV)
                cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
                w = np.asarray(EV.draw(gen, cond, torch.from_numpy(f0)[None].to(EV.DEV), None), np.float32)
                Z[f"{gname}|{an}"].append((TX.tex_stats(PT.to16(w[: n * P.H])) - st_x) / scale)
        print(v, json.dumps({k: share(A[k][-1])["r7_24|fast"]["S"] for k in ("truth", "product", "inject", "inject_off")}), round(float(np.abs(Z["old|Kfull"][-1]).mean()), 4), flush=True)
    res["phase"] = {k: share(np.sum(a, 0)) for k, a in A.items()}
    res["phase_ci95"] = {k: {f"{rn}|fast": boot_s(A[k], (RG[rn], 1)) for rn in RG} for k in ("truth", "product")}
    res["systematic_tex"] = {k: sys_tex(np.stack(z, 0)) for k, z in Z.items()}
    s_line = res["phase"]["truth"]["r7_24|fast"]["S"]
    tool = bool(res["phase"]["inject"]["r7_24|fast"]["S"] >= 0.8 and res["phase"]["inject_off"]["r7_24|fast"]["S"] <= 0.1)
    res["lines"] = {"tool": {"inject": res["phase"]["inject"]["r7_24|fast"], "inject_off": res["phase"]["inject_off"]["r7_24|fast"], "pass": tool},
                    "S": {"value": s_line, "ci95": res["phase_ci95"]["truth"]["r7_24|fast"]},
                    "fork": "F_tool" if not tool else "F_phase" if s_line >= 0.5 else "F_stoch" if s_line < 0.2 else "F_mix"}
    for k, e in res["phase"].items():
        print("PHASE", k, json.dumps({q: [w["r2"], w["r2_null"], w["S"]] for q, w in e.items()}), flush=True)
    for k, e in res["systematic_tex"].items():
        print("SYS", k, json.dumps(e), flush=True)
    print("LINES", json.dumps(res["lines"], ensure_ascii=False, indent=1), flush=True)
    (OUT / "detail.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
