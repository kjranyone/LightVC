"""段 P128 step a・b(学習なし): 変換網の出力の包絡の動きの量の格子(行 × 因果の 3 帯)と質感の統計 TEX、量を戻す後段 Kgv。
事前登録 = results/snv_p128/prereg.yaml。出力 = results/snv_p128/tex_rows.json・gv_gain.npy。
P128_EVAL=<名前> を付けると step c の判定の形 = SNV_RCK の描画器で検証の 30 声の T・K・Kfull だけを描き、tex_rows.json(snv_p123_s)と声ごとに比べて results/snv_p128/tex_rows_<名前>.json に書く。
    cd training && SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_FEAT=data/snv_p_feat_v4 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 \
        SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_GUARD=1 uv run --no-sync python snv_diag/p128_tex.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from scipy.signal import lfilter, resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import snv_n2c_tex as TX
import snv_p0_front as P
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
OUT = ROOT / "results/snv_p128"
G = "+mask:snv_p126_gate_i80+fb:anch"
MEM = ("snv_p125a_c", "snv_p125b_c", "snv_p125e_c")
SYS = "ens:" + "|".join(f"{t}{G}" for t in MEM)
FR = EV.SR / P.H
FC = (8.0, 20.0)
BN = ("slow", "mid", "fast")
ROWG = {"r1_6": slice(0, 6), "r7_12": slice(6, 12), "r13_24": slice(12, 24)}


def lp(y: np.ndarray, fc: float) -> np.ndarray:
    a = 1.0 - float(np.exp(-2.0 * np.pi * fc / FR))
    zi = ((1.0 - a) * y[:, :1]).astype(np.float64)
    return lfilter([a], [1.0, a - 1.0], y.astype(np.float64), axis=-1, zi=zi)[0]


def parts(y: np.ndarray, m: np.ndarray) -> np.ndarray:
    l8, l20 = lp(y, FC[0]), lp(y, FC[1])
    return np.stack([l8 - m[:, None], l20 - l8, y - l20], 0)


def amount(y: np.ndarray, m: np.ndarray, vm: np.ndarray) -> np.ndarray:
    p = parts(y, m)[:, :, vm]
    return (p**2).mean(-1).T


def regain(y: np.ndarray, m: np.ndarray, g: np.ndarray) -> np.ndarray:
    p = parts(y, m)
    return (m[:, None] + (g.T[:, :, None] * p).sum(0)).astype(np.float32)


def ref_mean(us: list[dict]) -> np.ndarray:
    return np.concatenate([u["y"][1:25][:, u["f0"] > 0] for u in us], 1).mean(1)


def lw(p: Path) -> np.ndarray:
    return librosa.load(p, sr=EV.SR, mono=True)[0].astype(np.float32)


def to16(w: np.ndarray) -> np.ndarray:
    return resample_poly(w.astype(np.float64), 1, 3).astype(np.float32)


def boot(d: np.ndarray, e: np.ndarray | None = None) -> list[float]:
    rng = np.random.default_rng(0)
    out = []
    for _ in range(4000):
        i = rng.integers(0, len(d), len(d))
        out.append(float(d[i].mean() / e[i].mean()) if e is not None else float(d[i].mean()))
    return [round(float(np.quantile(out, 0.025)), 4), round(float(np.quantile(out, 0.975)), 4)]


def cross(S: EV.Ens, v: str) -> dict:
    refs = [PE.raw_utt(lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
    st = S.structure("t" + v, refs)
    x_tgt = lw(ROOT / f"data/snv_e1/{v}/t05.wav")
    tc = PE.raw_utt(x_tgt)
    u = PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav"))
    enr = [PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
    med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
    k_st = float(12.0 * np.log2(med(refs) / med([S.parts[0].prep(q) for q in enr])))
    ys = [p.convert(u, enr, s, k_st, with_y=True, draw=False)[1][:, :29].float() for p, s in zip(S.parts, st)]
    for p in S.parts:
        p.pcache.clear()
    return {"refs": refs, "x_tgt": x_tgt, "tc": tc, "ys": ys, "m": ref_mean(refs)}


def grid_summary(pk: np.ndarray, pt: np.ndarray) -> dict:
    r = np.sqrt(pk / pt)
    out = {f"{rn}|{b}": round(float(np.sqrt(pk[sl, i].sum() / pt[sl, i].sum())), 3) for rn, sl in ROWG.items() for i, b in enumerate(BN)}
    out |= {f"all|{b}": round(float(np.sqrt(pk[:, i].sum() / pt[:, i].sum())), 3) for i, b in enumerate(BN)}
    out["row_mean_of_ratio"] = {b: round(float(r[:, i].mean()), 3) for i, b in enumerate(BN)}
    return out


@torch.no_grad()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["SNV_F0V4"] = "1"
    gen = EV.load_gen()
    S = EV.Ens(SYS, gen)
    scale = np.load(ROOT / "results/snv_n2c/tex_scale.npy")
    rng = np.random.default_rng(0)
    z = rng.standard_normal((24, 400)).astype(np.float32)
    ident = float(np.abs(regain(z, z.mean(1), np.ones((24, 3))) - z).max())
    print("identity_maxabs", ident, flush=True)
    assert ident < 1e-5
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    tr, va = T.split(voices)
    trf = [v for v in tr if v.startswith("ef")]
    nv = int(os.environ.get("NV", "0"))
    nf = nv or 30
    fit = trf[:: max(1, len(trf) // nf)][:nf]
    val = [v for v in va if v.startswith("ef")]
    if nv:
        val = val[:nv]
    res: dict = {"prereg": "results/snv_p128/prereg.yaml", "identity_maxabs": ident, "fit_voices": fit, "val_voices": val, "rows": {}}
    ev = os.environ.get("P128_EVAL", "")
    if ev:
        fit = []
        res["rck"] = os.environ.get("SNV_RCK", "")
    pk, pt, pk_m = np.zeros((24, 3)), np.zeros((24, 3)), [np.zeros((24, 3)) for _ in MEM]
    for v in fit:
        c = cross(S, v)
        n = min(c["ys"][0].shape[-1], c["tc"]["y"].shape[1])
        vm = c["tc"]["f0"][:n] > 0
        k = (sum(c["ys"]) / 3)[0, 1:25, :n].cpu().numpy()
        pk += amount(k, c["m"], vm)
        pt += amount(c["tc"]["y"][1:25, :n], c["m"], vm)
        for i, y in enumerate(c["ys"]):
            pk_m[i] += amount(y[0, 1:25, :n].cpu().numpy(), c["m"], vm)
        print("fit", v, flush=True)
    if ev:
        gain = np.load(OUT / "gv_gain.npy").astype(np.float64)
        shrink = np.ones_like(gain)
    else:
        ratio = np.sqrt(pk / pt)
        gain = np.clip(1.0 / ratio, 1.0, 2.0)
        shrink = np.clip(ratio, 0.5, 1.0)
        np.save(OUT / "gv_gain.npy", gain.astype(np.float32))
        res["fit"] = {"ens": grid_summary(pk, pt), **{t: grid_summary(q, pt) for t, q in zip(MEM, pk_m)}, "ratio": np.round(ratio, 3).tolist(), "gain": np.round(gain, 3).tolist()}
        print("FIT", json.dumps({k: res["fit"][k] for k in ("ens", *MEM)}, ensure_ascii=False), flush=True)
    vk, vt, vg = np.zeros((24, 3)), np.zeros((24, 3)), np.zeros((24, 3))
    for v in val:
        c = cross(S, v)
        d_h = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        fh = d_h["f0"].astype(np.float32)
        fh = np.concatenate([fh[:1], fh[:-1]])
        per_t = np.concatenate([d_h["per"][:, :1], d_h["per"][:, :-1]], 1)
        y_t = T.to_y(d_h["env"], per_t, fh)
        n = min(c["ys"][0].shape[-1], y_t.shape[1], len(fh), c["tc"]["y"].shape[1])
        f0 = fh[:n]
        vm = c["tc"]["f0"][:n] > 0
        tn = y_t[:29, :n].astype(np.float32)
        kn = (sum(c["ys"]) / 3)[0, :, :n].cpu().numpy().astype(np.float32)
        ka = c["ys"][0][0, :, :n].cpu().numpy().astype(np.float32)
        kg = regain(kn[1:25], c["m"], gain)
        vk += amount(kn[1:25], c["m"], vm)
        vt += amount(c["tc"]["y"][1:25, :n], c["m"], vm)
        vg += amount(kg, c["m"], vm)
        env_of = lambda e: np.concatenate([tn[:1], e, tn[25:]], 0)
        arms = {"T": tn, "K": env_of(kn[1:25]), "Ka": env_of(ka[1:25]), "Tdef": env_of(regain(tn[1:25], c["m"], shrink)), "Kgv": env_of(kg),
                "Kfull": kn, "Kgvfull": np.concatenate([kn[:1], kg, kn[25:]], 0)}
        if ev:
            arms = {a: arms[a] for a in ("T", "K", "Kfull")}
        vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
        lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
        x = c["x_tgt"][: n * P.H]
        x16 = to16(x)
        st_x = TX.tex_stats(x16)
        r: dict = {}
        for an, yn in arms.items():
            ym = torch.from_numpy(yn.astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(f0)[None].to(EV.DEV), None), np.float32)
            w16 = to16(w[: n * P.H])
            st_w = TX.tex_stats(w16)
            r[an] = {"tex": round(TX.tex_dist(st_w, st_x, scale), 4), "pesq": PE.wb_pesq_opt(x, w), "mel_l1": round(TX.mel_l1(w16, x16), 4),
                     **{f"tex_{g}": round(TX.tex_dist(st_w, st_x, scale, sl), 4) for g, sl in TX.GROUPS.items()}}
        res["rows"][v] = r
        print(v, json.dumps({a: [e["tex"], e["pesq"]] for a, e in r.items()}), flush=True)
        (OUT / (f"tex_rows_{ev}.json" if ev else "tex_rows.json")).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    if ev:
        old = json.loads((OUT / "tex_rows.json").read_text())["rows"]
        col = lambda rows, a, key: np.array([rows[v][a][key] for v in val], float)
        summ = {a: {key: round(float(col(res["rows"], a, key).mean()), 4) for key in res["rows"][val[0]][a]} for a in ("T", "K", "Kfull")}
        base = {a: {key: round(float(col(old, a, key).mean()), 4) for key in ("tex", "pesq", "mel_l1")} for a in ("T", "K", "Kfull", "Kgvfull")}
        num, den = col(old, "Kfull", "tex") - col(res["rows"], "Kfull", "tex"), col(old, "Kfull", "tex") - col(old, "T", "tex")
        dp = col(res["rows"], "Kfull", "pesq") - col(old, "Kfull", "pesq")
        dt = col(res["rows"], "T", "tex") - col(old, "T", "tex")
        lines = {"f_y": round(float(num.mean() / den.mean()), 4), "f_y_ci95": boot(num, den), "pesq_Kfull_new_minus_old": round(float(dp.mean()), 4), "pesq_ci95": boot(dp),
                 "tex_T_new_minus_old": round(float(dt.mean()), 4), "pesq_T_new": summ["T"]["pesq"],
                 "f_y_Kenv": round(float((col(old, "K", "tex") - col(res["rows"], "K", "tex")).mean() / (col(old, "K", "tex") - col(old, "T", "tex")).mean()), 4)}
        lines["tex_pass"] = bool(lines["f_y"] >= 0.30 and lines["f_y_ci95"][0] > 0.15)
        lines["pesq_pass"] = bool(lines["pesq_Kfull_new_minus_old"] >= -0.05)
        lines["copy_tex_pass"] = bool(lines["tex_T_new_minus_old"] <= 0.02)
        res["summary"], res["baseline"], res["lines"] = summ, base, lines
        print("SUMMARY", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
        print("BASELINE", json.dumps(base, ensure_ascii=False), flush=True)
        print("LINES", json.dumps(lines, ensure_ascii=False, indent=1), flush=True)
        (OUT / f"tex_rows_{ev}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        return
    res["val"] = {"K": grid_summary(vk, vt), "Kgv": grid_summary(vg, vt)}
    print("VAL", json.dumps(res["val"], ensure_ascii=False), flush=True)
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    spk = [s for s in man["speakers"] if s["split"] == "devA"][: (nv or 16)]
    tgts = json.loads((EV.A1 / "convert_meta.json").read_text())["targets"][:4]
    trefs = {t: [EV.utt(f"a0/{t}_{j}") for j in (0, 1, 2)] for t in tgts}
    nat = np.zeros((24, 3))
    cnt = 0
    for t in tgts:
        for j in range(3):
            m = ref_mean([trefs[t][i] for i in range(3) if i != j])
            nat += amount(trefs[t][j]["y"][1:25], m, trefs[t][j]["f0"] > 0)
            cnt += 1
    nat /= cnt
    stt = {t: S.structure(t, trefs[t]) for t in tgts}
    res["real"] = {}
    for k in (0, 12):
        rk, c2 = np.zeros((24, 3)), 0
        for i, s in enumerate(spk):
            ld = lambda c: T.load_utt(T.FEAT / f"cv/{s['speaker']}_{c['name']}.npz") | {"wav_path": str(T.FEAT / f"cv/{s['speaker']}_{c['name']}.wav")}
            u, enr = ld(s["src"][0]), [ld(c) for c in s["enroll"]]
            for t in (tgts[i % 4], tgts[(i + 2) % 4]):
                yo = sum(p.convert(u, enr, st_, k, with_y=True, draw=False)[1][:, :29].float() for p, st_ in zip(S.parts, stt[t])) / 3
                yo = yo[0, 1:25].cpu().numpy()
                n = min(yo.shape[1], len(u["f0"]))
                rk += amount(yo[:, :n], ref_mean(trefs[t]), u["f0"][:n] > 0)
                c2 += 1
            for p in S.parts:
                p.pcache.clear()
        res["real"][f"k{k}"] = grid_summary(rk / c2, nat)
        print("REAL", k, json.dumps(res["real"][f"k{k}"], ensure_ascii=False), flush=True)
    col = lambda a, key: np.array([res["rows"][v][a][key] for v in val], float)
    summ = {a: {key: round(float(col(a, key).mean()), 4) for key in res["rows"][val[0]][a]} for a in res["rows"][val[0]]}
    d_k, d_gv, d_def = col("K", "tex") - col("T", "tex"), col("K", "tex") - col("Kgv", "tex"), col("T", "pesq") - col("Tdef", "pesq")
    f_gv = float(d_gv.mean() / d_k.mean())
    lines = {
        "identity": {"maxabs": ident, "pesq_T": summ["T"]["pesq"], "pass": bool(ident < 1e-5 and summ["T"]["pesq"] >= 3.4)},
        "gap": {"mean": round(float(d_k.mean()), 4), "ci95": boot(d_k), "pass": bool(d_k.mean() > 0 and boot(d_k)[0] > 0)},
        "amount": {"f_gv": round(f_gv, 4), "f_gv_ci95": boot(d_gv, d_k), "pesq_T_minus_Tdef": round(float(d_def.mean()), 4), "pesq_ci95": boot(d_def),
                   "tex_Tdef_minus_T": round(float((col("Tdef", "tex") - col("T", "tex")).mean()), 4)},
    }
    a = lines["amount"]
    a["pass"] = bool(a["f_gv"] >= 0.30 and a["f_gv_ci95"][0] > 0.15 and a["pesq_T_minus_Tdef"] >= 0.10 and a["pesq_ci95"][0] > 0.05)
    res["summary"], res["lines"] = summ, lines
    print("SUMMARY", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    print("LINES", json.dumps(lines, ensure_ascii=False, indent=1), flush=True)
    (OUT / "tex_rows.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
