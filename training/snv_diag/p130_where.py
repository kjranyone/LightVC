"""段 P130 step a(diag): 本物の男声での乱れの在り処 = 前段の高さ・門・男声の写し・出力の高さの描き損ねを要因ごとに測り、高さだけ基準へ差し替えた音を作る。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p130_where.py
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

import librosa
import numpy as np
import pyworld
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import snv_out_guard as OG
import snv_p0_front as P
import snv_p1_eval as EV
from p97_probe import IN, SPS

ROOT = EV.ROOT
DEV = EV.DEV
OUT = ROOT / "results/snv_p130"
SYS = "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p125a_c", "snv_p125b_c", "snv_p125e_c"))
SYS0 = "ens:" + "|".join(("snv_p125a_c", "snv_p125b_c", "snv_p125e_c"))
KS = (0, 12)


def cents(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1200.0 * np.log2(np.maximum(a, 1e-6) / np.maximum(b, 1e-6))


def harvest(x: np.ndarray, lo: float, hi: float, n: int) -> np.ndarray:
    f, _ = pyworld.harvest(x.astype(np.float64), P.SR, f0_floor=lo, f0_ceil=hi, frame_period=1000.0 * P.H / P.SR)
    o = np.zeros(n, np.float32)
    m = min(n, len(f))
    o[:m] = f[:m]
    return o


def pyin(x: np.ndarray, lo: float, hi: float, n: int) -> np.ndarray:
    w = librosa.resample(x.astype(np.float32), orig_sr=P.SR, target_sr=16000)
    f, v, _ = librosa.pyin(w, fmin=lo, fmax=hi, sr=16000, frame_length=1024, hop_length=80, center=True)
    f = np.where(v & np.isfinite(f), np.nan_to_num(f, nan=0.0), 0.0).astype(np.float32)
    o = np.zeros(n, np.float32)
    m = min(n, len(f))
    o[:m] = f[:m]
    return o


def reference(x: np.ndarray, n: int, lo: float = 55.0, hi: float = 500.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, q = harvest(x, lo, hi, n), pyin(x, lo, hi, n)
    voiced = (h > 0) & (q > 0) & (np.abs(cents(h, q)) < 100.0)
    unvoiced = (h <= 0) & (q <= 0)
    return h, voiced, unvoiced


def shift(a: np.ndarray, d: int) -> np.ndarray:
    if d == 0:
        return a.copy()
    if d > 0:
        return np.concatenate([np.repeat(a[:1], d), a[:-d]])
    return np.concatenate([a[-d:], np.repeat(a[-1:], -d)])


def best_lag(c: np.ndarray, h: np.ndarray, voiced: np.ndarray, lags: range) -> int:
    best, bd = -1.0, 0
    for d in lags:
        hs, vs = shift(h, d), shift(voiced, d)
        m = vs & (c > 0)
        s = float((np.abs(cents(c[m], hs[m])) < 100.0).sum()) / max(1, int(vs.sum()))
        if s > best:
            best, bd = s, d
    return bd


def front_rates(c: np.ndarray, h: np.ndarray, voiced: np.ndarray, unvoiced: np.ndarray) -> dict:
    d = best_lag(c, h, voiced, range(0, 9))
    hs, vs, us = shift(h, d), shift(voiced, d), shift(unvoiced, d)
    both = vs & (c > 0)
    ce = np.abs(cents(c[both], hs[both]))
    nv = max(1, int(vs.sum()))
    return {"lag": d, "n_voiced": int(vs.sum()), "n_unvoiced": int(us.sum()), "miss": float((vs & (c <= 0)).sum()) / nv, "gross": float((ce > 100.0).sum()) / nv, "octave": float((ce > 500.0).sum()) / nv,
            "false": float((us & (c > 0)).sum()) / max(1, int(us.sum())), "false_of_all": float((us & (c > 0)).sum()) / len(c)}


def out_break(w: np.ndarray, cmd: np.ndarray, truth: np.ndarray, k: int) -> dict:
    n = len(cmd)
    r = 2.0 ** (k / 12)
    o = harvest(np.asarray(w, np.float32), 55.0 * r, min(1000.0, 500.0 * r), n)
    m0 = truth & (cmd > 0)
    best = None
    for d in range(-4, 9):
        os_ = shift(o, -d)
        ok = m0 & (os_ > 0)
        hit = float((np.abs(cents(os_[ok], cmd[ok] * r)) < 100.0).sum()) / max(1, int(m0.sum()))
        if best is None or hit > best[0]:
            best = (hit, d, float((m0 & (os_ <= 0)).sum()) / max(1, int(m0.sum())))
    return {"break": 1.0 - best[0], "unvoiced": best[2], "lag": best[1], "n": int(m0.sum())}


def oracle_utt(E: EV.Ens, u: dict, h: np.ndarray, d: int) -> dict:
    u2 = dict(u)
    hs = shift(h, d).astype(np.float32)
    for p in E.parts:
        f = p.prep(u)
        n = len(f["f0"])
        f0 = hs[:n]
        v = (f0 > 0).astype(np.float32)
        y = f["y"].copy()
        y[25:29] = y[25:29] * v[None]
        f2 = dict(f) | {"f0": f0, "v": v, "lf": np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32), "y": y}
        p.pcache[id(u2)] = (u2, f2)
    return u2


def copy_pesq(E: EV.Ens, u: dict) -> float:
    f = E.parts[0].prep(u)
    w = E.parts[0].render(f, torch.from_numpy(f["y"])[None].to(DEV), 0, u["wav"])
    return float(PE.wb_pesq_opt(u["wav"], w))


def sources() -> list[tuple[str, dict, list[dict]]]:
    rd = lambda p: np.fromfile(p, np.float32)
    out = []
    for i, sp in enumerate(SPS, 1):
        out.append((f"ear{i}", PE.raw_utt(rd(IN / sp / "in.f32")), [PE.raw_utt(rd(p)) for p in sorted((IN / sp / "op").glob("*.f32"))]))
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    lw = lambda s, c: PE.raw_utt(librosa.load(str(EV.T.FEAT / f"cv/{s['speaker']}_{c['name']}.wav"), sr=P.SR, mono=True)[0].astype(np.float32))
    for s in [q for q in man["speakers"] if q["split"] == "devA"][: int(os.environ.get("P130_NDEV", "16"))]:
        if s["speaker"][:8] in SPS:
            continue
        out.append((s["speaker"][:8], lw(s, s["src"][0]), [lw(s, c) for c in s["enroll"]]))
    return out


@torch.no_grad()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ear").mkdir(exist_ok=True)
    E = EV.Ens(SYS, EV.load_gen())
    E0 = EV.Ens(SYS0, E.parts[0].gen)
    rd = lambda p: np.fromfile(p, np.float32)
    tg = [PE.raw_utt(rd(p)) for p in sorted((IN / "tg").glob("*.f32"))]
    S = E.structure("tg", tg)
    S0 = E0.structure("tg0", tg)
    p_out = OG.speech_level([q["wav"] for q in tg])
    wr = lambda fn, w: sf.write(OUT / "ear" / fn, np.clip(w, -0.99, 0.99), EV.SR, subtype="PCM_16")
    rows: dict = {}
    anc = {}
    for v in ("ef100", "ef032"):
        u = PE.raw_utt(librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=EV.SR, mono=True)[0].astype(np.float32))
        n = len(E.prep(u)["f0"])
        h, vo, _u = reference(u["wav"], n, 80.0, 800.0)
        d = best_lag(E.prep(u)["f0"], h, vo, range(0, 9))
        anc[v] = {"front": front_rates(E.prep(u)["f0"], h, vo, _u), "copy": copy_pesq(E, u), "copy_oracle": copy_pesq(E, oracle_utt(E, u, h, d))}
        print("anchor", v, anc[v], flush=True)
    for name, u, enr in sources():
        f = E.prep(u)
        c, n = f["f0"], len(f["f0"])
        h, vo, un = reference(u["wav"], n)
        fr = front_rates(c, h, vo, un)
        d = fr["lag"]
        u2 = oracle_utt(E, u, h, d)
        voc = {"voc": f["f0_voc"], "env": np.where((f["f0_voc"] <= 0) & (c > 0), c, f["f0_voc"])}
        r = {"front": fr, "front_voc": front_rates(voc["voc"], h, vo, un), "front_env": front_rates(voc["env"], h, vo, un), "gate_open": float((f["gate"] > 0.5).mean()) if "gate" in f else None, "voiced_causal": float((c > 0).mean()), "copy": copy_pesq(E, u), "copy_oracle": copy_pesq(E, u2), "out": {}}
        p_in = OG.speech_level([e["wav"] for e in enr])
        truth = shift(vo, d)
        for k in KS:
            wp = OG.apply(u["wav"], np.asarray(E.convert(u, enr, S, k), np.float32), p_in, p_out)
            wo = OG.apply(u["wav"], np.asarray(E.convert(u2, enr, S, k), np.float32), p_in, p_out)
            wg = OG.apply(u["wav"], np.asarray(E0.convert(u, enr, S0, k), np.float32), p_in, p_out)
            r["out"][f"k{k}"] = {"product": out_break(wp, c, truth, k), "oracle": out_break(wo, E.prep(u2)["f0"], truth, k), "nogate": out_break(wg, u["f0"], truth, k)}
            r["out"][f"k{k}"]["nogate_vs_product_db"] = float(10 * np.log10(((wg[: len(wp)] - wp[: len(wg)]) ** 2).mean() / ((wp ** 2).mean() + 1e-12) + 1e-12))
            if name.startswith("ear"):
                g = float(np.sqrt((wp.astype(np.float64) ** 2).mean()) / (np.sqrt((wo.astype(np.float64) ** 2).mean()) + 1e-9))
                wr(f"{name}_k{k}_product.wav", wp)
                wr(f"{name}_k{k}_oracle.wav", wo * g)
                wr(f"{name}_k{k}_nogate.wav", wg * float(np.sqrt((wp.astype(np.float64) ** 2).mean()) / (np.sqrt((wg.astype(np.float64) ** 2).mean()) + 1e-9)))
        if name.startswith("ear"):
            wr(f"{name}_src.wav", u["wav"])
            fc = E.parts[0].prep(u)
            wr(f"{name}_copy.wav", E.parts[0].render(fc, torch.from_numpy(fc["y"])[None].to(DEV), 0, u["wav"]))
        rows[name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
        for p in E.parts:
            p.pcache.clear()
    mean = lambda fn: float(np.mean([fn(r) for r in rows.values()]))
    wsum = lambda key, den: float(sum(r["front"][key] * r["front"][den] for r in rows.values()) / max(1, sum(r["front"][den] for r in rows.values())))
    gates = [r["gate_open"] for r in rows.values() if r["gate_open"] is not None]
    summ = {
        "n_src": len(rows),
        "front_voc": {q: float(np.mean([r["front_voc"][q] for r in rows.values()])) for q in ("miss", "gross", "octave", "false")},
        "front_env": {q: float(np.mean([r["front_env"][q] for r in rows.values()])) for q in ("miss", "gross", "octave", "false")},
        "gate_open_n_ge_2pct": int(sum(1 for q in gates if q >= 0.02)),
        "front": {"miss": wsum("miss", "n_voiced"), "gross": wsum("gross", "n_voiced"), "octave": wsum("octave", "n_voiced"), "false": wsum("false", "n_unvoiced"), "false_of_all": mean(lambda r: r["front"]["false_of_all"]), "lag_median": float(np.median([r["front"]["lag"] for r in rows.values()]))},
        "gate_open": float(np.mean(gates)) if gates else None,
        "copy": {"male": mean(lambda r: r["copy"]), "male_oracle": mean(lambda r: r["copy_oracle"]), "anchor_female": float(np.mean([a["copy"] for a in anc.values()])), "anchor_female_oracle": float(np.mean([a["copy_oracle"] for a in anc.values()]))},
        "out_break": {f"k{k}": {a: mean(lambda r: r["out"][f"k{k}"][a]["break"]) for a in ("product", "oracle", "nogate")} for k in KS},
        "out_unvoiced": {f"k{k}": {a: mean(lambda r: r["out"][f"k{k}"][a]["unvoiced"]) for a in ("product", "oracle")} for k in KS},
    }
    fm = summ["front"]
    cp = summ["copy"]
    summ["suspect"] = {
        "f0": bool(fm["miss"] + fm["gross"] >= 0.05 or fm["false"] >= 0.10 or cp["male_oracle"] - cp["male"] >= 0.15),
        "gate": bool(summ["gate_open"] is not None and summ["gate_open"] >= 0.02),
        "copy": bool(cp["anchor_female"] - cp["male_oracle"] >= 0.30),
        "out": bool(max(summ["out_break"][f"k{k}"]["oracle"] for k in KS) >= 0.05),
    }
    print("SUMMARY", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    (OUT / "where.json").write_text(json.dumps({"summary": summ, "anchor": anc, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
