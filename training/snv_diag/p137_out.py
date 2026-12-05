"""段 P137 step c(diag): devA の 17〜76 番目の 60 人で、腕(P137_ARM = product / cand / candf)の変換の出力の高さを harvest で読み、源の読み × 2^(k/12) と比べる(無声で描く率・粗い誤り・倍・半分)。腕ごとに 1 回ずつ走らせ、stat で対差を出す。登録は results/snv_p137/prereg.yaml。
    cd training && P137_ARM=product SNV_DEV=cuda SNV_GUARD=1 uv run --no-sync python snv_diag/p137_out.py
    cd training && P137_ARM=candf SNV_F0V5=results/snv_p132_t3/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_DEV=cuda SNV_GUARD=1 uv run --no-sync python snv_diag/p137_out.py
    cd training && uv run --no-sync python snv_diag/p137_out.py stat
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ARM = os.environ.get("P137_ARM", "product")
SET = os.environ.get("P137_SET", "dev")
KS = (0, 12)
KEYS = ("uv", "gross", "up", "down")


def stat() -> None:
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent.parent / "results/snv_p137"
    d = {a: json.loads((root / f"out_{a}.json").read_text()) for a in ("product", "cand", "candf")}
    sp = sorted(set(d["product"]) & set(d["cand"]) & set(d["candf"]))
    g = np.random.default_rng(0)
    ci = lambda x: [round(float(np.quantile([x[g.integers(0, len(x), len(x))].mean() for _ in range(4000)], q)), 4) for q in (0.025, 0.975)]
    out: dict = {"n": len(sp)}
    for ks in KS:
        v = {a: {q: np.array([d[a][s][f"k{ks}"][q] for s in sp]) for q in KEYS} for a in d}
        r: dict = {"mean": {a: {q: round(float(v[a][q].mean()), 4) for q in KEYS} for a in d}, "up_ge_2pct": {a: [s for s, x in zip(sp, v[a]["up"]) if x >= 0.02] for a in d}}
        for nm, a, b, f in (("uv_candf_minus_product", "candf", "product", lambda z: z["uv"]), ("keep_candf_minus_cand", "candf", "cand", lambda z: z["uv"] + z["gross"]), ("down_candf_minus_product", "candf", "product", lambda z: z["down"]), ("keep_candf_minus_product", "candf", "product", lambda z: z["uv"] + z["gross"]), ("up_candf_minus_product", "candf", "product", lambda z: z["up"])):
            x = f(v[a]) - f(v[b])
            r[nm] = [round(float(x.mean()), 4), ci(x)]
        r["lines"] = {"C1": bool(len(r["up_ge_2pct"]["candf"]) <= len(r["up_ge_2pct"]["product"]) + 1), "C2": bool(r["uv_candf_minus_product"][1][1] < 0), "C3": bool(r["keep_candf_minus_cand"][1][1] <= 0.010), "C4": bool(r["down_candf_minus_product"][1][1] <= 0.010)}
        out[f"k{ks}"] = r
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (root / "out_stat.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def stat_nv() -> None:
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent.parent / "results/snv_p137"
    d = {a: json.loads((root / f"out_nv_{a}.json").read_text()) for a in ("product", "cand", "candf")}
    g = np.random.default_rng(0)
    out: dict = {}
    for grp in ("syn", "real"):
        us = sorted(u for u in set(d["product"]) & set(d["cand"]) & set(d["candf"]) if u.startswith(grp) and d["product"][u]["loud"] >= 20)
        v = {a: {q: np.array([d[a][u]["k12"][q] for u in us]) for q in KEYS} for a in d}
        r: dict = {"n": len(us), "mean": {a: {q: round(float(v[a][q].mean()), 4) for q in KEYS} for a in d}}
        for nm, a, b, f in (("keep_candf_minus_cand", "candf", "cand", lambda z: z["uv"] + z["gross"]), ("keep_candf_minus_product", "candf", "product", lambda z: z["uv"] + z["gross"]), ("down_candf_minus_product", "candf", "product", lambda z: z["down"]), ("up_candf_minus_product", "candf", "product", lambda z: z["up"]), ("keep_cand_minus_product", "cand", "product", lambda z: z["uv"] + z["gross"])):
            x = f(v[a]) - f(v[b])
            bs = np.array([x[g.integers(0, len(x), len(x))].mean() for _ in range(4000)])
            r[nm] = {"diff": round(float(x.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.quantile(bs, q)), 4) for q in (0.025, 0.975)]}
        r["lines"] = {"N1": bool(r["keep_candf_minus_cand"]["diff"] <= 0.010), "N2": bool(r["keep_candf_minus_product"]["diff"] <= 0.010), "N3": bool(r["down_candf_minus_product"]["diff"] <= 0.010)}
        out[grp] = r
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (root / "out_nv_stat.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def stat_new(new: str) -> None:
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent.parent / "results"
    g = np.random.default_rng(0)
    arms = tuple(dict.fromkeys(("product", "cand", "candf", "cand5", "cand5f", new)))

    def pair(x: np.ndarray) -> dict:
        bs = np.array([x[g.integers(0, len(x), len(x))].mean() for _ in range(4000)])
        return {"diff": round(float(x.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.quantile(bs, q)), 4) for q in (0.025, 0.975)]}

    out: dict = {"new": new}
    d = {a: json.loads((root / f"snv_p137/out_{a}.json").read_text()) for a in arms}
    sp = sorted(set.intersection(*[set(d[a]) for a in arms]))
    for ks in KS:
        v = {a: {q: np.array([d[a][s][f"k{ks}"][q] for s in sp]) for q in KEYS} for a in arms}
        r: dict = {"n": len(sp), "mean": {a: {q: round(float(v[a][q].mean()), 4) for q in KEYS} for a in arms}, "up_ge_2pct": {a: [s for s, x in zip(sp, v[a]["up"]) if x >= 0.02] for a in arms}, "up_max": {a: round(float(v[a]["up"].max()), 4) for a in arms}}
        for b in [q for q in arms if q != new]:
            r[f"vs_{b}"] = {"uv": pair(v[new]["uv"] - v[b]["uv"]), "all": pair(v[new]["uv"] + v[new]["gross"] - v[b]["uv"] - v[b]["gross"]), "down": pair(v[new]["down"] - v[b]["down"]), "up": pair(v[new]["up"] - v[b]["up"])}
        r["lines"] = {"P1": bool(len(r["up_ge_2pct"][new]) <= len(r["up_ge_2pct"]["product"]) + 1), "P2": bool(r["vs_product"]["uv"]["ci95"][1] < 0), "P3": bool(r["vs_product"]["all"]["ci95"][1] < 0), "P4": bool(r["vs_product"]["down"]["ci95"][1] <= 0.010)}
        out[f"dev_k{ks}"] = r
    if all((root / f"snv_p137/out_nv_{a}.json").exists() for a in arms):
        d = {a: json.loads((root / f"snv_p137/out_nv_{a}.json").read_text()) for a in arms}
        for grp in ("syn", "real"):
            us = sorted(u for u in set.intersection(*[set(d[a]) for a in arms]) if u.startswith(grp) and d["product"][u]["loud"] >= 20)
            v = {a: {q: np.array([d[a][u]["k12"][q] for u in us]) for q in KEYS} for a in arms}
            r = {"n": len(us), "mean": {a: {q: round(float(v[a][q].mean()), 4) for q in KEYS} for a in arms}, "down_ge_10pct": {a: int((v[a]["down"] >= 0.1).sum()) for a in arms}}
            for b in [q for q in arms if q != new]:
                r[f"vs_{b}"] = {"all": pair(v[new]["uv"] + v[new]["gross"] - v[b]["uv"] - v[b]["gross"]), "down": pair(v[new]["down"] - v[b]["down"]), "up": pair(v[new]["up"] - v[b]["up"])}
            r["lines"] = {"Q1": bool(r["vs_product"]["all"]["diff"] <= 0.010), "Q2": bool(r["vs_product"]["down"]["diff"] <= 0.010)}
            out[f"nv_{grp}"] = r
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (root / "snv_p138").mkdir(exist_ok=True)
    (root / f"snv_p138/sel_{new}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def items(ROOT: object, P: object) -> list[tuple]:
    import librosa
    lw = lambda q: librosa.load(str(q), sr=P.SR, mono=True)[0].astype(np.float32)
    if SET == "dev":
        man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
        ld = lambda s, nm: lw(ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{nm}.wav")
        return [(s["speaker"][:8], (lambda s=s: ld(s, s["src"][0]["name"])), (lambda s=s: [ld(s, e["name"]) for e in s["enroll"]])) for s in [q for q in man["speakers"] if q["split"] == "devA"][16:76]]
    out = []
    for v in ("em594", "em595", "em596", "em597", "em598", "em599"):
        enr = lambda v=v: [lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav") for j in range(3)]
        out += [(f"syn_{v}_{q.stem}", (lambda q=q: lw(q)), enr) for q in sorted((ROOT / f"data/snv_e1nv/{v}").glob("*.wav"))]
    for sp in ("M1", "M2"):
        fs = sorted((ROOT / f"data/jnv/JNV/{sp}").glob("*.wav"))
        src = fs[::3][:35] if os.environ.get("P137_NV_ALL", "") == "" else [q for q in fs]
        rest = sorted([q for q in fs if q not in fs[::3][:35]], key=lambda q: -q.stat().st_size)[:3]
        enr = lambda rest=rest: [lw(q) for q in rest]
        out += [(f"real_{q.stem}", (lambda q=q: lw(q)), enr) for q in src if q not in rest]
    return out


@torch.no_grad()
def main() -> None:
    import p130_where as W
    import p133_item8 as I8
    import p133_make_ear as ME
    import snv_f0v4 as V4
    EV, P, ROOT, PE = W.EV, W.P, W.ROOT, ME.PE
    assert (ARM != "product") == bool(os.environ.get("SNV_F0V5")) and (ARM in ("candf", "cand5f", "r5f", "cand5fm", "cand5fc", "cand6f")) == bool(os.environ.get("SNV_F0V5_VETO")), "腕と前段の環境変数が合わない"
    E = EV.Ens(ME.SYS[ARM], EV.load_gen())
    rd = lambda p: np.fromfile(p, np.float32)
    st = E.structure("tg", [PE.raw_utt(rd(p)) for p in sorted((ME.IN / "tg").glob("*.f32"))])
    top = 500.0 if SET == "dev" else 800.0
    ks_all = KS if SET == "dev" else (12,)
    dst = ROOT / ("results/snv_p137/out_" + ("" if SET == "dev" else "nv_") + f"{ARM}.json")
    out: dict = json.loads(dst.read_text()) if dst.exists() and SET != "dev" else {}
    ec: dict = {}
    for name, fx, fe in items(ROOT, P):
        if name in out:
            continue
        x = fx()
        x = x[: P.n_frames(len(x)) * P.H]
        n = len(x) // P.H
        h = W.harvest(x, 55.0, top, n)
        c = V4.short_c0(x, n, 20.0)[:n] * 10.0
        loud = (h > 0) & (c >= c.max() - 25.0)
        u = PE.raw_utt(x)
        ek = name if SET == "dev" else name.split("_")[1]
        if ek not in ec:
            ec.clear()
            for p in E.parts:
                p.pcache.clear()
            ec[ek] = [PE.raw_utt(e) for e in fe()]
        enr = ec[ek]
        r: dict = {"loud": int(loud.sum())}
        for ks in ks_all:
            g = 2.0 ** (ks / 12)
            w = np.asarray(E.convert(u, enr, st, ks), np.float32)
            o = W.harvest(w, 55.0 * g, min(2.0 * top, top * g), n)
            d, fs = I8.best_shift(o, h * g, loud, range(-4, 9))
            k = I8.kinds(fs, h * g, loud)
            r[f"k{ks}"] = {"lag": d, **{q: float(k[q].sum() / max(1, loud.sum())) for q in KEYS}}
        out[name] = r
        print(name, json.dumps(r), flush=True)
        if SET != "dev":
            dst.write_text(json.dumps(out, indent=1))
    dst.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "sel":
        stat_new(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "stat":
        stat_nv() if SET != "dev" else stat()
    else:
        main()
