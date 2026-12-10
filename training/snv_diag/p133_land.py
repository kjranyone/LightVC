"""段 P133 step g(diag): devA の変換の出力で、当たり(M)・1 位の声・目標への余弦(素の ECAPA と LDA の後)を試行ごとに残す。1 回の起動で 1 つの腕(前段は環境変数で決まる)。
    cd training && SNV_GUARD=1 SNV_DEV=cuda [前段の環境変数] uv run --no-sync python snv_diag/p133_land.py arm=product|x|cand|xh
    cd training && uv run --no-sync python snv_diag/p133_land.py arm=sum
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent.parent
O = ROOT / "results/snv_p133"
CIRC = {"product": "p125", "x": "p125", "xh": "p125", "cand": "p133", "candf": "p133", "cand5": "p133", "cand5f": "p133", "r5f": "p138", "c5fab": "p133", "c5fk64": "p144", "c5fk128": "p145", "c5fk64i": "p144", "c5fk64u": "p144", "c5fk64m": "p144", "c5fk64mu": "p144", "c5fk128mu": "p145", "c5fk64b2": "p144", "c5fk128b2": "p145", "c5fk64cm": "p144", "c5fk154cm": "p154"}
TAGS = {"c5fk64b2": ("snv_p144a_c", "snv_p150b_c", "snv_p144e_c"), "c5fk128b2": ("snv_p145a_c", "snv_p150b128_c", "snv_p145e_c"), "c5fk154cm": ("snv_p154a_c", "snv_p154b_c", "snv_p154e_c")}
CMX = {"c5fk64cm": "+cm:snv_p153_u", "c5fk154cm": "+cm:snv_p153_u"}
FB = {"c5fk64i": "anchi", "c5fk64u": "anchu", "c5fk64m": "anchm", "c5fk64mu": "anchmu", "c5fk128mu": "anchmu"}
KS = (0, 7)
MS = ("hit", "ct", "cl", "margin")
SFX = {"devA": "", "devB": "devB_"}


def run(arm: str, split: str, n: int) -> None:
    import librosa
    import torch

    import snv_dev_eval as DE
    import snv_out_guard as OG
    import snv_p1_eval as EV
    from snv_a0_measure import load, to16
    from snv_a0b_measure import proj
    from snv_n0_measure import trim
    from speechbrain.inference.speaker import EncoderClassifier

    assert (arm != "product") == bool(os.environ.get("SNV_F0V5")) and (arm in ("candf", "cand5f", "r5f", "c5fab", "c5fk64", "c5fk128", "c5fk64i", "c5fk64u", "c5fk64m", "c5fk64mu", "c5fk128mu", "c5fk64b2", "c5fk128b2", "c5fk64cm", "c5fk154cm")) == bool(os.environ.get("SNV_F0V5_VETO")), "腕と前段の環境変数が合わない"
    DEV = EV.DEV
    gen = EV.load_gen()
    s = EV.System("ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80{CMX.get(arm, '')}+fb:{FB.get(arm, 'anch')}" for t in TAGS[arm]) if arm in TAGS else "ens:" + "|".join(f"snv_{CIRC[arm]}{q}_c+mask:snv_p126_gate_i80{CMX.get(arm, '')}+fb:{FB.get(arm, 'anch')}" for q in os.environ.get("P133_MEMBERS", "abe")), gen)
    ec = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ROOT / "training/hf_models/spkrec-ecapa"), run_opts={"device": DEV})
    Tz = np.load(ROOT / "data/snv_e1_feat/ecapa_lda_T.npz")

    def emb(y16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            e = torch.nn.functional.normalize(ec.encode_batch(torch.from_numpy(y16).float()[None].to(DEV)).reshape(-1), dim=0).cpu().numpy()
        return e, proj(e, (Tz["mu"], Tz["scalings"]))

    all_t = json.loads((EV.A1 / "convert_meta.json").read_text())["targets"]
    E = [emb(np.concatenate([to16(*load(EV.A0 / f"wav/{v}_{j}.wav")).astype(np.float32) for j in (0, 1, 2)])) for v in all_t]
    Er, El = np.stack([e[0] for e in E]), np.stack([e[1] for e in E])
    w16 = lambda w: to16(np.asarray(w, np.float64), EV.SR).astype(np.float32)
    wav48 = lambda q: librosa.load(q["wav_path"], sr=EV.SR, mono=True)[0].astype(np.float32)
    ref = json.loads((ROOT / ("results/snv_p126/dev_rows_devA_P126.json" if split == "devA" else "results/snv_p133/devb_rows_product.json")).read_text())["ref"]
    tgts = all_t[:4]
    trefs = {v: [EV.utt(f"a0/{v}_{j}") for j in (0, 1, 2)] for v in tgts}
    lv: dict = {}

    def level(key: tuple, us: list[dict]) -> float:
        if key not in lv:
            lv[key] = OG.speech_level([wav48(q) for q in us])
        return lv[key]

    rows = []
    for it in DE.cv_items(split, n, 0):
        if ref[it["src"]]["text_vs_orig"] > 0.1:
            continue
        u, enr = it["u"], it["enr"]
        f4 = np.load(ROOT / f"data/snv_p_feat_v4/cv/{it['src']}.npz")["f0"] if arm == "xh" else None
        for k in KS:
            for v in (tgts[it["idx"] % 4], tgts[(it["idx"] + 2) % 4]):
                S = s.structure(f"t|{v}", trefs[v])
                w, yo = s.convert(u, enr, S, k, with_y=True)
                sp = s.parts[0].prep(u)
                if arm == "xh":
                    n = min(len(sp["f0"]), len(f4))
                    keep = np.zeros(len(sp["f0"]), bool)
                    keep[:n] = f4[:n] > 0
                    sp = dict(sp) | {"f0": np.where(keep, sp["f0"], 0.0).astype(np.float32), "v": np.where(keep, sp["v"], 0.0).astype(np.float32), "lf": np.where(keep, sp["lf"], 0.0).astype(np.float32)}
                    w = s.parts[0].render(sp, yo, k, EV.src_wav(u) if (getattr(gen, "fast", 0) or getattr(gen, "msub", 0)) else None)
                w = OG.apply(wav48(u), np.asarray(w, np.float32), level(("op", it["spk"]), enr), level(("tg", v), trefs[v]))
                er, el = emb(trim(w16(w)))
                i = all_t.index(v)
                sl = El @ el
                rows.append({"spk": it["spk"], "src": it["src"], "tgt": v, "k": k, "hit": int(int(np.argmax(sl)) == i), "top": all_t[int(np.argmax(sl))], "ct": float(Er[i] @ er), "cl": float(sl[i]), "margin": float(sl[i] - np.max(np.delete(sl, i))), "vfrac": float((sp["f0"] > 0).mean())})
        print(it["src"], len(rows), round(float(np.mean([r["hit"] for r in rows])), 3), flush=True)
    (O / f"land_{SFX[split]}{arm}.json").write_text(json.dumps(rows, ensure_ascii=False))


def boot(d: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"diff": round(float(d.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}


def summ(split: str) -> None:
    R = {a: {(r["src"], r["tgt"], r["k"]): r for r in json.loads((O / f"land_{SFX[split]}{a}.json").read_text())} for a in CIRC if (O / f"land_{SFX[split]}{a}.json").exists()}
    keys = sorted(set.intersection(*[set(r) for r in R.values()]))
    spk = sorted({R["product"][k]["spk"] for k in keys})
    out: dict = {"trials": len(keys), "speakers": len(spk), "level": {}, "pairs": {}, "top": {}}
    for a, r in R.items():
        out["level"][a] = {f"k{ks}": {m: round(float(np.mean([r[k][m] for k in keys if k[2] == ks])), 4) for m in MS + ("vfrac",)} for ks in KS}
        out["top"][a] = {f"k{ks}": dict(sorted({t: sum(1 for k in keys if k[2] == ks and r[k]["top"] == t) for t in {r[k]["top"] for k in keys}}.items(), key=lambda q: -q[1])[:6]) for ks in KS}
    for a, b in (("x", "product"), ("cand", "product"), ("xh", "x"), ("xh", "product"), ("candf", "product"), ("candf", "cand"), ("cand5", "product"), ("cand5", "cand"), ("cand5", "candf"), ("cand5f", "product"), ("cand5f", "candf"), ("cand5f", "cand5"), ("r5f", "product"), ("r5f", "cand5f"), ("c5fab", "cand5f"), ("c5fab", "product"), ("c5fk64", "cand5f"), ("c5fk64", "product"), ("c5fk128", "c5fk64"), ("c5fk128", "product"), ("c5fk64i", "c5fk64"), ("c5fk64u", "c5fk64"), ("c5fk64m", "c5fk64"), ("c5fk64mu", "c5fk64"), ("c5fk128mu", "c5fk128"), ("c5fk64b2", "c5fk64"), ("c5fk128b2", "c5fk128"), ("c5fk64cm", "c5fk64"), ("c5fk154cm", "c5fk64")):
        if a in R and b in R:
            for sel, kk in (("k0_k7", KS), ("k0", (0,)), ("k7", (7,))):
                out["pairs"][f"{a}-{b}_{sel}"] = {m: boot(np.array([np.mean([R[a][k][m] - R[b][k][m] for k in keys if R["product"][k]["spk"] == q and k[2] in kk]) for q in spk])) for m in MS}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / ("land.json" if split == "devA" else f"land_{split}.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    sp = opt.get("set", "devA")
    summ(sp) if opt["arm"] == "sum" else run(opt["arm"], sp, int(opt.get("n", "64")))
