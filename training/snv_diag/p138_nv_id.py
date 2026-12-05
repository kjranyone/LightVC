"""段 P138 step d(diag): 本物の男声(JNV)と合成の男声の音素の無い発声を k = 12 で変換し、出力の ECAPA の埋め込みの、目標の参照への余弦 ct と源の話者(登録)への余弦 cs を残す。腕ごとに 1 回(P137_ARM = product / cand5f)。登録は results/snv_p138/prereg.yaml。
    cd training && P137_SET=nv P137_NV_ALL=1 P137_ARM=product SNV_F0V4=1 SNV_DEV=cuda SNV_GUARD=1 uv run --no-sync python snv_diag/p138_nv_id.py
    cd training && uv run --no-sync python snv_diag/p138_nv_id.py stat
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p138"
ARMS = ("product", "cand5f")


def stat() -> None:
    d = {a: json.loads((O / f"nv_id_{a}.json").read_text()) for a in ARMS}
    g = np.random.default_rng(0)
    out: dict = {}
    for grp in ("syn", "real"):
        us = sorted(u for u in set(d["product"]) & set(d["cand5f"]) if u.startswith(grp))
        r: dict = {"n": len(us), "mean": {a: {q: round(float(np.mean([d[a][u][q] for u in us])), 4) for q in ("ct", "cs")} for a in ARMS}, "source": {q: round(float(np.mean([d["product"][u][q] for u in us])), 4) for q in ("src_ct", "src_cs")}}
        for q in ("ct", "cs"):
            x = np.array([d["cand5f"][u][q] - d["product"][u][q] for u in us])
            bs = np.array([x[g.integers(0, len(x), len(x))].mean() for _ in range(4000)])
            r[f"d_{q}"] = {"diff": round(float(x.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.quantile(bs, p)), 4) for p in (0.025, 0.975)]}
        r["lines"] = {"D1": bool(r["d_ct"]["ci95"][0] >= -0.015), "D2": bool(r["d_cs"]["ci95"][1] <= 0.015)}
        out[grp] = r
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "nv_id.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def stat2() -> None:
    d = {a: json.loads((O / f"nv_id2_{a}.json").read_text()) for a in ARMS}
    us = sorted(set(d["product"]) & set(d["cand5f"]))
    g = np.random.default_rng(0)

    def ci(x: np.ndarray) -> dict:
        bs = np.array([x[g.integers(0, len(x), len(x))].mean() for _ in range(4000)])
        return {"diff": round(float(x.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.quantile(bs, p)), 4) for p in (0.025, 0.975)]}

    sp = lambda a: np.array([d[a][u]["cs"] - d[a][u]["cs_other"] for u in us])
    src = np.array([d["product"][u]["src_cs"] - d["product"][u]["src_cs_other"] for u in us])
    out = {"n": len(us), "source_s": ci(src), "mean": {a: {q: round(float(np.mean([d[a][u][q] for u in us])), 4) for q in ("ct", "cs", "cs_other")} for a in ARMS}, "source": {q: round(float(np.mean([d["product"][u][q] for u in us])), 4) for q in ("src_cs", "src_cs_other")}, "s": {a: ci(sp(a)) for a in ARMS}, "d_s": ci(sp("cand5f") - sp("product"))}
    out["reading"] = "undecidable" if out["source_s"]["diff"] < 0.05 else ("leak_ok" if out["d_s"]["ci95"][1] <= 0.015 else "leak_up")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "nv_id2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def main() -> None:
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    import p130_where as W
    import p133_make_ear as ME
    import p137_out as PO
    from snv_a0_measure import to16
    from snv_n0_measure import trim
    EV, P, PE = W.EV, W.P, ME.PE
    arm = PO.ARM
    assert arm in ARMS and (arm != "product") == bool(os.environ.get("SNV_F0V5")) and (arm == "cand5f") == bool(os.environ.get("SNV_F0V5_VETO")), "腕と前段の環境変数が合わない"
    E = EV.Ens(ME.SYS[arm], EV.load_gen())
    ec = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ROOT / "training/hf_models/spkrec-ecapa"), run_opts={"device": EV.DEV})

    @torch.no_grad()
    def emb(y: np.ndarray) -> np.ndarray:
        y16 = trim(to16(np.asarray(y, np.float64), P.SR).astype(np.float32))
        return torch.nn.functional.normalize(ec.encode_batch(torch.from_numpy(y16).float()[None].to(EV.DEV)).reshape(-1), dim=0).cpu().numpy()

    rd = lambda p: np.fromfile(p, np.float32)
    tg = [rd(p) for p in sorted((ME.IN / "tg").glob("*.f32"))]
    st = E.structure("tg", [PE.raw_utt(x) for x in tg])
    et = emb(np.concatenate(tg))
    two = bool(os.environ.get("P138_ID2"))
    dst = O / (f"nv_id2_{arm}.json" if two else f"nv_id_{arm}.json")
    oth: dict = {}
    out: dict = json.loads(dst.read_text()) if dst.exists() else {}
    ec_: dict = {}
    its = PO.items(ROOT, P)
    if two:
        its = [q for q in its if q[0].startswith("real")]
        for sp in ("M1", "M2"):
            oth[sp] = emb(np.concatenate(next(q for q in its if q[0].split("_")[1] == sp)[2]()))
    for name, fx, fe in its:
        if name in out:
            continue
        x = fx()
        x = x[: P.n_frames(len(x)) * P.H]
        ek = name.split("_")[1]
        if ek not in ec_:
            ec_.clear()
            for p in E.parts:
                p.pcache.clear()
            ws = fe()
            ec_[ek] = ([PE.raw_utt(e) for e in ws], emb(np.concatenate(ws)))
        enr, es = ec_[ek]
        w = np.asarray(E.convert(PE.raw_utt(x), enr, st, 12), np.float32)
        eo, ex = emb(w), emb(x)
        out[name] = {"ct": float(eo @ et), "cs": float(eo @ es), "src_ct": float(ex @ et), "src_cs": float(ex @ es)}
        if two:
            eb = oth["M2" if ek == "M1" else "M1"]
            out[name] |= {"cs_other": float(eo @ eb), "src_cs_other": float(ex @ eb)}
        print(name, json.dumps({k: round(v, 3) for k, v in out[name].items()}), flush=True)
        dst.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if "stat2" in sys.argv[1:]:
        stat2()
    elif "stat" in sys.argv[1:]:
        stat()
    else:
        main()
