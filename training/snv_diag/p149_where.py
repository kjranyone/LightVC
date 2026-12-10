"""段 P149 step b(results/snv_p149/prereg.yaml・診断): anchmu を掛けた後に残る伴奏だけの時間の漏れを、フレームの類(open・ins・low)に分ける。
    cd training && [製品の環境変数] uv run --no-sync python snv_diag/p149_where.py            (rows)
    cd training && uv run --no-sync python snv_diag/p149_where.py arm=judge
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p149"
P147 = ROOT / "results/snv_p147/bgm3.json"
CLS = ("open", "ins", "low")


def tag(fb: str) -> str:
    return "ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80+fb:{fb}" for q in "abe")


def run() -> None:
    import librosa
    import torch
    import i13_bgm_dev_probe as B
    import snv_p1_eval as EV
    import train_snv_sep as SEP

    d = json.loads(P147.read_text())
    voices = d["voices"][: int(os.environ.get("P149_NV", "999"))]
    pool = SEP.bg_split()["dev"]["music"]
    evp = json.loads((ROOT / "data/snv_sep/fsd50k_eval_sources.json").read_text())["pools"]
    load = lambda p: librosa.load(str(p), sr=B.SR, mono=True)[0].astype(np.float64)
    gen = EV.load_gen()
    systems = {"K64": EV.System(tag("anch"), gen), "K64mu": EV.System(tag("anchmu"), gen)}
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    tgts = meta["targets"][:2]
    trefs = {t: [EV.utt(f"a0/{t}_{j}") for j in (0, 1, 2)] for t in tgts}
    conds = [B.parse(c) for c in d["conds"]]
    H, a = B.P.H, int(B.LEAD * B.SR)

    def degrade(x: np.ndarray, kind: str, lead: bool, lvl: float, src: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        if kind in ("mus", "lead"):
            return B.with_music(x, src, seed, lead, lvl)
        return B.with_events(x, evp["clap" if kind.startswith("clap") else "op"], seed, lead, lvl, 3 if lead else 4)

    fo = open(O / "b_rows.jsonl", "w")
    for vi, vv in enumerate(voices):
        wavs = sorted((ROOT / "data/snv_e1" / vv).glob("t*.wav"))
        xs, xr = load(wavs[0]), [load(p) for p in wavs[1:4]]
        src = pool[zlib.crc32(vv.encode()) % len(pool)]
        for name, kind, lead, lvl in conds:
            kst = kind if kind in ("mus", "lead") else kind.replace("lead", "")
            st = [B.utt_of(degrade(x, kst, False, lvl, src, 7 + j)[1]) for j, x in enumerate(xr)]
            _, z = degrade(xs, kind, lead, lvl, src, 1 + vi)
            u = B.utt_of(z)
            for sn, s in systems.items():
                p0 = s.parts[0]
                f = p0.prep(u)
                thr = float(getattr(p0.sep, "inst_thr", None) or p0.sep.thr)
                for tgt in [None] + tgts:
                    S = s.structure(f"self|{name}|{vv}", st) if tgt is None else s.structure(f"t|{tgt}", trefs[tgt])
                    with torch.no_grad():
                        w = np.asarray(s.convert(u, st, S, 0), np.float64)
                    Tn = min(len(f["gate"]), len(w) // H)
                    e = (w[: Tn * H].reshape(Tn, H) ** 2).mean(1)
                    t = np.arange(Tn)
                    pad = (t < a // H) | (t >= (a + len(xs)) // H)
                    op = f["gate"][:Tn] > 0.5
                    ins = ~op & (f["gate_p"][:Tn] >= thr)
                    low = ~op & ~ins
                    n = max(int(pad.sum()), 1)
                    E = {c: float(e[pad & m].sum() / n) for c, m in zip(CLS, (op, ins, low))}
                    N = {c: int((pad & m).sum()) for c, m in zip(CLS, (op, ins, low))}
                    ps = B.pad_stats(w, len(xs))
                    r = {"cond": name, "voice": vv, "tgt": tgt, "sys": sn, "pad_abs_db": ps["pad_abs_db"], "sp_abs_db": ps["sp_abs_db"], "E": E, "N": N}
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fo.flush()
                p0.pcache.clear()
                for p in s.parts:
                    p.pcache.clear()
        print(vi, vv, flush=True)


def judge() -> None:
    rows = [json.loads(x) for x in (O / "b_rows.jsonl").read_text().splitlines()]
    out: dict = {}
    for cond in ("lead0", "claplead15"):
        for sn in ("K64", "K64mu"):
            rs = [r for r in rows if r["cond"] == cond and r["sys"] == sn]
            res: dict = {"trials": len(rs)}
            for c in CLS:
                tot = np.array([sum(r["E"].values()) for r in rs]) + 1e-30
                ec = np.array([r["E"][c] for r in rs])
                share = ec / tot
                drop = -10 * np.log10(np.maximum(tot - ec, 1e-30) / tot)
                res[c] = {"share_median": round(float(np.median(share)), 3), "share_mean": round(float(share.mean()), 3), "silence_drop_db_mean": round(float(drop.mean()), 2), "silence_drop_db_median": round(float(np.median(drop)), 2), "frac_frames": round(float(np.mean([r["N"][c] / max(sum(r["N"].values()), 1) for r in rs])), 3)}
            out[f"{cond}|{sn}"] = res
    best = {c: max(CLS, key=lambda k: out[f"{c}|K64mu"][k]["silence_drop_db_mean"]) for c in ("lead0", "claplead15")}
    out["best_class_K64mu"] = best
    out["branch"] = "W_low" if set(best.values()) == {"low"} else "W_open" if set(best.values()) == {"open"} else "W_mixed"
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "b_judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    judge() if opt.get("arm") == "judge" else run()
