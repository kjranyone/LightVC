"""段 P149 step d(results/snv_p149/prereg.yaml の step_d・記録の段): anchmu を K128 に重ねた K128mu が、K128(段 P145 の行)に対して内容・自然さ・目標への近さ・ff216 を動かさないか。
    cd training && uv run --no-sync python snv_diag/p149_d.py arm=bgmpair   mus10 の CER の対差(d_bgm.json)
    cd training && uv run --no-sync python snv_diag/p149_d.py arm=pool      devB + devA の CER / M / UTMOS の対差
    cd training && uv run --no-sync python snv_diag/p149_d.py arm=judge     線と分かれ道
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p149"
Q = ROOT / "results/snv_p145"


def rows(p: Path) -> tuple[dict, dict]:
    r = json.loads(p.read_text())
    (rs,) = r["rows"].values()
    return {(q["src"], q["tgt"], q["k"]): q for q in rs}, r["ref"]


def boot(d: np.ndarray, rng: np.random.Generator) -> dict:
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"diff": round(float(d.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}


def bgmpair() -> None:
    d = json.loads((O / "d_bgm.json").read_text())
    by: dict = {}
    for r in d["rows"]:
        if "cer" in r:
            by.setdefault((r["cond"], r["voice"], r["tgt"]), {})[r["sys"].rsplit("+fb:", 1)[1]] = r
    keys = [k for k in by if k[0] == "mus10" and k[2] is not None and {"anch", "anchmu"} <= set(by[k])]
    voices = sorted({k[1] for k in keys})
    grp = np.array([voices.index(k[1]) for k in keys])
    dv = np.array([by[k]["anchmu"]["cer"] - by[k]["anch"]["cer"] for k in keys], np.float64)
    g = np.random.default_rng(0)
    bs = [np.concatenate([dv[grp == i] for i in g.integers(0, len(voices), len(voices))]).mean() for _ in range(4000)]
    out = {"mus10": {"trials": len(keys), "cer": {"mean": round(float(dv.mean()), 4), "ci95": [round(float(np.quantile(bs, x)), 4) for x in (0.025, 0.975)], "base": round(float(np.mean([by[k]["anch"]["cer"] for k in keys])), 4)}}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "d_bgm_pair.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def pool() -> None:
    parts = {"devB": (Q / "devb_rows_c5fk128.json", O / "devb_rows_k128mu.json"), "devA": (Q / "deva_rows_c5fk128.json", O / "deva_rows_k128mu.json")}
    per: dict = {}
    res: dict = {}
    for name, (pa, pb) in parts.items():
        x, ref = rows(pa)
        y, _ = rows(pb)
        n = 0
        for k in x:
            if k in y and ref[k[0]]["text_vs_orig"] <= 0.1:
                per.setdefault((name, x[k]["spk"]), []).append({m: y[k][m] - x[k][m] for m in ("cer", "m", "utmos")})
                n += 1
        res[f"trials_{name}"] = n
    rng = np.random.default_rng(0)
    for sel in ("devB", "devA", "all"):
        spk = sorted(q for q in per if sel == "all" or q[0] == sel)
        res[sel] = {"speakers": len(spk)} | {m: boot(np.array([np.mean([r[m] for r in per[q]]) for q in spk]), rng) for m in ("cer", "m", "utmos")}
    x, ref = rows(Q / "devb_rows_k12_c5fk128.json")
    y, _ = rows(O / "devb_rows_k12_k128mu.json")
    pk: dict = {}
    for k in x:
        if k in y and ref[k[0]]["text_vs_orig"] <= 0.1:
            pk.setdefault(x[k]["spk"], []).append(y[k]["m"] - x[k]["m"])
    res["devB_k12_m"] = boot(np.array([np.mean(v) for v in pk.values()]), rng)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (O / "d_pool.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def judge() -> None:
    bgm = json.loads((O / "d_bgm_pair.json").read_text())
    pl = json.loads((O / "d_pool.json").read_text())
    pr = json.loads((O / "pair.json").read_text())["pairs"]
    land = json.loads((ROOT / "results/snv_p133/land_devB.json").read_text())["pairs"]
    ff = float(np.mean([list(json.loads((O / f"ff216{s}_k128mu.json").read_text())["systems"].values())[0]["src_FF"] for s in "ab"]))
    ln = {
        "bgm_pad_lead0": pr["lead0|K128mu-K128"]["pad_db"]["diff"] <= 0.5,
        "bgm_pad_claplead15": pr["claplead15|K128mu-K128"]["pad_db"]["diff"] <= 0.5,
        "bgm_cer": bgm["mus10"]["cer"]["mean"] <= 0.02,
        "cer": pl["all"]["cer"]["diff"] <= 0.010,
        "cos": land["c5fk128mu-c5fk128_k0_k7"]["ct"]["ci95"][0] >= -0.010,
        "m_k12": pl["devB_k12_m"]["diff"] >= -0.02,
        "ff216": ff <= 0.15,
    }
    out = {"lines": ln, "values": {"bgm_cer": bgm["mus10"]["cer"], "cer": pl["all"]["cer"], "utmos": pl["all"]["utmos"], "m": pl["all"]["m"], "cos": land["c5fk128mu-c5fk128_k0_k7"]["ct"], "m_k12": pl["devB_k12_m"], "ff216": round(ff, 4)}, "branch": "D_pass" if all(ln.values()) else "D_fail"}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "d_judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    {"bgmpair": bgmpair, "pool": pool, "judge": judge}[opt["arm"]]()
