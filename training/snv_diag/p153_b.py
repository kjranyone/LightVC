"""段 P153 step b(results/snv_p153/prereg.yaml の step_b): 製品の形(+cm:snv_p153_u = 前段の升の上で録音の経路の升の選びの重みを掛ける)が、製品 K64 に対して伴奏・本物の男声の内容と自然さ・目標への近さ・漏れを動かさないか。
    cd training && uv run --no-sync python snv_diag/p153_b.py arm=bgmpair   伴奏の対差(b_bgm.json・同じ走行の製品と候補)
    cd training && uv run --no-sync python snv_diag/p153_b.py arm=pool      devB + devA の CER / M / UTMOS の対差(土台 = results/snv_p144 の製品の行)
    cd training && uv run --no-sync python snv_diag/p153_b.py arm=judge     線と分かれ道(物差しの対の隔たり close_b.json も読む)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p153"
Q = ROOT / "results/snv_p144"


def rows(p: Path) -> tuple[dict, dict]:
    r = json.loads(p.read_text())
    (rs,) = r["rows"].values()
    return {(q["src"], q["tgt"], q["k"]): q for q in rs}, r["ref"]


def boot(d: np.ndarray, rng: np.random.Generator) -> dict:
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"diff": round(float(d.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}


def kind(t: str) -> str:
    return "cm" if "+cm:" in t else "prod"


def bgmpair() -> None:
    d = json.loads((O / "b_bgm.json").read_text())
    by: dict = {}
    for r in d["rows"]:
        by.setdefault((r["cond"], r["voice"], r["tgt"]), {})[kind(r["sys"])] = r
    g = np.random.default_rng(0)
    res: dict = {}
    for cond, keyset in (("lead0", ("pad_db", "pad_abs_db", "sp_abs_db")), ("claplead15", ("pad_db", "pad_abs_db", "sp_abs_db")), ("mus10", ("cer",)), ("clean", ("cer",))):
        keys = [k for k in by if k[0] == cond and {"prod", "cm"} <= set(by[k]) and all(q in by[k]["cm"] for q in keyset) and (cond not in ("mus10", "clean") or k[2] is not None)]
        if not keys:
            continue
        voices = sorted({k[1] for k in keys})
        grp = np.array([voices.index(k[1]) for k in keys])
        res[cond] = {"trials": len(keys)}
        for q in keyset:
            dv = np.array([by[k]["cm"][q] - by[k]["prod"][q] for k in keys], np.float64)
            bs = [np.concatenate([dv[grp == i] for i in g.integers(0, len(voices), len(voices))]).mean() for _ in range(4000)]
            res[cond][q] = {"mean": round(float(dv.mean()), 4), "ci95": [round(float(np.quantile(bs, x)), 4) for x in (0.025, 0.975)], "prod": round(float(np.mean([by[k]["prod"][q] for k in keys])), 4)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (O / "b_bgm_pair.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def pool() -> None:
    parts = {"devB": (Q / "devb_rows_c5fk64.json", O / "devb_rows_cm.json"), "devA": (Q / "deva_rows_c5fk64.json", O / "deva_rows_cm.json")}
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
    x, ref = rows(Q / "devb_rows_k12_c5fk64.json")
    y, _ = rows(O / "devb_rows_k12_cm.json")
    pk: dict = {}
    for k in x:
        if k in y and ref[k[0]]["text_vs_orig"] <= 0.1:
            pk.setdefault(x[k]["spk"], []).append(y[k]["m"] - x[k]["m"])
    res["devB_k12_m"] = boot(np.array([np.mean(v) for v in pk.values()]), rng)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (O / "b_pool.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def judge() -> None:
    bgm = json.loads((O / "b_bgm_pair.json").read_text())
    pl = json.loads((O / "b_pool.json").read_text())
    land = json.loads((ROOT / "results/snv_p133/land_devB.json").read_text())["pairs"]
    cl = json.loads((O / "close_b.json").read_text())
    ff = float(np.mean([list(json.loads((O / f"ff216{s}_cm.json").read_text())["systems"].values())[0]["src_FF"] for s in "ab"]))
    fx, fs = cl["paired_K144_153UF_X_minus_K144"], cl["paired_K144_153UF_SELF_minus_K144_SELF"]
    ln = {
        "B1_form": fx["diff"] <= -0.0040 and fx["ci"][1] < 0,
        "B2_clean": fs["diff"] <= 0.0020,
        "bgm_pad_lead0": bgm["lead0"]["pad_db"]["mean"] <= 0.5,
        "bgm_pad_claplead15": bgm["claplead15"]["pad_db"]["mean"] <= 0.5,
        "bgm_cer": bgm["mus10"]["cer"]["mean"] <= 0.02,
        "cer": pl["all"]["cer"]["diff"] <= 0.010,
        "cos": land["c5fk64cm-c5fk64_k0_k7"]["ct"]["ci95"][0] >= -0.010,
        "m_k12": pl["devB_k12_m"]["diff"] >= -0.02,
        "ff216": ff <= 0.15,
    }
    real = [k for k in ln if k not in ("B1_form", "B2_clean")]
    branch = "B_go" if all(ln.values()) else ("B_form" if not (ln["B1_form"] and ln["B2_clean"]) else "B_real")
    rec = {k: cl[k] for k in cl if k.startswith("paired_K144_153") and ("F_" in k or "O_X" in k)}
    out = {"lines": ln, "real_lines_all": all(ln[k] for k in real), "branch": branch, "values": {"form_X": fx, "form_SELF": fs, "bgm": bgm, "cer": pl["all"]["cer"], "utmos": pl["all"]["utmos"], "m": pl["all"]["m"], "cos": land["c5fk64cm-c5fk64_k0_k7"]["ct"], "m_k12": pl["devB_k12_m"], "ff216": round(ff, 4)}, "record": rec}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "b_judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    {"bgmpair": bgmpair, "pool": pool, "judge": judge}[opt["arm"]]()
