"""段 P148 step b / b2(results/snv_p148/prereg.yaml の step_b・step_b2): 瞬時の錨の腕の関門の道具。腕は環境変数 P148_ARMS(既定 anchm,anchmu = step b2・先が全てのフレーム・後が無声だけ)。
    cd training && [製品の環境変数] uv run --no-sync python snv_diag/p148_b.py arm=sw      本物の男声(devB 81・devA 158)で錨へ切り替わるフレームの割合
    cd training && uv run --no-sync python snv_diag/p148_b.py arm=pool                       devB + devA の CER / M / UTMOS の対差(製品 = 段 P144 の行)
    cd training && uv run --no-sync python snv_diag/p148_b.py arm=judge                      線と腕の選び
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p148"
Q = ROOT / "results/snv_p144"
PROD = "ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80+fb:anch" for q in "abe")
ARMS = tuple(os.environ.get("P148_ARMS", "anchm,anchmu").split(","))
LAND = {"anchi": "c5fk64i", "anchu": "c5fk64u", "anchm": "c5fk64m", "anchmu": "c5fk64mu"}


def tag(fb: str) -> str:
    return PROD.replace("fb:anch", f"fb:{fb}")


def runs(m: np.ndarray) -> list[int]:
    out, n = [], 0
    for b in m:
        if b:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def sw(nb: int = 81, na: int = 158, out: str = "b_sw.json") -> None:
    import snv_dev_eval as DE
    import snv_p1_eval as EV

    s = EV.System(PROD, EV.load_gen())
    p0 = s.parts[0]
    thr = float(getattr(p0.sep, "inst_thr", None) or p0.sep.thr)
    res: dict = {"thr": thr}
    for split, n in (("devB", nb), ("devA", na)):
        per: dict = {}
        for it in DE.cv_items(split, n, 0):
            f = p0.prep(it["u"])
            op = f["gate"] > 0.5
            ins = (f["gate_p"] >= thr) & ~op
            vo = f["v"] > 0.5
            d = per.setdefault(it["spk"], {"T": 0, "Tv": 0, "Tu": 0, "op": 0, "i_v": 0, "i_u": 0, "runs_i": [], "runs_u": []})
            d["T"] += len(op)
            d["Tv"] += int(vo.sum())
            d["Tu"] += int((~vo).sum())
            d["op"] += int(op.sum())
            d["i_v"] += int((ins & vo).sum())
            d["i_u"] += int((ins & ~vo).sum())
            d["runs_i"] += runs(ins)
            d["runs_u"] += runs(ins & ~vo)
            p0.pcache.pop(id(it["u"]), None)
        spk = sorted(per)
        tot = {k: sum(per[q][k] for q in spk) for k in ("T", "Tv", "Tu", "op", "i_v", "i_u")}
        ri = [r for q in spk for r in per[q]["runs_i"]]
        ru = [r for q in spk for r in per[q]["runs_u"]]
        frac = lambda q, a: (per[q]["i_v"] + per[q]["i_u"]) / per[q]["T"] if a == "anchi" else per[q]["i_u"] / per[q]["T"]
        res[split] = {
            "speakers": len(spk),
            "frames": tot["T"],
            "op_frac": round(tot["op"] / tot["T"], 5),
            "anchi": {"sw_frac": round((tot["i_v"] + tot["i_u"]) / tot["T"], 5), "sw_voiced_of_voiced": round(tot["i_v"] / max(tot["Tv"], 1), 5), "sw_unvoiced_of_unvoiced": round(tot["i_u"] / max(tot["Tu"], 1), 5), "runs_per_s": round(len(ri) / (tot["T"] / 200.0), 4), "run_len_q": [int(x) for x in np.percentile(ri, [50, 90, 99])] if ri else [], "spk_max": round(max(frac(q, "anchi") for q in spk), 4), "spk_over_2pct": sum(frac(q, "anchi") > 0.02 for q in spk)},
            "anchu": {"sw_frac": round(tot["i_u"] / tot["T"], 5), "sw_voiced_of_voiced": 0.0, "sw_unvoiced_of_unvoiced": round(tot["i_u"] / max(tot["Tu"], 1), 5), "runs_per_s": round(len(ru) / (tot["T"] / 200.0), 4), "run_len_q": [int(x) for x in np.percentile(ru, [50, 90, 99])] if ru else [], "spk_max": round(max(frac(q, "anchu") for q in spk), 4), "spk_over_2pct": sum(frac(q, "anchu") > 0.02 for q in spk)},
            "per_spk": {q: {k: per[q][k] for k in ("T", "Tv", "op", "i_v", "i_u")} for q in spk},
        }
        print(split, json.dumps({k: v for k, v in res[split].items() if k != "per_spk"}, ensure_ascii=False), flush=True)
    (O / out).write_text(json.dumps(res, ensure_ascii=False, indent=1))


def rows(p: Path) -> tuple[dict, dict]:
    r = json.loads(p.read_text())
    (rs,) = r["rows"].values()
    return {(q["src"], q["tgt"], q["k"]): q for q in rs}, r["ref"]


def boot(d: np.ndarray, rng: np.random.Generator) -> dict:
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"diff": round(float(d.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}


def pool() -> None:
    out: dict = {}
    for a in ARMS:
        parts = {"devB": (Q / "devb_rows_c5fk64.json", O / f"devb_rows_{a}.json"), "devA": (Q / "deva_rows_c5fk64.json", O / f"deva_rows_{a}.json")}
        per: dict = {}
        res: dict = {}
        for name, (pa, pb) in parts.items():
            if not pb.exists():
                continue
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
            if spk:
                res[sel] = {"speakers": len(spk)} | {m: boot(np.array([np.mean([r[m] for r in per[q]]) for q in spk]), rng) for m in ("cer", "m", "utmos")}
        k12 = O / f"devb_rows_k12_{a}.json"
        if k12.exists():
            x, ref = rows(Q / "devb_rows_k12_c5fk64.json")
            y, _ = rows(k12)
            pk: dict = {}
            for k in x:
                if k in y and ref[k[0]]["text_vs_orig"] <= 0.1:
                    pk.setdefault(x[k]["spk"], []).append(y[k]["m"] - x[k]["m"])
            res["devB_k12_m"] = boot(np.array([np.mean(v) for v in pk.values()]), rng)
        out[a] = res
        print(a, json.dumps(res, ensure_ascii=False), flush=True)
    (O / "b_pool.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def kind(t: str) -> str:
    return t.rsplit("+fb:", 1)[1]


def bgmpair() -> None:
    d = json.loads((O / "b_bgm.json").read_text())
    by: dict = {}
    for r in d["rows"]:
        by.setdefault((r["cond"], r["voice"], r["tgt"]), {})[kind(r["sys"])] = r
    g = np.random.default_rng(0)
    out: dict = {}
    for a in ARMS:
        res: dict = {}
        for cond, keyset in (("lead0", ("pad_db", "pad_abs_db", "sp_abs_db")), ("claplead15", ("pad_db", "pad_abs_db", "sp_abs_db")), ("mus10", ("cer",)), ("clean", ("cer",))):
            keys = [k for k in by if k[0] == cond and "anch" in by[k] and a in by[k] and (cond not in ("mus10", "clean") or k[2] is not None)]
            if not keys:
                continue
            voices = sorted({k[1] for k in keys})
            grp = np.array([voices.index(k[1]) for k in keys])
            res[cond] = {"trials": len(keys)}
            for q in keyset:
                dv = np.array([by[k][a][q] - by[k]["anch"][q] for k in keys], np.float64)
                bs = [np.concatenate([dv[grp == i] for i in g.integers(0, len(voices), len(voices))]).mean() for _ in range(4000)]
                res[cond][q] = {"mean": round(float(dv.mean()), 4), "ci95": [round(float(np.quantile(bs, x)), 4) for x in (0.025, 0.975)], "prod": round(float(np.mean([by[k]["anch"][q] for k in keys])), 4)}
        out[a] = res
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "b_bgm_pair.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def bgm_gate() -> None:
    bgm = json.loads((O / "b_bgm_pair.json").read_text())
    ok = {a: bool(bgm[a]["lead0"]["pad_db"]["mean"] <= 0.5 and bgm[a]["claplead15"]["pad_db"]["mean"] <= 0.5 and bgm[a]["mus10"]["cer"]["mean"] <= 0.02) for a in ARMS}
    print(json.dumps(ok))
    sys.exit(0 if any(ok.values()) else 3)


def judge() -> None:
    bgm = json.loads((O / "b_bgm_pair.json").read_text())
    pl = json.loads((O / "b_pool.json").read_text())
    land = json.loads((ROOT / "results/snv_p133/land_devB.json").read_text())["pairs"]
    ff = {a: float(np.mean([list(json.loads((O / f"ff216{s}_{a}.json").read_text())["systems"].values())[0]["src_FF"] for s in "ab"])) for a in ARMS}
    out: dict = {}
    for a in ARMS:
        b = bgm[a]
        ln = {
            "bgm_pad_lead0": b["lead0"]["pad_db"]["mean"] <= 0.5,
            "bgm_pad_claplead15": b["claplead15"]["pad_db"]["mean"] <= 0.5,
            "bgm_cer": b["mus10"]["cer"]["mean"] <= 0.02,
            "cer": pl[a]["all"]["cer"]["diff"] <= 0.010,
            "cos": land[f"{LAND[a]}-c5fk64_k0_k7"]["ct"]["ci95"][0] >= -0.010,
            "m_k12": pl[a]["devB_k12_m"]["diff"] >= -0.02,
            "ff216": ff[a] <= 0.15,
        }
        drop = float(np.mean([b["lead0"]["pad_abs_db"]["mean"], b["claplead15"]["pad_abs_db"]["mean"]]))
        out[a] = {"lines": ln, "all": all(ln.values()), "bgm_drop": round(drop, 3), "ff216": round(ff[a], 4)}
    full, unv = ARMS
    if out[unv]["all"] and out[unv]["bgm_drop"] <= 0.5 * out[full]["bgm_drop"]:
        out["branch"], out["pick"] = "B_cand", unv
    elif out[full]["all"]:
        out["branch"], out["pick"] = "B_cand", full
    elif out[unv]["all"]:
        out["branch"], out["pick"] = "B_cand", unv
    else:
        out["branch"], out["pick"] = "B_fail", None
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "b_judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    if opt["arm"] == "sw":
        sw(int(opt.get("nb", 81)), int(opt.get("na", 158)), opt.get("out", "b_sw.json"))
    else:
        {"pool": pool, "bgmpair": bgmpair, "bgm_gate": bgm_gate, "judge": judge}[opt["arm"]]()
