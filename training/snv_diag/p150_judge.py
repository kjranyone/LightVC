"""段 P150(results/snv_p150/prereg.yaml): 組 b を b'(dview なし・種 1)に置き換えた 3 組の平均の判定。次元 64 と 128 のそれぞれで、その次元の対照と比べる。
    cd training && uv run --no-sync python snv_diag/p150_judge.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p150"
DIMS = {"64": {"base": ROOT / "results/snv_p144", "barm": "c5fk64", "arm": "c5fk64b2", "ref": "K144", "cand": "K150_64", "bff": "K64", "bt": "144"},
        "128": {"base": ROOT / "results/snv_p145", "barm": "c5fk128", "arm": "c5fk128b2", "ref": "K145", "cand": "K150_128", "bff": "K128", "bt": "145"}}


def rows(p: Path) -> tuple[dict, dict]:
    r = json.loads(p.read_text())
    (rs,) = r["rows"].values()
    return {(q["src"], q["tgt"], q["k"]): q for q in rs}, r["ref"]


def boot(d: np.ndarray, rng: np.random.Generator) -> dict:
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"diff": round(float(d.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}


def pool(c: dict) -> dict:
    per: dict = {}
    res: dict = {}
    for name, pa, pb in (("devB", c["base"] / f"devb_rows_{c['barm']}.json", O / f"devb_rows_{c['arm']}.json"), ("devA", c["base"] / f"deva_rows_{c['barm']}.json", O / f"deva_rows_{c['arm']}.json")):
        x, ref = rows(pa)
        y, _ = rows(pb)
        for k in x:
            if k in y and ref[k[0]]["text_vs_orig"] <= 0.1:
                per.setdefault((name, x[k]["spk"]), []).append({m: y[k][m] - x[k][m] for m in ("cer", "m", "utmos")})
    rng = np.random.default_rng(0)
    spk = sorted(per)
    res["all"] = {"speakers": len(spk)} | {m: boot(np.array([np.mean([r[m] for r in per[q]]) for q in spk]), rng) for m in ("cer", "m", "utmos")}
    x, ref = rows(c["base"] / f"devb_rows_k12_{c['barm']}.json")
    y, _ = rows(O / f"devb_rows_k12_{c['arm']}.json")
    pk: dict = {}
    for k in x:
        if k in y and ref[k[0]]["text_vs_orig"] <= 0.1:
            pk.setdefault(x[k]["spk"], []).append(y[k]["m"] - x[k]["m"])
    res["devB_k12_m"] = boot(np.array([np.mean(v) for v in pk.values()]), rng)
    return res


def bgm(c: dict) -> dict:
    d = json.loads((O / "bgm4.json").read_text())
    tag = lambda s: ("cand" if "snv_p150b" in s else "base") if f"snv_p{c['bt']}a_c" in s else None
    by: dict = {}
    for r in d["rows"]:
        t = tag(r["sys"])
        if t is not None:
            by.setdefault((r["cond"], r["voice"], r["tgt"]), {})[t] = r
    out: dict = {}
    for cond, m in (("lead0", "pad_db"), ("claplead15", "pad_db"), ("mus10", "cer")):
        ks = [k for k in by if k[0] == cond and {"cand", "base"} <= set(by[k]) and m in by[k]["cand"] and (cond != "mus10" or k[2] is not None)]
        dv = np.array([by[k]["cand"][m] - by[k]["base"][m] for k in ks], np.float64)
        voices = sorted({k[1] for k in ks})
        grp = np.array([voices.index(k[1]) for k in ks])
        g = np.random.default_rng(0)
        bs = [np.concatenate([dv[grp == i] for i in g.integers(0, len(voices), len(voices))]).mean() for _ in range(4000)]
        out[cond] = {"trials": len(ks), m: {"mean": round(float(dv.mean()), 4), "ci95": [round(float(np.quantile(bs, q)), 4) for q in (0.025, 0.975)]}}
    return out


def judge(dim: str) -> dict:
    c = DIMS[dim]
    cl = json.loads((O / f"close_{dim}.json").read_text())
    t1 = cl[f"paired_{c['cand']}_minus_{c['ref']}"]
    out: dict = {"T1": t1, "fd_close": {a: cl["fd_close"].get(a) for a in (c["ref"], c["cand"])}}
    ln: dict = {"T1_ear": t1["ci"][1] < 0}
    try:
        pl = pool(c)
        land = json.loads((ROOT / "results/snv_p133/land_devB.json").read_text())["pairs"][f"{c['arm']}-{c['barm']}_k0_k7"]
        ff = float(np.mean([list(json.loads((O / f"ff216{s}_{c['arm']}.json").read_text())["systems"].values())[0]["src_FF"] for s in "ab"]))
        nw = json.loads((O / f"new_{c['arm']}.json").read_text())["summary"]
        bg = bgm(c)
        ln |= {"cer": pl["all"]["cer"]["diff"] <= 0.010, "cos": land["ct"]["ci95"][0] >= -0.010, "m_k12": pl["devB_k12_m"]["diff"] >= -0.02, "ff216": ff <= 0.15,
               "bgm_lead0": bg["lead0"]["pad_db"]["mean"] <= 0.5, "bgm_claplead15": bg["claplead15"]["pad_db"]["mean"] <= 0.5, "bgm_mus10_cer": bg["mus10"]["cer"]["mean"] <= 0.02,
               "new_syn": nw["conv_unvoiced"]["syn_m"]["rate"] <= 0.0397, "new_real": nw["conv_unvoiced"]["real"]["rate"] <= 0.1017, "new_env": nw["kdom"]["env_K_T"] <= 0.921}
        out |= {"pool": pl, "cos": land["ct"], "ff216": round(ff, 4), "new": nw, "bgm": bg}
    except FileNotFoundError as e:
        out["missing"] = str(e)
    keep = {k: v for k, v in ln.items() if k != "T1_ear"}
    complete = "missing" not in out
    out["lines"] = ln
    out["branch"] = "B_none" if not ln["T1_ear"] else ("pending" if not complete else "B_ear" if all(keep.values()) else "B_leak" if [k for k, v in keep.items() if not v] == ["ff216"] else "B_trade")
    return out


def main() -> None:
    res = {d: judge(d) for d in DIMS}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (O / "judge.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
