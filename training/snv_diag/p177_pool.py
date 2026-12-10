"""段 P177 / P176: devA 158 人の行で、製品(base)に対する sync(描画器の界面の時刻合わせ)と r240(平滑なしの描画器・10 ms)の対差を k ごとと全体で、話者の再標本で出す。
    cd training && uv run --no-sync python snv_diag/p177_pool.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
O = ROOT / "results/snv_p177"


def rows(p: Path) -> tuple[dict, dict]:
    r = json.loads(p.read_text())
    (rs,) = r["rows"].values()
    return {(q["src"], q["tgt"], q["k"]): q for q in rs}, r["ref"]


def main() -> None:
    a, ref = rows(O / "deva_rows_base.json")
    out: dict = {}
    rng = np.random.default_rng(0)
    for arm in ("sync", "r240", "r240y", "h360y", "p178y"):
        p = O / f"deva_rows_{arm}.json"
        if not p.exists():
            continue
        b, _ = rows(p)
        res: dict = {}
        for ksel in ("all", 0, 7, 12):
            per: dict = {}
            for key in a:
                if key in b and ref[key[0]]["text_vs_orig"] <= 0.1 and (ksel == "all" or key[2] == ksel):
                    per.setdefault(a[key]["spk"], []).append({m: b[key][m] - a[key][m] for m in ("cer", "m", "utmos")})
            spk = sorted(per)
            r2: dict = {"speakers": len(spk), "trials": sum(len(v) for v in per.values())}
            for m in ("cer", "m", "utmos"):
                d = np.array([np.mean([q[m] for q in per[s]]) for s in spk])
                bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
                r2[m] = {"diff": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
            res[str(ksel)] = r2
        al = res["all"]
        if arm == "sync":
            res["branch"] = "S_go" if al["utmos"]["ci95"][0] > 0 and al["cer"]["ci95"][1] < 0.010 and al["m"]["ci95"][0] > -0.02 else "S_neutral" if al["cer"]["ci95"][1] < 0.010 and al["m"]["ci95"][0] > -0.02 and al["utmos"]["ci95"][1] >= 0 else "S_worse"
        elif arm == "p178y":
            res["branch"] = "Y_go" if al["m"]["ci95"][0] > 0 and al["utmos"]["ci95"][0] > -0.01 and al["cer"]["ci95"][1] < 0.010 else "Y_content" if al["m"]["ci95"][0] > 0 and al["utmos"]["ci95"][0] > -0.01 else "Y_none" if al["m"]["ci95"][0] <= 0 else "Y_other"
        else:
            res["branch"] = "B_go" if al["utmos"]["ci95"][0] > -0.03 and al["cer"]["ci95"][1] < 0.010 and al["m"]["ci95"][0] > -0.02 else "B_fail"
        out[arm] = res
    for arm in ("base", "sync", "r240", "r240y", "h360y", "p178y"):
        p = O / f"deva_rows_{arm}.json"
        if p.exists():
            r, _ = rows(p)
            out[f"level_{arm}"] = {m: round(float(np.mean([q[m] for q in r.values()])), 4) for m in ("cer", "m", "utmos")}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "pool.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
