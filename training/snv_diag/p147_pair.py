"""段 P147: bgm3.json の 3 つの系の試行ごとの対差(pad_db・pad_abs_db・sp_abs_db)を、声で束ねたブートストラップの 95 % 区間で出す。登録は results/snv_p147/prereg.yaml。
    cd training && uv run --no-sync python snv_diag/p147_pair.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p147"
KEYS = ("pad_db", "pad_abs_db", "sp_abs_db")


def short(tag: str) -> str:
    return {"133": "C5F", "144": "K64", "145": "K128"}[tag.split("snv_p")[1][:3]]


def main(path: Path) -> dict:
    d = json.loads(path.read_text())
    rows = [r for r in d["rows"] if "pad_db" in r]
    by: dict = {}
    for r in rows:
        by.setdefault((r["cond"], r["voice"], r["tgt"]), {})[short(r["sys"])] = r
    g = np.random.default_rng(0)
    out: dict = {"trials": {}, "pairs": {}}
    for cond in dict.fromkeys(k[0] for k in by):
        keys = [k for k in by if k[0] == cond and len(by[k]) == 3]
        out["trials"][cond] = len(keys)
        voices = sorted({k[1] for k in keys})
        vi = {v: i for i, v in enumerate(voices)}
        for a, b in (("K128", "K64"), ("K64", "C5F"), ("K128", "C5F")):
            res: dict = {}
            for q in KEYS:
                dv = np.array([by[k][a][q] - by[k][b][q] for k in keys])
                grp = np.array([vi[k[1]] for k in keys])
                bs = []
                for _ in range(4000):
                    pick = g.integers(0, len(voices), len(voices))
                    bs.append(np.concatenate([dv[grp == i] for i in pick]).mean())
                res[q] = {"diff": round(float(dv.mean()), 3), "ci95": [round(float(np.quantile(bs, x)), 3) for x in (0.025, 0.975)], "median_of_diff": round(float(np.median(dv)), 3)}
            res["median_level_diff"] = round(float(np.median([by[k][a]["pad_db"] for k in keys]) - np.median([by[k][b]["pad_db"] for k in keys])), 3)
            out["pairs"][f"{cond}|{a}-{b}"] = res
        out[f"{cond}|median_pad_db"] = {s: round(float(np.median([by[k][s]["pad_db"] for k in keys])), 2) for s in ("C5F", "K64", "K128")}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "pair.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else O / "bgm3.json")
