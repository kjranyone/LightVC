"""段 P149(results/snv_p149/prereg.yaml): bgm4.json の 4 つの系(K64・K64mu・K128・K128mu)の試行ごとの対差を、声で束ねたブートストラップの 95 % 区間で出し、線 Q_pass / Q_fail を判定する。
    cd training && uv run --no-sync python snv_diag/p149_pair.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p149"
KEYS = ("pad_db", "pad_abs_db", "sp_abs_db")
PAIRS = (("K128mu", "K64"), ("K128mu", "K64mu"), ("K128", "K64"), ("K64mu", "K64"), ("K128mu", "K128"))


def short(tag: str) -> str:
    c = {"144": "K64", "145": "K128"}[tag.split("snv_p")[1][:3]]
    return c + ("mu" if tag.endswith("fb:anchmu") else "")


def main() -> None:
    d = json.loads((O / "bgm4.json").read_text())
    by: dict = {}
    for r in d["rows"]:
        if "pad_db" in r:
            by.setdefault((r["cond"], r["voice"], r["tgt"]), {})[short(r["sys"])] = r
    g = np.random.default_rng(0)
    out: dict = {"trials": {}, "pairs": {}}
    for cond in ("lead0", "claplead15"):
        keys = [k for k in by if k[0] == cond and len(by[k]) == 4]
        out["trials"][cond] = len(keys)
        voices = sorted({k[1] for k in keys})
        grp = np.array([voices.index(k[1]) for k in keys])
        for a, b in PAIRS:
            res: dict = {}
            for q in KEYS:
                dv = np.array([by[k][a][q] - by[k][b][q] for k in keys])
                bs = [np.concatenate([dv[grp == i] for i in g.integers(0, len(voices), len(voices))]).mean() for _ in range(4000)]
                res[q] = {"diff": round(float(dv.mean()), 3), "ci95": [round(float(np.quantile(bs, x)), 3) for x in (0.025, 0.975)]}
            out["pairs"][f"{cond}|{a}-{b}"] = res
    ok = all(out["pairs"][f"{c}|K128mu-K64"]["pad_db"]["diff"] <= 0.5 for c in ("lead0", "claplead15"))
    out["branch"] = "Q_pass" if ok else "Q_fail"
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "pair.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
