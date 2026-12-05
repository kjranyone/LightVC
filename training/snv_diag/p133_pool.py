"""段 P133 step c: devA の先の 64 人と 65〜158 人目の行を合わせ、製品(段 P126)対 候補(段 P133)の対差を話者の再標本で出す。
    cd training && uv run --no-sync python snv_diag/p133_pool.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
O = ROOT / "results/snv_p133"
PAIRS = {
    "k0_k7": ((ROOT / "results/snv_p126/dev_rows_devA_P126.json", O / "dev_rows_devA_P133.json"), (O / "devc_rows_product.json", O / "devc_rows_cand.json")),
    "k12": ((ROOT / "results/snv_p126/dev_rows_devA_k12_P126.json", O / "dev_rows_devA_k12_P133.json"), (O / "devc_rows_k12_product.json", O / "devc_rows_k12_cand.json")),
}


def rows(p: Path) -> tuple[dict, dict]:
    r = json.loads(p.read_text())
    (rs,) = r["rows"].values()
    return {(q["src"], q["tgt"], q["k"]): q for q in rs if q["group"] == "devA"}, r["ref"]


def main() -> None:
    out: dict = {}
    for name, parts in PAIRS.items():
        per: dict = {}
        n = 0
        for pa, pb in parts:
            a, ref = rows(pa)
            b, _ = rows(pb)
            for k in a:
                if k in b and ref[k[0]]["text_vs_orig"] <= 0.1:
                    per.setdefault(a[k]["spk"], []).append({m: b[k][m] - a[k][m] for m in ("cer", "m", "utmos")})
                    n += 1
        spk = sorted(per)
        res: dict = {"trials": n, "speakers": len(spk)}
        rng = np.random.default_rng(0)
        for m in ("cer", "m", "utmos"):
            d = np.array([np.mean([q[m] for q in per[s]]) for s in spk])
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
            res[m] = {"diff": round(float(d.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
        out[name] = res
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "pool_devA.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
