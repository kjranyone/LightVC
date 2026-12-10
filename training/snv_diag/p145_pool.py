"""段 P145: devB の 79 人と devA の 158 人の行を合わせ、製品 C5F-K64 対 C5F-K128 の k ∈ {0,7} の対差を話者の再標本で出す(線は点推定)。
    cd training && uv run --no-sync python snv_diag/p145_pool.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
O = ROOT / "results/snv_p145"
Q = ROOT / "results/snv_p144"
PARTS = {"devB": (Q / "devb_rows_c5fk64.json", O / "devb_rows_c5fk128.json"), "devA": (Q / "deva_rows_c5fk64.json", O / "deva_rows_c5fk128.json")}


def rows(p: Path) -> tuple[dict, dict]:
    r = json.loads(p.read_text())
    (rs,) = r["rows"].values()
    return {(q["src"], q["tgt"], q["k"]): q for q in rs}, r["ref"]


def main() -> None:
    per: dict = {}
    out: dict = {}
    for name, (pa, pb) in PARTS.items():
        a, ref = rows(pa)
        b, _ = rows(pb)
        n = 0
        for k in a:
            if k in b and ref[k[0]]["text_vs_orig"] <= 0.1:
                per.setdefault((name, a[k]["spk"]), []).append({m: b[k][m] - a[k][m] for m in ("cer", "m", "utmos")})
                n += 1
        out[f"trials_{name}"] = n
    rng = np.random.default_rng(0)
    for sel in ("devA", "all"):
        spk = sorted(s for s in per if sel == "all" or s[0] == sel)
        res: dict = {"speakers": len(spk)}
        for m in ("cer", "m", "utmos"):
            d = np.array([np.mean([q[m] for q in per[s]]) for s in spk])
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
            res[m] = {"diff": round(float(d.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
        out[sel] = res
    out["line_ok"] = bool(out["all"]["cer"]["diff"] <= 0.010)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "pool.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
