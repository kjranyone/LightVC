"""段 P133 step d(diag): 前段と回路の入れ替えの 2 腕(X_front = 前段 v5 + snv_p125 の回路、X_circ = 前段 v4 + snv_p133 の回路)の M を、製品との対差と傾き D = 対差(k=12) − 対差(k=0) で読む。話者の再標本。
    cd training && uv run --no-sync python snv_diag/p133_swap.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
O = ROOT / "results/snv_p133"
P126 = ROOT / "results/snv_p126"
BASE = {
    "product": (P126 / "dev_rows_devA_P126.json", P126 / "dev_rows_devA_k12_P126.json", O / "devc_rows_product.json", O / "devc_rows_k12_product.json"),
    "cand": (O / "dev_rows_devA_P133.json", O / "dev_rows_devA_k12_P133.json", O / "devc_rows_cand.json", O / "devc_rows_k12_cand.json"),
}
SWAP = {"xfront": (O / "swap_rows_xfront.json",), "xcirc": (O / "swap_rows_xcirc.json",)}
KS = (0, 12)
MS = ("m", "cer", "utmos")


def rows(ps: tuple[Path, ...]) -> tuple[dict, dict]:
    out: dict = {}
    ref: dict = {}
    for p in ps:
        r = json.loads(p.read_text())
        (rs,) = r["rows"].values()
        out.update({(q["src"], q["tgt"], q["k"]): q for q in rs if q["group"] == "devA" and q["k"] in KS})
        ref.update(r["ref"])
    return out, ref


def boot(d: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"diff": round(float(d.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}


def main() -> None:
    a, ref = rows(BASE["product"])
    arms = {"cand": rows(BASE["cand"])[0]} | {n: rows(p)[0] for n, p in SWAP.items()}
    keys = [k for k in a if ref[k[0]]["text_vs_orig"] <= 0.1 and all(k in b for b in arms.values())]
    spk = sorted({a[k]["spk"] for k in keys})
    out: dict = {"trials": len(keys), "speakers": len(spk), "level": {}, "vs_product": {}}
    for n, b in ({"product": a} | arms).items():
        out["level"][n] = {f"k{ks}": {m: round(float(np.mean([b[k][m] for k in keys if k[2] == ks])), 4) for m in MS} for ks in KS}
    for n, b in arms.items():
        res: dict = {}
        per = {ks: {s: [] for s in spk} for ks in KS}
        for k in keys:
            per[k[2]][a[k]["spk"]].append({m: b[k][m] - a[k][m] for m in MS})
        ok = [s for s in spk if all(per[ks][s] for ks in KS)]
        for ks in KS:
            res[f"k{ks}"] = {m: boot(np.array([np.mean([q[m] for q in per[ks][s]]) for s in ok])) for m in MS}
        res["D_m"] = boot(np.array([np.mean([q["m"] for q in per[12][s]]) - np.mean([q["m"] for q in per[0][s]]) for s in ok]))
        out["vs_product"][n] = res
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "swap.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
