"""段 P127 step b の集計: results/snv_p127/probe_rows.json → 声の平均・回路との対の差(声の bootstrap 95 %)・登録の線の判定。
    cd training && uv run --no-sync python snv_diag/p127_verdict.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
A = "snv_p125a_c"
KEYS = ("corr_lt8", "corr_8_20", "corr_20_100", "l1_env", "pesq_kenv")


def boot(d: np.ndarray) -> list[float]:
    rng = np.random.default_rng(0)
    m = [float(d[rng.integers(0, len(d), len(d))].mean()) for _ in range(4000)]
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def main() -> None:
    d = json.loads((ROOT / "results/snv_p127/probe_rows.json").read_text())
    rows = d["rows"]
    vs = list(rows)
    col = lambda cn, mem, arm, k: np.array([rows[v][cn][mem][arm][k] for v in vs], float)
    out: dict = {"voices": len(vs), "pesq_T": round(float(np.mean([rows[v]["pesq_T"] for v in vs])), 4), "pesq_causal_copy_env": round(float(np.mean([rows[v]["pesq_causal_copy_env"] for v in vs])), 4), "table": {}, "diff": {}}
    for cn in ("self", "cross"):
        for mem in list(rows[vs[0]][cn]):
            for arm, e in rows[vs[0]][cn][mem].items():
                if isinstance(e, dict):
                    out["table"][f"{cn}|{mem}|{arm}"] = {k: round(float(col(cn, mem, arm, k).mean()), 4) for k in KEYS if k in e}
        pairs = {"code_ridge-C": ("code|all9|ridge", "C"), "code_mlp-C": ("code|all9|mlp", "C"), "code_ref3-C": ("code|ref3|ridge", "C"), "ctx_ridge-C": ("ctx|all9|ridge", "C"), "ctx_mlp-C": ("ctx|all9|mlp", "C"),
                 "ctx-pca(ridge)": ("ctx|all9|ridge", "pca|all9|ridge"), "pca-code(ridge)": ("pca|all9|ridge", "code|all9|ridge"), "ctx_mlp-code_mlp": ("ctx|all9|mlp", "code|all9|mlp"), "y_ridge-C": ("y|all9|ridge", "C")}
        for name, (p, q) in pairs.items():
            for k in ("pesq_kenv", "corr_8_20", "corr_20_100"):
                x = col(cn, A, p, k) - col(cn, A, q, k)
                out["diff"][f"{cn}|{name}|{k}"] = {"mean": round(float(x.mean()), 4), "ci95": boot(x), "n_pos": int((x > 0).sum())}
    t, df = out["table"], out["diff"]
    ctrl = t[f"self|{A}|y|all9|ridge"]
    best = max(("code_ridge-C", "code_mlp-C"), key=lambda n: df[f"self|{n}|pesq_kenv"]["mean"])
    circ = df[f"self|{best}|pesq_kenv"]
    steps = {n: df[f"self|{n}|pesq_kenv"] for n in ("ctx-pca(ridge)", "pca-code(ridge)", "ctx_mlp-code_mlp")}
    out["lines"] = {
        "control": {"pesq": ctrl["pesq_kenv"], "corr_20_100": ctrl["corr_20_100"], "pass": bool(ctrl["pesq_kenv"] >= 3.30 and ctrl["corr_20_100"] >= 0.80)},
        "circ": {"best": best, **circ, "pass": bool(circ["mean"] >= 0.30 and circ["ci95"][0] > 0.15), "near": bool(circ["mean"] < 0.15)},
        "step": {n: {**e, "pass": bool(e["mean"] >= 0.30 and e["ci95"][0] > 0.15), "near": bool(e["mean"] < 0.15)} for n, e in steps.items()},
        "ctx_vs_C": {n: df[f"self|{n}|pesq_kenv"] for n in ("ctx_ridge-C", "ctx_mlp-C")},
    }
    for k, e in t.items():
        print(k.ljust(34), " ".join(f"{a}={b:.3f}" for a, b in e.items()))
    for k, e in df.items():
        print(k.ljust(44), e)
    print(json.dumps(out["lines"], ensure_ascii=False, indent=1))
    (ROOT / "results/snv_p127/verdict_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
