"""段 P135 step e(diag): 擬似操作者の版 x16 の源の包絡(と、同じ声の澄んだ源)から、目標の包絡を声ごとのリッジ回帰でどこまで読めるか。帯 × 行の取りこぼし。
    cd training && uv run --no-sync python snv_diag/p135_ridge.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from p135_suff import lost, sums

ROOT = Path(__file__).resolve().parent.parent.parent
LAGS = (0, 2, 4, 8)
LAM = (1e-2, 1e-1, 1.0, 10.0)
SRC = {"x16": "data/snv_p_feat_x16_v4", "self": "data/snv_p_feat_v4"}
TGT = "data/snv_p_feat_v4"
TRAIN, HELD, TEST = (0, 1, 2, 3, 4, 6, 7, 8), 9, 5


def env(d: str, v: str, j: int) -> np.ndarray:
    return np.load(ROOT / d / "e1" / v / f"t0{j}.npz")["env"][:25].astype(np.float64)


def stack(x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.concatenate([np.repeat(x[:, :1], l, 1), x[:, : x.shape[1] - l]], 1) if l else x for l in LAGS], 0)


def fit(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple:
    mx, my = X.mean(1, keepdims=True), Y.mean(1, keepdims=True)
    sx = X.std(1, keepdims=True) + 1e-6
    Xn = (X - mx) / sx
    W = np.linalg.solve(Xn @ Xn.T + lam * X.shape[1] * np.eye(X.shape[0]), Xn @ (Y - my).T).T
    return W, mx, sx, my


def pred(m: tuple, X: np.ndarray) -> np.ndarray:
    W, mx, sx, my = m
    return W @ ((X - mx) / sx) + my


def main() -> None:
    voices = json.loads((ROOT / "results/snv_p134/wav/meta_base.json").read_text())["voices"]
    man = json.loads((ROOT / "data/snv_p_feat_x16_v4/manifest.json").read_text())["voices"]
    rows: dict = {}
    for v in voices:
        r: dict = {"floor_db": man[v]["room"]["floor_db"] if man[v]["room"]["floor_db"] is not None else -90.0, "rt60": man[v]["room"]["rt60"], "alpha": man[v]["alpha"], "r": man[v]["r"]}
        for sn, sd in SRC.items():
            pair = lambda j: (stack(env(sd, v, j)), env(TGT, v, j))
            ps = [pair(j) for j in TRAIN]
            ps = [(x[:, : min(x.shape[1], y.shape[1])], y[:, : min(x.shape[1], y.shape[1])]) for x, y in ps]
            X, Y = np.concatenate([p[0] for p in ps], 1), np.concatenate([p[1] for p in ps], 1)
            xh, yh = pair(HELD)
            n = min(xh.shape[1], yh.shape[1])
            best = min(LAM, key=lambda l: float(((pred(fit(X, Y, l), xh[:, :n]) - yh[:, :n]) ** 2).mean()))
            m = fit(np.concatenate([X, xh[:, :n]], 1), np.concatenate([Y, yh[:, :n]], 1), best)
            xt, yt = pair(TEST)
            n = min(xt.shape[1], yt.shape[1])
            r[sn] = sums(pred(m, xt[:, :n]), yt[:, :n])
            r[sn + "_lam"] = best
            if sn == "x16":
                r["x16_raw"] = sums(xt[:25, :n], yt[:, :n])
        rows[v] = r
    pk = [f"{g}|{b}" for g in ("r7_12", "r13_24") for b in ("lt2", "2_8")]
    summ: dict = {}
    for sn in ("x16", "self", "x16_raw"):
        tot = {q: [sum(rows[v][sn][q][i] for v in voices) for i in range(3)] for q in rows[voices[0]][sn]}
        summ[sn] = {"primary": round(lost(tot, pk), 4), "by": {q: round(1.0 - t[2] * t[2] / (t[0] * t[1]), 3) for q, t in tot.items()}}
        print(f"{sn:8s} primary {summ[sn]['primary']:.3f} | " + " ".join(f"{g}:" + "/".join(f"{summ[sn]['by'][g + '|' + b]:.2f}" for b in ("lt2", "2_8", "8_20", "gt20")) for g in ("c0", "r1_6", "r7_12", "r13_24")), flush=True)
    per = np.array([lost(rows[v]["x16"], pk) for v in voices])
    fl = np.array([rows[v]["floor_db"] for v in voices])
    rt = np.array([rows[v]["rt60"] for v in voices])
    o = np.argsort(fl)
    t = len(o) // 3
    summ["x16_by_floor"] = {"quiet": [round(float(fl[o[:t]].mean()), 1), round(float(per[o[:t]].mean()), 3)], "mid": [round(float(fl[o[t:2 * t]].mean()), 1), round(float(per[o[t:2 * t]].mean()), 3)], "loud": [round(float(fl[o[2 * t:]].mean()), 1), round(float(per[o[2 * t:]].mean()), 3)]}
    summ["corr_lost_floor"] = round(float(np.corrcoef(per, fl)[0, 1]), 3)
    summ["corr_lost_rt60"] = round(float(np.corrcoef(per, rt)[0, 1]), 3)
    summ["floor_range"] = [round(float(fl.min()), 1), round(float(fl.max()), 1)]
    print(json.dumps({k: summ[k] for k in ("x16_by_floor", "corr_lost_floor", "corr_lost_rt60", "floor_range")}), flush=True)
    (ROOT / "results/snv_p135/ridge.json").write_text(json.dumps({"summary": summ, "rows": {v: {k: q for k, q in r.items() if not isinstance(q, dict)} | {"x16_primary": float(lost(r["x16"], pk))} for v, r in rows.items()}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
