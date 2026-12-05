"""段 P130 step b(diag): 澄んだ本物の男声で門が掛かったフレームで製品の経路が変えている物(高さの追跡の切替・包絡の重み)と、掛かる区間の長さ。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p130_gate.py
"""
from __future__ import annotations

import json

import numpy as np
import torch

import p130_where as W

EV, P, DEV = W.EV, W.P, W.DEV
FR = EV.SR / P.H


def runs(b: np.ndarray) -> list[int]:
    out, n = [], 0
    for v in b.tolist():
        if v:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


@torch.no_grad()
def main() -> None:
    import snv_f0v4 as V4

    E = EV.Ens(W.SYS, EV.load_gen())
    part = E.parts[0]
    MK, M = part.SEP, part.sep
    thr = M.thr
    rows: dict = {}
    for name, u, _enr in W.sources():
        x = np.asarray(u["wav"], np.float32)
        ug = MK.features(M, x, DEV)
        M.thr = 2.0
        u0 = MK.features(M, x, DEV)
        M.thr = thr
        p, op = ug["gate_p"], ug["gate"] > 0.5
        mon = op | (p >= thr)
        Tn = len(p)
        xt = torch.from_numpy(x[: Tn * P.H])
        fn, _fv, _bn = V4.f0_dual_track(xt)
        fn = fn.cpu().numpy()
        fg = ug["f0"]
        vn, vg = fn > 0, fg > 0
        rs = runs(mon)
        both = mon & vn & vg
        dy = (ug["y"] - u0["y"]) * 10.0
        r = {
            "sec": Tn / FR, "mon": float(mon.mean()), "op": float(op.mean()), "n_mon": int(mon.sum()),
            "runs_per_s": len(rs) / (Tn / FR), "run_median": float(np.median(rs)) if rs else 0.0, "run_short": float(np.mean([q <= 3 for q in rs])) if rs else 0.0,
            "flip_on_mon": float((mon & (vn != vg)).sum()) / max(1, int(mon.sum())),
            "lost_on_mon": float((mon & vn & ~vg).sum()) / max(1, int(mon.sum())), "gained_on_mon": float((mon & ~vn & vg).sum()) / max(1, int(mon.sum())),
            "gross_on_mon": float((np.abs(W.cents(fg[both], fn[both])) > 100.0).sum()) / max(1, int(both.sum())),
            "c0_db_median": float(np.median(np.abs(dy[0, mon]))) if mon.any() else 0.0, "c0_db_p90": float(np.quantile(np.abs(dy[0, mon]), 0.9)) if mon.any() else 0.0,
            "env_db_median": float(np.median(np.abs(dy[1:25, mon]).mean(0))) if mon.any() else 0.0,
            "flips_per_s_all": float((vn != vg).sum()) / (Tn / FR), "edges_per_s_gate": float((np.diff(vg.astype(int)) != 0).sum()) / (Tn / FR), "edges_per_s_nogate": float((np.diff((u0["f0"] > 0).astype(int)) != 0).sum()) / (Tn / FR),
            "nogate_eq_v4": bool(np.array_equal(u0["f0"] > 0, vn)),
        }
        rows[name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    tot = sum(r["n_mon"] for r in rows.values())
    wm = lambda k: float(sum(r[k] * r["n_mon"] for r in rows.values()) / max(1, tot))
    summ = {"n_src": len(rows), "n_with_mon": int(sum(r["n_mon"] > 0 for r in rows.values())), "mon": float(np.mean([r["mon"] for r in rows.values()])),
            "runs_per_s": float(np.mean([r["runs_per_s"] for r in rows.values()])), "run_short": float(np.mean([r["run_short"] for r in rows.values() if r["n_mon"]])), "run_median": float(np.median([r["run_median"] for r in rows.values() if r["n_mon"]])),
            "flip_on_mon": wm("flip_on_mon"), "lost_on_mon": wm("lost_on_mon"), "gained_on_mon": wm("gained_on_mon"), "gross_on_mon": wm("gross_on_mon"), "c0_db_median": wm("c0_db_median"), "c0_db_p90": wm("c0_db_p90"), "env_db_median": wm("env_db_median"),
            "flips_per_s_all": float(np.mean([r["flips_per_s_all"] for r in rows.values()])), "edges_per_s_gate": float(np.mean([r["edges_per_s_gate"] for r in rows.values()])), "edges_per_s_nogate": float(np.mean([r["edges_per_s_nogate"] for r in rows.values()]))}
    summ["lines"] = {"f0_switch": bool(summ["flip_on_mon"] >= 0.10), "env": bool(summ["c0_db_median"] >= 1.0), "fragment": bool(summ["run_short"] >= 0.5)}
    print("SUMMARY", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    (W.OUT / "gate_what.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
