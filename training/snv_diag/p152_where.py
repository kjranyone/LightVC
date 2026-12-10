"""段 P152 step b(results/snv_p152/prereg.yaml の step_b・記録・学習なし): 対の隔たり(WavLM 12 層・フレームごとの余弦の距離)を、元の音 N のフレームの音量で「声の在る所」(N の 20 ms の RMS が最大から −35 dB 以内)と「静かな所」に分け、腕ごとに平均と全体への寄与を出す。鎖の損失と除去網の外れがどちらに在るかを決める。
    cd training && HF_HUB_DISABLE_IMPLICIT_TOKEN=1 uv run --no-sync python snv_diag/p152_where.py [arms=K144_SELF,K144_CH,K144_CHE,K152C_CH,K144,K152C_X]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_rule as R

ROOT = R.ROOT
OUT = ROOT / "results/snv_p152/where.json"
FR = 320
TH_DB = -35.0


def act(xn: np.ndarray, n: int) -> np.ndarray:
    x16 = xn[::3]
    e = np.array([np.sqrt(np.mean(x16[i * FR:(i + 1) * FR] ** 2) + 1e-12) for i in range(n)])
    db = 20 * np.log10(e + 1e-9)
    return db > db.max() + TH_DB


def main() -> None:
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    arms = opt.get("arms", "K144_SELF,K144_CH,K144_CHE,K144_CHN,K144_CHR,K152C_CH,K152U_CH,K144,K152C_X").split(",")
    voices = sorted(p.stem for p in (R.W / "N").glob("*.wav"))
    ssl = R.Ssl()
    rows: dict = {a: {"act": [], "quiet": [], "share_quiet": [], "frac_quiet": []} for a in arms}
    for v in voices:
        xn = R.load("N", v)
        hn = ssl(xn)[12]
        for a in arms:
            w = R.load(a, v)
            hp = ssl(R.lag_align(w, xn))[12]
            m = min(len(hp), len(hn))
            d = 1.0 - (hp[:m] * hn[:m]).sum(1) / (np.linalg.norm(hp[:m], axis=1) * np.linalg.norm(hn[:m], axis=1) + 1e-9)
            k = act(xn, m)
            rows[a]["act"].append(float(d[k].mean()))
            rows[a]["quiet"].append(float(d[~k].mean()) if (~k).any() else 0.0)
            rows[a]["share_quiet"].append(float(d[~k].sum() / d.sum()))
            rows[a]["frac_quiet"].append(float((~k).mean()))
        print(v, {a: (round(rows[a]["act"][-1], 4), round(rows[a]["quiet"][-1], 4)) for a in arms}, flush=True)
    out = {"th_db": TH_DB, "voices": len(voices), "arms": {a: {k: round(float(np.mean(q)), 4) for k, q in r.items()} for a, r in rows.items()}}
    for a in arms:
        for b in ("K144_SELF", "K144_CH"):
            if a != b and b in rows:
                out.setdefault("diff", {})[f"{a}-{b}"] = {k: round(float(np.mean(np.array(rows[a][k]) - np.array(rows[b][k]))), 4) for k in ("act", "quiet")}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
