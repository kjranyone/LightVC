"""段 P149 step h(results/snv_p149/prereg.yaml の step_h・記録・学習なし): anchmu が本物の音素の無い発声(JNV の 4 人・笑い等)で錨へ替えるフレームの割合(devB の読み上げと並べる)。
    cd training && [製品の環境変数] SNV_SWLOG=results/snv_p149/swlog_h.jsonl uv run --no-sync python snv_diag/p149_h.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p149"


def main() -> None:
    import librosa
    import torch
    import i13_bgm_dev_probe as B
    import snv_p1_eval as EV

    log = ROOT / os.environ["SNV_SWLOG"]
    log.unlink(missing_ok=True)
    gen = EV.load_gen()
    s = EV.System("ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80+fb:anchmu" for q in "abe"), gen)
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    tgt = meta["targets"][0]
    S = s.structure(f"t|{tgt}", [EV.utt(f"a0/{tgt}_{j}") for j in (0, 1, 2)])
    load = lambda q: librosa.load(str(q), sr=B.SR, mono=True)[0].astype(np.float64)
    out: dict = {}
    for sp in ("M1", "M2", "F1", "F2"):
        fs = sorted((ROOT / f"data/jnv/JNV/{sp}").glob("*.wav"))
        st = [B.utt_of(load(q)) for q in fs[:3]]
        rows = []
        for q in fs[3:]:
            u = B.utt_of(load(q))
            n0 = len(log.read_text().splitlines()) if log.exists() else 0
            with torch.no_grad():
                s.convert(u, st, S, 0)
            r = json.loads(log.read_text().splitlines()[n0])
            f = s.prep(u)
            Tn = len(f["gate"])
            x = u["wav"][: Tn * B.P.H].astype(np.float64)
            ec = 10 * np.log10((x.reshape(Tn, B.P.H) ** 2).mean(1) + 1e-12)
            act = (ec > np.percentile(ec, 99) - 40) & (ec > -70)
            rows.append({"file": q.stem, "T": r["T"], "sw": r["sw"], "sw_v": r["sw_v"], "cand": r["cand"], "act": int(act.sum()), "uv_act": int((act & (f["v"][:Tn] <= 0.5)).sum())})
            for p in s.parts:
                p.pcache.clear()
        T_ = sum(r["T"] for r in rows)
        out[sp] = {"files": len(rows), "sw_frac": round(sum(r["sw"] for r in rows) / T_, 4), "sw_of_act": round(sum(r["sw"] for r in rows) / max(sum(r["act"] for r in rows), 1), 4), "sw_of_uv_act": round(sum(r["sw"] for r in rows) / max(sum(r["uv_act"] for r in rows), 1), 4), "cand_frac": round(sum(r["cand"] for r in rows) / T_, 4), "files_sw_over_5pct": sum(1 for r in rows if r["sw"] > 0.05 * r["T"]), "worst": sorted(rows, key=lambda r: -r["sw"] / r["T"])[:3]}
        print(sp, json.dumps({k: v for k, v in out[sp].items() if k != "worst"}), flush=True)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "h_jnv_switch.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
