"""段 P133 step j(分かれ道 J_pass の測り): 合成の検証の声(普通の発話 t05・t06 と音素の無い発声)で、追跡器 t3 と学び直した追跡器(P133_TAG・既定 snv_p133_t4)の読みの食い違い(有声の判定・両方が有声のフレームの 1 半音超)。
    cd training && SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_t34.py
"""
from __future__ import annotations

import json
import os

import librosa
import numpy as np
import torch

import snv_f0v5 as V5
import train_snv_p132 as TP

ROOT, SR, H = TP.ROOT, TP.SR, TP.H
TAG = __import__("os").environ.get("P133_TAG", "snv_p133_t4")
CKS = ("results/snv_p132_t3/last.pt", f"results/{TAG}/last.pt")


@torch.no_grad()
def main() -> None:
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    jobs = [("syn_m" if v.startswith("em") else "syn_f", ROOT / f"data/snv_e1/{v}/t{t:02d}.wav") for v in val for t in (5, 6)]
    jobs += [("nv", ROOT / f"data/snv_e1nv/{v}/{k}.wav") for v in val[::3] for k in TP.NV if (ROOT / f"data/snv_e1nv/{v}/{k}.wav").exists()]
    acc: dict = {}
    for kind, wav in jobs:
        x = librosa.load(str(wav), sr=SR, mono=True)[0].astype(np.float32)
        x = torch.from_numpy(x[: (len(x) // H) * H])
        fs = []
        for ck in CKS:
            os.environ["SNV_F0V5"] = ck
            fs.append(TP.decode(V5.logits(x)[None], 0.8)[0].numpy().astype(np.float64))
        a, b = fs
        both = (a > 0) & (b > 0)
        r = acc.setdefault(kind, {"n": 0, "v_diff": 0, "v_any": 0, "both": 0, "gt100": 0})
        r["n"] += len(a)
        r["v_diff"] += int(((a > 0) != (b > 0)).sum())
        r["v_any"] += int(((a > 0) | (b > 0)).sum())
        r["both"] += int(both.sum())
        r["gt100"] += int((np.abs(1200 * np.log2(a[both] / b[both])) > 100).sum())
    tot = {k: sum(r[k] for r in acc.values()) for k in ("n", "v_diff", "v_any", "both", "gt100")}
    out = {k: {"v_diff_of_frames": r["v_diff"] / r["n"], "v_diff_of_voiced": r["v_diff"] / max(1, r["v_any"]), "gt100_of_both": r["gt100"] / max(1, r["both"]), "frames": r["n"]} for k, r in (acc | {"all": tot}).items()}
    print(json.dumps(out, indent=1), flush=True)
    (ROOT / f"results/{TAG}/t34.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
