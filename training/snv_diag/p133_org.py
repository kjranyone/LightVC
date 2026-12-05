"""段 P133 step m の起動前の確かめ(diag): 入力の乱し hpeak(教師の高さの 2 倍 / 3 倍の倍音だけを持ち上げる狭い山)が、合成の検証の男声の上で、追跡器 t3 の倍の読みを再現するか。倍に読むフレームの周期性と倍音の形を 8 番の話者(results/snv_p133/dec.json)と比べる。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_org.py
"""
from __future__ import annotations

import json

import librosa
import numpy as np
import torch

import p130_where as W
import p133_dec as D
import p133_sub as S
import train_snv_p132 as TP

ROOT, SR, H = W.ROOT, W.P.SR, W.P.H


@torch.no_grad()
def main() -> None:
    nets = {k: D.load(v) for k, v in D.CKS.items()}
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    g = np.random.default_rng(1336)
    acc: dict = {}
    fail: dict = {}
    for v in [q for q in val if q.startswith("em")]:
        x0 = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x0) // H
        x0 = x0[: n * H]
        ft = np.load(TP.TEACH / f"e1/{v}/t05.npz")["f0"].astype(np.float64)
        m = min(n, len(ft))
        ft = ft[:m]
        loud = S.loud_of(x0, ft)
        for cond, reps in (("clean", 1), ("hpeak", 4), ("hrand", 4)):
            for _ in range(reps):
                x = x0 if cond == "clean" else getattr(TP, cond)(torch.from_numpy(x0), torch.from_numpy(ft), g).numpy()
                for tk, M in nets.items():
                    z, sal = D.read(M, x)
                    f = TP.decode(z[None], 0.8)[0].numpy().astype(np.float64)[:m]
                    ce = W.cents(f, ft)
                    vv = loud & (f > 0)
                    a = acc.setdefault((cond, tk), {"loud": 0, "voiced": 0, "up": 0, "down": 0, "gross": 0})
                    a["loud"] += int(loud.sum())
                    a["voiced"] += int(vv.sum())
                    up = vv & (np.abs(ce - 1200.0) < 150.0)
                    a["up"] += int(up.sum())
                    a["down"] += int((vv & (np.abs(ce + 1200.0) < 150.0)).sum())
                    a["gross"] += int((vv & (np.abs(ce) > 100.0)).sum())
                    if cond != "clean" and tk == "t3" and up.sum():
                        q1, q2 = D.sal_pair(sal[:m], ft, up, 0)
                        st = fail.setdefault(cond, ([], [], []))
                        st[0].append(q1)
                        st[1].append(q2)
                        st[2].append(D.harm_profile(x, np.flatnonzero(up), ft))
    out = {f"{c}|{t}": {"up_share": a["up"] / a["loud"], "down_share": a["down"] / a["loud"], "gross_share": a["gross"] / a["loud"], "voiced": a["voiced"] / a["loud"], "frames": a["loud"]} for (c, t), a in acc.items()}
    for cond, (s1s, s2s, prof) in fail.items():
        s1, s2 = np.concatenate(s1s), np.concatenate(s2s)
        out[f"t3_up_frames_on_{cond}"] = {"n": int(len(s1)), "sal_true": float(np.median(s1)), "sal_double": float(np.median(s2)), "gap_median": float(np.median(s1 - s2)), "share_gap_ge_0.03": float((s1 - s2 >= 0.03).mean()), "harm_db": [float(q) for q in np.median(np.array(prof), 0)]}
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p133/org.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
