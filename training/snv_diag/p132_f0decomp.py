"""段 P132 step c(diag): 教師の写し(T)の高さだけを、厳しい側の読みの成分(有声の落ち・値の外れ・遅れ)ごとに替えて、写しの PESQ の落ちを分ける。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p132_f0decomp.py
"""
from __future__ import annotations

import json

import librosa
import numpy as np
import torch

import p119_copy as C9
import p130_copyswap as CS
import p130_where as W
import train_snv_p1 as T

EV, P, PE, DEV, ROOT = W.EV, W.P, W.PE, W.DEV, W.ROOT
VOICES = ("ef032", "ef100", "ef096", "em594")


@torch.no_grad()
def main() -> None:
    gen = EV.load_gen()
    E = EV.Ens(W.SYS, gen)
    rows: dict = {}
    for v in VOICES:
        x = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=EV.SR, mono=True)[0].astype(np.float32)
        d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        fh, per = d["f0"].astype(np.float32), d["per"]
        fh, per = np.concatenate([fh[:1], fh[:-1]]), np.concatenate([per[:, :1], per[:, :-1]], 1)
        yt = T.to_y(d["env"], per, fh)[:29]
        f = E.parts[0].prep(PE.raw_utt(x))
        n = min(yt.shape[1], len(f["f0"]), len(fh))
        yt, fh, fc = yt[:, :n], fh[:n], f["f0"][:n]
        rel = d["env"][0, :n] - d["env"][0, :n].max()

        def play(f0: np.ndarray) -> np.ndarray:
            ym = torch.from_numpy(np.ascontiguousarray(yt))[None].to(DEV).float()
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            return np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0.astype(np.float32)))[None].to(DEV), x, f0), np.float32)

        ps = lambda f0: float(PE.wb_pesq_opt(x[: n * P.H], play(f0)))
        dl = max(range(-4, 5), key=lambda q: ps(CS.sh(fc, q)))
        fca = CS.sh(fc, dl)
        vs = fca > 0
        both = vs & (fh > 0)
        gross = both & (np.abs(1200 * np.log2(np.maximum(fca, 1e-6) / np.maximum(fh, 1e-6))) > 100)
        r = {
            "T": ps(fh), "strict_aligned": ps(fca), "align": dl,
            "voicing_only": ps(np.where(vs, fh, 0.0)),
            "voicing_loud_only": ps(np.where(vs | (rel < -25.0), fh, 0.0)),
            "voicing_quiet_only": ps(np.where(vs | (rel >= -25.0), fh, 0.0)),
            "values_only": ps(np.where(both, fca, fh)),
            "gross_only": ps(np.where(gross, fca, fh)),
            "false_only": ps(np.where((fh <= 0) & vs, fca, fh)),
            "lag2": ps(CS.sh(fh, 2)), "lag4": ps(CS.sh(fh, 4)),
            "rates": {"miss": float(((fh > 0) & ~vs).sum() / max(1, (fh > 0).sum())), "miss_loud": float(((fh > 0) & ~vs & (rel >= -25.0)).sum() / max(1, (fh > 0).sum())), "gross": float(gross.sum() / max(1, both.sum())), "false": float(((fh <= 0) & vs).sum() / max(1, (fh <= 0).sum()))},
        }
        rows[v] = r
        print(v, json.dumps(r, ensure_ascii=False), flush=True)
    keys = [k for k in rows[VOICES[0]] if k not in ("align", "rates")]
    mean = {k: float(np.mean([rows[v][k] for v in VOICES])) for k in keys}
    summ = {"mean": mean, "drop": {k: mean[k] - mean["T"] for k in keys if k != "T"}, "rates": {k: float(np.mean([rows[v]["rates"][k] for v in VOICES])) for k in ("miss", "miss_loud", "gross", "false")}}
    print("SUMMARY", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p132/f0decomp.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
