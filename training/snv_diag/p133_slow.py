"""段 P133 step p(diag): 合成の検証の男声を遅回し(高さと共鳴を 0.75 倍)にして、入力の乱しと組み合わせたときの追跡器 t3 の倍の読み。未使用の devA の倍読みの 4 人で、製品の追跡が基準と合うフレームに限った倍の率。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_slow.py
"""
from __future__ import annotations

import json
import os

import librosa
import numpy as np
import torch

import p130_where as W
import p133_dec as D
import p133_sub as S
import snv_f0v4 as V4
import train_snv_p132 as TP

ROOT, SR, H = W.ROOT, W.P.SR, W.P.H
FRESH = ("c1751153", "c097d38c", "cedf3e6c", "ca43017d")
R = (1.0, 0.75)


def slow(x: np.ndarray, ft: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    if r == 1.0:
        return x, ft
    y = librosa.resample(x.astype(np.float64), orig_sr=SR, target_sr=int(round(SR / r))).astype(np.float32)
    n = len(y) // H
    idx = np.clip(np.round(np.arange(n) * r).astype(int), 0, len(ft) - 1)
    return y[: n * H], ft[idx] * r


@torch.no_grad()
def main() -> None:
    nets = {k: D.load(v) for k, v in D.CKS.items()}
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    g = np.random.default_rng(1337)
    acc: dict = {}
    fail: dict = {}
    for v in [q for q in val if q.startswith("em")]:
        x0 = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x0) // H
        x0 = x0[: n * H]
        ft0 = np.load(TP.TEACH / f"e1/{v}/t05.npz")["f0"].astype(np.float64)[:n]
        for r in R:
            xs, ft = slow(x0, ft0, r)
            m = min(len(xs) // H, len(ft))
            ft = ft[:m]
            loud = S.loud_of(xs, ft)
            for cond, reps in (("clean", 1), ("lowcut", 3), ("hrand", 3), ("hpeak", 3)):
                for _ in range(reps):
                    x = xs if cond == "clean" else (TP.lowcut(xs, g) if cond == "lowcut" else getattr(TP, cond)(torch.from_numpy(xs), torch.from_numpy(ft), g).numpy())
                    for tk, M in nets.items():
                        z, sal = D.read(M, x)
                        f = TP.decode(z[None], 0.8)[0].numpy().astype(np.float64)[:m]
                        ce = W.cents(f, ft)
                        vv = loud & (f > 0)
                        up = vv & (np.abs(ce - 1200.0) < 150.0)
                        a = acc.setdefault((r, cond, tk), {"loud": 0, "voiced": 0, "up": 0, "down": 0, "gross": 0, "lo": 0, "lo_up": 0})
                        a["loud"] += int(loud.sum())
                        a["voiced"] += int(vv.sum())
                        a["up"] += int(up.sum())
                        a["down"] += int((vv & (np.abs(ce + 1200.0) < 150.0)).sum())
                        a["gross"] += int((vv & (np.abs(ce) > 100.0)).sum())
                        a["lo"] += int((loud & (ft < 110.0)).sum())
                        a["lo_up"] += int((up & (ft < 110.0)).sum())
                        if tk == "t3" and r != 1.0 and up.sum():
                            q1, q2 = D.sal_pair(sal[:m], ft, up, 0)
                            st = fail.setdefault(cond, ([], []))
                            st[0].append(q1)
                            st[1].append(q2)
    out: dict = {"syn": {f"r{r}|{c}|{t}": {"up_share": a["up"] / a["loud"], "down_share": a["down"] / a["loud"], "gross_share": a["gross"] / a["loud"], "voiced": a["voiced"] / a["loud"], "frames": a["loud"], "share_below_110": a["lo"] / a["loud"], "up_share_below_110": a["lo_up"] / max(1, a["lo"])} for (r, c, t), a in acc.items()}}
    out["t3_up_frames_slow"] = {c: {"n": int(len(np.concatenate(s1))), "sal_true": float(np.median(np.concatenate(s1))), "sal_double": float(np.median(np.concatenate(s2))), "share_gap_ge_0.03": float((np.concatenate(s1) - np.concatenate(s2) >= 0.03).mean())} for c, (s1, s2) in fail.items()}
    for k, r in out["syn"].items():
        print(k, json.dumps({a: round(b, 4) for a, b in r.items()}), flush=True)
    print("fail", json.dumps(out["t3_up_frames_slow"]), flush=True)
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    out["fresh"] = {}
    for s in [q for q in man["speakers"] if q["split"] == "devA"][16:76]:
        if s["speaker"][:8] not in FRESH:
            continue
        x = librosa.load(str(ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav"), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x) // H
        x = x[: n * H]
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        loud = S.loud_of(x, h)
        os.environ.pop("SNV_F0V5", None)
        _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
        f4 = W.shift(fv4.numpy().astype(np.float64)[:n], -2)
        ce4 = W.cents(f4, h)
        f, _, _ = S.read(nets["t3"], x)
        f5 = W.shift(np.pad(f, (0, max(0, n - len(f))))[:n], -1)
        up = loud & (f5 > 0) & (np.abs(W.cents(f5, h) - 1200.0) < 150.0)
        r = {"loud": int(loud.sum()), "med_hz": float(np.median(h[loud])), "up_any": float(up.sum() / loud.sum()), "up_v4_ok": float((up & (f4 > 0) & (np.abs(ce4) <= 100.0)).sum() / loud.sum()), "up_v4_also_up": float((up & (f4 > 0) & (np.abs(ce4 - 1200.0) < 150.0)).sum() / loud.sum()), "v4_up_any": float((loud & (f4 > 0) & (np.abs(ce4 - 1200.0) < 150.0)).sum() / loud.sum()), "med_hz_at_up": float(np.median(h[up])) if up.sum() else 0.0}
        out["fresh"][s["speaker"][:8]] = r
        print("fresh", s["speaker"][:8], json.dumps({a: round(b, 4) for a, b in r.items()}), flush=True)
    (ROOT / "results/snv_p133/slow.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
