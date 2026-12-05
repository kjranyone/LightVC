"""段 P133 step i の続き 2(diag): 追跡器 v5 が倍に読むフレームの中身。有声の島の中での跳び(隣のフレームと 600 cent 超)の数、倍に読む区間が島の頭からか途中からか、正しい級と倍の級の確率、周期性の曲線の谷、基音と第 2 倍音の強さ。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_oct2.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

import p130_where as W
import snv_f0v4 as V4
import snv_f0v5 as V5
import train_snv_p132 as TP

P, ROOT = W.P, W.ROOT
CK = os.environ.get("P133_CK", "results/snv_p132_t3/last.pt")


def jumps(f: np.ndarray) -> int:
    a, b = f[:-1], f[1:]
    m = (a > 0) & (b > 0)
    return int((np.abs(W.cents(b, a))[m] > 600.0).sum())


def harm(x: np.ndarray, t: int, f0: float) -> tuple[float, float]:
    n = 4096
    e = (t + 1) * P.H
    s = x[max(0, e - n): e]
    s = np.pad(s, (n - len(s), 0)) * np.hanning(n)
    S = np.abs(np.fft.rfft(s))
    pk = lambda f: float(S[max(1, int(round(f * n / P.SR)) - 1): int(round(f * n / P.SR)) + 2].max())
    return pk(f0), pk(2 * f0)


@torch.no_grad()
def main() -> None:
    out: dict = {}
    os.environ["SNV_F0V5"] = CK
    net = V5.net("cpu")
    for name, u, _ in W.sources():
        x = u["wav"]
        n = len(x) // P.H
        h = W.harvest(x, 55.0, 500.0, n).astype(np.float64)
        c = V4.short_c0(x, n, 20.0)[:n] * 10.0
        loud = (h > 0) & (c >= c.max() - 25.0)
        os.environ.pop("SNV_F0V5", None)
        _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
        os.environ["SNV_F0V5"] = CK
        xt = torch.from_numpy(x)
        z = V5.logits(xt)
        sal = net.salience(P.lowpass(xt[None]).float())[0].numpy().T
        f5raw = TP.decode(z[None], 0.8)[0].numpy().astype(np.float64)[:n]
        f5 = W.shift(f5raw, -1)
        f4 = W.shift(fv4.numpy().astype(np.float64)[:n], -2)
        p = torch.softmax(z[1:, :n].double(), 0).numpy().T
        p = np.concatenate([p[1:], p[-1:]], 0)
        sal = np.concatenate([sal[1:n], sal[n - 1:n]], 0)
        ce5, ce4 = W.cents(f5, h), W.cents(f4, h)
        up = loud & (f5 > 0) & (np.abs(ce5 - 1200.0) < 150.0) & (f4 > 0) & (np.abs(ce4) <= 100.0)
        ok = loud & (f5 > 0) & (np.abs(ce5) <= 100.0) & (f4 > 0) & (np.abs(ce4) <= 100.0)
        sec = n / 200.0
        r: dict = {"med_hz": float(np.median(h[loud])), "up_share": float(up.sum() / max(1, loud.sum())), "jumps_per_s": {"harvest": jumps(h) / sec, "v4_voc": jumps(f4) / sec, "v5": jumps(f5) / sec}}
        bt = np.clip(np.round(TP.BPO * np.log2(np.maximum(h, 1.0) / TP.FMIN)).astype(int), 0, TP.NBIN - 1)

        def stat(m: np.ndarray) -> dict:
            idx = np.flatnonzero(m)[:: max(1, int(m.sum()) // 300)]
            if len(idx) == 0:
                return {}
            p1 = np.array([p[t, max(0, bt[t] - 3): bt[t] + 4].sum() for t in idx])
            p2 = np.array([p[t, min(TP.NBIN - 1, bt[t] + 57): min(TP.NBIN, bt[t] + 64)].sum() for t in idx])
            s1 = np.array([sal[t, max(0, bt[t] - 2): bt[t] + 3].max() for t in idx])
            s2 = np.array([sal[t, min(TP.NBIN - 1, bt[t] + 58): min(TP.NBIN, bt[t] + 63)].max() for t in idx])
            hh = np.array([harm(x, t, h[t]) for t in idx])
            return {"n": int(m.sum()), "p_true": float(np.median(p1)), "p_double": float(np.median(p2)), "sal_true": float(np.median(s1)), "sal_double": float(np.median(s2)), "h2_over_h1_db": float(np.median(20 * np.log10((hh[:, 1] + 1e-9) / (hh[:, 0] + 1e-9))))}

        r["up"], r["ok_90_110"] = stat(up), stat(ok & (h >= 90) & (h < 110))
        head = mid = 0
        t = 0
        while t < n:
            if up[t]:
                a = t
                while t < n and up[t]:
                    t += 1
                prev = f5[a - 1] if a > 0 else 0.0
                if prev <= 0:
                    head += t - a
                else:
                    mid += t - a
            else:
                t += 1
        r["up_frames_from_onset"], r["up_frames_mid_island"] = head, mid
        out[name] = r
        print(name, json.dumps(r), flush=True)
    (ROOT / "results/snv_p133/oct2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
