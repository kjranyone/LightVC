"""高さの追跡 v5(paper_snv 段 P133): 学習した因果の追跡器(段 P132 腕 t3)の読み 1 本を、網側と包絡・写し側の両方の高さ・有声として出す。先読み 0・発話統計なし。
    SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt で snv_f0v4.f0_dual_track がこの読みを返す(SNV_F0V5_THR = 有声の閾・既定 0.8、SNV_F0V5_DEV = 既定 cpu)。
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

import snv_p0_front as P

ROOT = Path(__file__).resolve().parent.parent
_NET: dict = {}


def net(dev: str) -> torch.nn.Module:
    ck = os.environ["SNV_F0V5"]
    if (ck, dev) not in _NET:
        import train_snv_p132 as TP
        st = torch.load(ROOT / ck, map_location="cpu", weights_only=False)
        M = TP.make(st["cfg"]["ch"], tuple(st["cfg"]["dil"]), bool(st["cfg"].get("pin"))).to(dev).eval()
        M.load_state_dict(st["M"])
        _NET[(ck, dev)] = M
    return _NET[(ck, dev)]


@torch.no_grad()
def logits(x: torch.Tensor) -> torch.Tensor:
    import train_snv_p132 as TP
    dev = os.environ.get("SNV_F0V5_DEV", "cpu")
    Tn = P.n_frames(x.shape[-1])
    xc = x.detach().cpu().float()[: Tn * P.H]
    return TP.run(net(dev), xc[None].to(dev))[0].cpu()


@torch.no_grad()
def track(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import train_snv_p132 as TP
    z = logits(x)
    if os.environ.get("SNV_F0V5_CONT"):
        f = torch.from_numpy(cont(z))
    else:
        f = TP.decode(z[None], float(os.environ.get("SNV_F0V5_THR", "0.8")))[0].double()
    b = 1.0 - torch.sigmoid(z[TP.V_ROW].double())
    return f, f.clone(), b


@torch.no_grad()
def veto(x: torch.Tensor, f4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    f, _, b = track(x)
    n = min(f.shape[-1], f4.shape[-1])
    g = f4[:n].double()
    c = 1200.0 * torch.log2(f[:n].clamp(min=1e-6) / g.clamp(min=1e-6))
    m = (f[:n] > 0) & (g > 0) & ((c - 1200.0).abs() < 150.0)
    f = f.clone()
    f[:n] = torch.where(m, g, f[:n])
    return f, f.clone(), b


def med3(f: torch.Tensor) -> torch.Tensor:
    """段 P138 step g の理想の腕(後読みを使う・diag だけ): 両隣が有声のフレームの対数の高さを 3 点の中央値に替える。"""
    g = f.clone()
    v = f > 0
    m = v[1:-1] & v[:-2] & v[2:]
    l = torch.log(f.clamp(min=1e-6))
    med = torch.stack([l[:-2], l[1:-1], l[2:]]).median(0).values
    g[1:-1] = torch.where(m, torch.exp(med), f[1:-1])
    return g


CONT = {"scale_bins": 2.15, "eps": 0.060}


def cont(z: torch.Tensor) -> "np.ndarray":
    """段 P138 step h: 先読みなしの連続の復号(段 P133 step k の decode_cont と同じ式・事前分布の定数は固定)。"""
    import math

    import numpy as np

    import train_snv_p132 as TP
    thr = float(os.environ.get("SNV_F0V5_THR", "0.8"))
    lp = torch.log_softmax(z[1:].double(), 0).numpy().T
    pv = torch.sigmoid(z[TP.V_ROW].double()).numpy()
    p = np.exp(lp)
    n, nb = lp.shape
    s = CONT["scale_bins"]
    zn = 1.0 + 2.0 * sum(math.exp(-k / s) for k in range(1, nb))
    l_core, l_tail = math.log((1.0 - CONT["eps"]) / zn), math.log(CONT["eps"] / nb)
    out = np.zeros(n, np.float64)
    dist = np.abs(np.arange(nb)[:, None] - np.arange(nb)[None, :]) / s
    a = None
    for t in range(n):
        if pv[t] < thr:
            a = None
            continue
        if a is None:
            a = lp[t].copy()
        else:
            m = (a[None, :] - dist).max(1)
            a = lp[t] + np.maximum(m + l_core, a.max() + l_tail)
            a -= a.max()
        k = int(a.argmax())
        lo, hi = max(0, k - 3), min(nb, k + 4)
        w = p[t, lo:hi]
        out[t] = TP.FMIN * 2.0 ** (float((w * np.arange(lo, hi)).sum() / max(w.sum(), 1e-12)) / TP.BPO)
    return out
