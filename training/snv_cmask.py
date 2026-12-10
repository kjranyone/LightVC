"""段 P153 step b(current/paper_snv.md 命題 6d・results/snv_p153/prereg.yaml): 録音の経路の升の選びの重み m_c(2048 点の左寄せの窓・ホップ 240・振幅の重み)を、波形でなく製品の前段の升の上で掛ける(先読みを足さない製品の形)。
包絡 y と周期性 = train_snv_mask.features_with_mask に渡る重み(門の重みか 1)に m_c を掛ける。固定の窓の包絡 yc と短い窓の c0(snv_p0_front.fixed_env)= 帯の通過の比 √((m_c² ⊙ P)·fb / P·fb) を mel の帯の振幅に掛ける。高さ・有声・門は元の波形のまま。
install() の後、with active(m_c): の中の前段の計算だけに掛かる(外では元の関数と 1 bit 同じ)。active(m_c, only="y" | "yc") = 包絡 y と周期性だけ / 固定の窓の包絡だけに掛ける(診断の切り分け)。
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

import pae as PA
import snv_p0_front as P0
import train_snv_mask as TM

CUR: dict = {"m": None, "only": None}
_FWM = TM.features_with_mask
_FE = P0.fixed_env


def band_gain(x: np.ndarray, mc: torch.Tensor, n: int) -> np.ndarray:
    Tn = min(n, mc.shape[0], len(x) // P0.H)
    pw = P0.power_p(torch.from_numpy(np.asarray(x[: Tn * P0.H], np.float64)), Tn)
    fb = PA._np_consts()[0]
    num, den = (pw * mc[:Tn].double().pow(2)).numpy() @ fb.T, pw.numpy() @ fb.T
    g = np.ones((n, fb.shape[0]))
    g[:Tn] = np.where(den > 0, np.sqrt(np.divide(num, den, out=np.ones_like(num), where=den > 0)), 1.0)
    return g


def fwm(x: np.ndarray, m: torch.Tensor, f0=None, f0_env=None) -> dict:
    if CUR["m"] is not None and CUR["only"] != "yc":
        Tn = m.shape[0]
        mc = CUR["m"].double()
        mc = torch.cat([mc, torch.ones(max(0, Tn - mc.shape[0]), mc.shape[1], dtype=torch.float64)], 0)[:Tn]
        m = m.double() * mc
    return _FWM(x, m, f0, f0_env)


def fe(x: np.ndarray, n: int, win_ms: float = 40.0) -> np.ndarray:
    if CUR["m"] is None or CUR["only"] == "y":
        return _FE(x, n, win_ms)
    fb, dct = PA._np_consts()
    g = band_gain(x, CUR["m"], n)
    W = int(win_ms * 1e-3 * P0.SR)
    xp = np.concatenate([np.zeros(W), np.asarray(x, np.float64), np.zeros(max(0, (n + 1) * P0.H - len(x)))])
    w = np.hanning(W)
    out = np.empty((25, n), np.float32)
    for a in range(0, n, 256):
        t = np.arange(a, min(a + 256, n))
        idx = ((t + 1) * P0.H)[:, None] + np.arange(W)[None]
        amp = np.abs(np.fft.rfft(xp[idx] * w, PA.NFFT, axis=1))
        out[:, t] = dct[:25] @ np.log(np.maximum((amp @ fb.T) * g[t], 1e-5)).T
    return out


def install() -> None:
    TM.features_with_mask = fwm
    P0.fixed_env = fe


@contextmanager
def active(m: torch.Tensor, only: str | None = None):
    assert TM.features_with_mask is fwm and P0.fixed_env is fe, "snv_cmask.install() が先に要る"
    assert only in (None, "y", "yc"), only
    CUR["m"], CUR["only"] = m, only
    try:
        yield
    finally:
        CUR["m"], CUR["only"] = None, None


def self_test(x: np.ndarray) -> None:
    install()
    n = len(x) // P0.H
    a = _FE(x, n)
    with active(torch.ones(n, TM.NB, dtype=torch.float64)):
        b = fe(x, n)
    assert float(np.abs(a - b).max()) < 1e-4, ("重み 1 で固定の窓の包絡が変わる", float(np.abs(a - b).max()))
    assert np.array_equal(fe(x, n), a), "重みの外で固定の窓の包絡が元と違う"
