"""段 P135 step g(diag・results/diag_p135_side/prereg.yaml): 符号の脇の道。話者の登録の平均で正規化した包絡(今と 2・4 フレーム前)と登録の平均から、演奏の 64 次元への加算を出す因果の網。源のフレームには操作者の登録の平均、目標の参照のフレームには目標の参照の平均を使う(同じ網)。初期値は 0(製品の回路と同じ出力)。
mode dev(step h): 入力の包絡を「登録の平均からの差」でなく「内容の級(符号帳)ごとの登録の平均からのずれ」にする(class_means・deviation)。話者の構造(級ごとの平均)を引いた演じ分けだけを運ぶ。
"""
from __future__ import annotations

import torch
import torch.nn as nn

import train_snv_p1 as T

NE = 25
LAGS = (0, 2, 4)


def class_means(xw: torch.Tensor, y: torch.Tensor, w: torch.Tensor, cb: torch.Tensor, s2: float, m: torch.Tensor, tau: float = 20.0) -> torch.Tensor:
    import snv_cmn as CM
    g = CM.posterior(xw.transpose(1, 2), cb, s2) * w[..., None]
    return (g.transpose(1, 2) @ y[:, :NE].transpose(1, 2) + tau * m[:, None]) / (g.sum(1)[..., None] + tau)


def deviation(xw: torch.Tensor, y: torch.Tensor, cb: torch.Tensor, s2: float, M: torch.Tensor) -> torch.Tensor:
    import snv_cmn as CM
    return y[:, :NE] - (CM.posterior(xw.transpose(1, 2), cb, s2) @ M).transpose(1, 2)


def mean_env(y: torch.Tensor, v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    w = (v * m.float())[:, None]
    return (y[:, :NE] * w).sum(-1) / w.sum(-1).clamp(min=1.0)


class Side(nn.Module):
    def __init__(self, gmean: torch.Tensor, gstd: torch.Tensor, d: int = 128, out: int = T.D_A) -> None:
        super().__init__()
        self.register_buffer("gmean", gmean.float())
        self.register_buffer("gstd", gstd.float())
        self.net = nn.Sequential(nn.Linear(NE * len(LAGS) + NE, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, out))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, y: torch.Tensor, m: torch.Tensor, dev: torch.Tensor | None = None) -> torch.Tensor:
        e = ((y[:, :NE] - m[..., None]) if dev is None else dev) / self.gstd[None, :, None]
        x = torch.cat([torch.cat([e[..., :1].expand(-1, -1, l), e[..., : e.shape[-1] - l]], -1) if l else e for l in LAGS], 1)
        mm = ((m - self.gmean[None]) / self.gstd[None])[..., None].expand(-1, -1, y.shape[-1])
        return self.net(torch.cat([x, mm], 1).transpose(1, 2)).transpose(1, 2)


def unit() -> None:
    torch.manual_seed(0)
    S = Side(torch.zeros(NE), torch.ones(NE)).eval()
    y = torch.randn(1, 29, 200)
    m = torch.randn(1, NE)
    with torch.no_grad():
        assert float(S(y, m).abs().max()) == 0.0, "初期値は 0"
        S.net[-1].weight.normal_(0, 0.1)
        y2 = y.clone()
        y2[..., 100:] = torch.randn(1, 29, 100)
        a, b = S(y, m), S(y2, m)
    assert torch.equal(a[..., :100], b[..., :100]), "未来不変性"
    assert float((a[..., 100:] - b[..., 100:]).abs().max()) > 1e-3, "差し替えが出力を動かしていない"
