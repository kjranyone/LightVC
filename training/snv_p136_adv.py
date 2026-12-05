"""段 P136 step c2(results/diag_p136_adv/prereg.yaml): 回路の出力の包絡が、演奏の符号と目標の構造に噛み合った自然な軌跡かを見る条件つきの判定器。学習時だけ使う(推論の経路に入らない)。
    cd training && uv run --no-sync python snv_p136_adv.py
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm

NE = 25
POOLS = (1, 2, 4)


class CD(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor, pool: int, da: int = 64, dz: int = 256, ch: tuple = (64, 128, 256, 256)) -> None:
        super().__init__()
        self.pool = pool
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())
        self.pa = nn.Conv1d(da, 32, 1)
        self.pz = nn.Linear(dz, 32)
        cs, c0 = [], NE + 64
        for i, c in enumerate(ch):
            cs.append(weight_norm(nn.Conv1d(c0, c, 5, stride=1 if i == 0 else 2, padding=2)))
            c0 = c
        self.cs = nn.ModuleList(cs)
        self.head = weight_norm(nn.Conv1d(c0, 1, 3, padding=1))

    def forward(self, y: torch.Tensor, a: torch.Tensor, z: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, list, torch.Tensor]:
        e = (y[:, :NE] - self.mean[None, :, None]) / self.std[None, :, None]
        x = torch.cat([e, self.pa(a), self.pz(z)[..., None].expand(-1, -1, y.shape[-1])], 1)
        w = m[:, None].float()
        if self.pool > 1:
            x, w = F.avg_pool1d(x, self.pool), F.avg_pool1d(w, self.pool)
        fs = []
        for c in self.cs:
            x = F.leaky_relu(c(x), 0.2)
            fs.append(x)
        o = self.head(x)
        return o, fs, (F.adaptive_avg_pool1d(w, o.shape[-1]) > 0.99).float()


class Critic(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.ds = nn.ModuleList([CD(mean, std, p) for p in POOLS])

    def d_loss(self, real: torch.Tensor, fake: torch.Tensor, a: torch.Tensor, z: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        ls = []
        for d in self.ds:
            r, _, w = d(real, a, z, m)
            f, _, _ = d(fake, a, z, m)
            ls.append((((r - 1) ** 2 + f ** 2) * w).sum() / w.sum().clamp(min=1.0))
        return sum(ls) / len(ls)

    def g_loss(self, real: torch.Tensor, fake: torch.Tensor, a: torch.Tensor, z: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        la, lf = [], []
        for d in self.ds:
            with torch.no_grad():
                _, fr, _ = d(real, a, z, m)
            f, ff, w = d(fake, a, z, m)
            la.append((((f - 1) ** 2) * w).sum() / w.sum().clamp(min=1.0))
            lf.append(sum((p - q).abs().mean() for p, q in zip(ff, fr)) / len(ff))
        return sum(la) / len(la), sum(lf) / len(lf)


def unit() -> None:
    torch.manual_seed(0)
    C = Critic(torch.zeros(NE), torch.ones(NE))
    y, y2 = torch.randn(2, 29, 400), torch.randn(2, 29, 400)
    a, z = torch.randn(2, 64, 400), torch.randn(2, 256)
    m = torch.ones(2, 400)
    m[:, :100] = 0
    ld = C.d_loss(y, y2, a, z, m)
    la, lf = C.g_loss(y, y2.requires_grad_(True), a, z, m)
    assert ld.ndim == 0 and la.ndim == 0 and lf.ndim == 0 and torch.isfinite(ld + la + lf)
    g = torch.autograd.grad(la, y2)[0]
    assert float(g[:, :NE].abs().sum()) > 0 and float(g[:, NE:].abs().sum()) == 0, "周期性の行に勾配が出ている"
    y3 = y.clone()
    y3[..., :60] = 5.0
    o1, _, w1 = C.ds[0](y, a, z, m)
    o3, _, _ = C.ds[0](y3, a, z, m)
    assert float(((o1 - o3).abs() * w1).max()) == 0.0, "覆いの外の入力が覆いの内の出力を動かしている"
    a2 = a.clone()
    a2[..., 200:] += 1.0
    assert float((C.ds[0](y, a2, z, m)[0] - o1).abs().max()) > 1e-4, "条件(符号)が判定器の出力を動かしていない"
    print("adv unit ok(損失が有限・周期性の行に勾配なし・覆いの外は効かない・条件が効く)・params", sum(q.numel() for q in C.parameters()), flush=True)


if __name__ == "__main__":
    unit()
