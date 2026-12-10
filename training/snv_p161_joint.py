"""段 P161(current/paper_snv.md 命題 4f・results/snv_p161/prereg.yaml): 3 組の符号を 1 つの回路で合わせて読む線形の合わせ。
入力 y = [ピッチ適応の包絡の Y(29 行); 固定の窓の包絡の Y(29 行)] を縦に重ねた 58 行。29 行だけのとき(描画の項 = 回路の出力を読み直す)は組 e の項を除く。
出力 = P_a(z_a) + M_b P_b(z_b) + M_e P_e(z_e) + Σ_i M_xi P_xi(z_xi)。M は 0 で始める(始めは組 a と同じ)。keep [B, n] は学習だけの項ごとの落とし。
段 P163: 追加の見方 x_i(cks["x"]・ピッチ適応の包絡を読む別の符号器)を足せる。
段 P165: 追加の見方の符号器が升の枝(cpc.nb > 0)を持つときは、入力を [Y; Y_c; 升 (nb); 床 (nb)] の 58 + 2·nb 行にし、その見方はピッチ適応の包絡と升と床を読む(58 行・29 行の入力ではその項を除く)。
段 P167: prim_c(主の回路が固定の窓の包絡を読む組 e)のときは、主の項 P_a が Y_c を、2 つの副の項 P_b・P_e がともにピッチ適応の包絡 Y を読む(29 行の入力では主の項を除く = 描画の項は使わない --no_rend)。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import train_snv_p1 as T
import train_snv_p3 as P3

ROOT = Path(__file__).resolve().parent.parent
D = T.D_Y


def stack_y(u: dict) -> dict:
    assert "yc" in u, "固定の窓の包絡が無い発話(SNV_ENVC=1 で読む)"
    return u | {"y": np.concatenate([u["y"], u["yc"]], 0).astype(np.float32)}


def zero_linear() -> nn.Linear:
    m = nn.Linear(T.D_A, T.D_A)
    nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
    return m


class JointPlay(nn.Module):
    def __init__(self, cks: dict, lags: tuple, shrink: float) -> None:
        super().__init__()
        mk = lambda c: P3.PlayW(ROOT / c["cpc"], ROOT / c["pca"], lags=lags, shrink=shrink, cb=ROOT / c["cb"] if c.get("cb") else None)
        self.Pa, self.Pb, self.Pe = mk(cks["a"]), mk(cks["b"]), mk(cks["e"])
        self.Mb, self.Me = zero_linear(), zero_linear()
        xs = cks.get("x", [])
        self.Px = nn.ModuleList([mk(c) for c in xs])
        self.Mx = nn.ModuleList([zero_linear() for _ in xs])
        self.n = 3 + len(xs)
        self.pc = bool(cks.get("prim_c"))
        nbs = {int(P.cpc.nb) for P in self.Px if P.cpc.nb}
        assert len(nbs) <= 1, ("升の枝の nb が見方ごとに違う", nbs)
        self.nbx = 2 * nbs.pop() if nbs else 0
        self.keep: torch.Tensor | None = None
        self.cpc, self.xc0, self.proj = self.Pa.cpc, False, self.Pa.proj

    def split(self, y: torch.Tensor) -> tuple:
        assert y.shape[1] in (D, 2 * D) or (self.nbx and y.shape[1] == 2 * D + self.nbx), (y.shape, self.nbx)
        return y[:, :D], (y[:, D:2 * D] if y.shape[1] >= 2 * D else None), (y[:, 2 * D:] if y.shape[1] > 2 * D else None)

    def xin(self, P: nn.Module, ya: torch.Tensor, xb: torch.Tensor | None) -> torch.Tensor | None:
        return (torch.cat([ya, xb], 1) if xb is not None else None) if P.cpc.nb else ya

    def ins(self, ya: torch.Tensor, yc: torch.Tensor | None) -> tuple:
        return (yc, ya, ya) if self.pc else (ya, ya, yc)

    def mean_of(self, y: torch.Tensor, v: torch.Tensor, m: torch.Tensor) -> tuple:
        ya, yc, xb = self.split(y)
        xs = [self.xin(P, ya, xb) for P in self.Px]
        return tuple(P.mean_of(x, v, m) if x is not None else None for P, x in zip((self.Pa, self.Pb, self.Pe), self.ins(ya, yc))) + tuple(P.mean_of(x, v, m) if x is not None else None for P, x in zip(self.Px, xs))

    def forward(self, y: torch.Tensor, v: torch.Tensor, st: tuple) -> torch.Tensor:
        ya, yc, xb = self.split(y)
        lin = lambda M, x: M(x.transpose(1, 2)).transpose(1, 2)
        ia, ib, ie = self.ins(ya, yc)
        terms = [self.Pa(ia, v, st[0]) if ia is not None and st[0] is not None else None]
        terms.append(lin(self.Mb, self.Pb(ib, v, st[1])) if ib is not None and st[1] is not None else None)
        terms.append(lin(self.Me, self.Pe(ie, v, st[2])) if ie is not None and st[2] is not None else None)
        xs = [self.xin(P, ya, xb) for P in self.Px]
        terms += [lin(M, P(x, v, st[3 + i])) if x is not None and st[3 + i] is not None else None for i, (P, M, x) in enumerate(zip(self.Px, self.Mx, xs))]
        assert self.keep is None or self.keep.shape[1] == self.n, (self.keep.shape, self.n)
        out = 0.0
        for i, t in enumerate(terms):
            if t is not None:
                out = out + (t if self.keep is None else t * self.keep[:, i, None, None])
        return out

    def trainable(self) -> list:
        return [q for m in [self.Pa.proj, self.Pb.proj, self.Pe.proj, self.Mb, self.Me] + [P.proj for P in self.Px] + list(self.Mx) for q in m.parameters()]

    def heads(self) -> dict:
        h = {"proj": self.Pa.proj.state_dict(), "proj_b": self.Pb.proj.state_dict(), "proj_e": self.Pe.proj.state_dict(), "Mb": self.Mb.state_dict(), "Me": self.Me.state_dict()}
        for i, (P, M) in enumerate(zip(self.Px, self.Mx)):
            h |= {f"proj_x{i}": P.proj.state_dict(), f"Mx{i}": M.state_dict()}
        return h

    def load_heads(self, st: dict) -> None:
        self.Pa.proj.load_state_dict(st["proj"]), self.Pb.proj.load_state_dict(st["proj_b"]), self.Pe.proj.load_state_dict(st["proj_e"])
        self.Mb.load_state_dict(st["Mb"]), self.Me.load_state_dict(st["Me"])
        for i, (P, M) in enumerate(zip(self.Px, self.Mx)):
            P.proj.load_state_dict(st[f"proj_x{i}"]), M.load_state_dict(st[f"Mx{i}"])


def draw_keep(bs: int, p: float, g: torch.Generator, dev: str, n: int = 3) -> torch.Tensor:
    k = (torch.rand(bs, n, generator=g) >= p).float()
    k[k.sum(1) == 0, 0] = 1.0
    return k.to(dev)


def x_view(d: str) -> dict:
    return {"cpc": f"{d}/last.pt", "pca": f"{d}/pca_c64.npy", "cb": f"{d}/codebook_k128.npz"}


def cks_of(st: dict) -> dict:
    j = st["joint"]
    return {"a": {"cpc": st["cpc"], "pca": st["pca"], "cb": st["cb"]}, "b": {"cpc": j["cpc_b"], "pca": j["pca_b"], "cb": j["cb_b"]}, "e": {"cpc": j["cpc_e"], "pca": j["pca_e"], "cb": j["cb_e"]}, "x": list(j.get("x", [])), "prim_c": bool(j.get("prim_c"))}


def unit(Pl: JointPlay, ya: torch.Tensor, yc: torch.Tensor, v: torch.Tensor, m: torch.Tensor) -> None:
    """yc = 入力の 29 行目より後の全て(固定の窓の包絡・升の見方が在れば升と床も)。"""
    with torch.no_grad():
        ys = torch.cat([ya, yc], 1)
        assert ys.shape[1] == 2 * D + Pl.nbx, ("合わせ読みの入力の行の数", ys.shape, Pl.nbx)
        st = Pl.mean_of(ys, v, m)
        k0, Pl.keep = Pl.keep, None
        a = Pl.Pa(yc[:, :D] if Pl.pc else ya, v, st[0])
        assert torch.equal(Pl(ys, v, st), a), "M = 0 で主の組と 1 bit 同じでない"
        assert Pl.pc or torch.equal(Pl(ya, v, st), a), "29 行の入力(描画の項)で組 a と同じでない"
        Pl.keep = k0
    print(f"joint: 単体の確かめ ok(M = 0 で主の組と 1 bit 同じ・29 行の入力は固定の窓の項を除く・項 {Pl.n}・主が固定の窓 {Pl.pc})", flush=True)
