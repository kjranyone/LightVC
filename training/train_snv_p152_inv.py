"""段 P152(paper_snv 主張 7・命題 6b・6c・results/<tag>/prereg.yaml): 録音の経路の除去網。前段の出力(包絡 y の 0〜24 行・固定の窓の包絡 yc の 0〜24 行・周期性・有声)から、きれいな入力の包絡 y・yc の 0〜24 行を推定する因果の網を、版 ch16(鎖だけを掛けた同じ声の発話)→ 元の声の時刻の揃った対で学ぶ。
--cond 1 = 同じ場の登録(同じ声の普通の発話 3 本・同じ部屋)の要約 ĉ で条件づける(命題 6b)・--cond 0 = 条件なしの対照。出力 = 入力 + 差分(差分の層は 0 で始める = 恒等から学ぶ)。高さ・有声・周期性の行は替えない。
    cd training && SNV_FEAT=data/snv_p_feat_v5 uv run --no-sync python train_snv_p152_inv.py --tag <tag> --cond 1 --prereg results/<tag>/prereg.yaml [--steps 20000] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import train_snv_p1 as T

ROOT = T.ROOT
CLEAN = ROOT / "data/snv_p_feat_v5"
CHAIN = ROOT / "data/snv_p_feat_ch16_v5"
D_IN = 25 + 4 + 25 + 1
D_OUT = 50
D_S = 25 * 3 + 25 + 1
DIL = (1, 2, 4, 8, 16, 32)


def frames(y: np.ndarray, yc: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.concatenate([y[:25], y[25:29], yc[:25], v[None]], 0).astype(np.float32)


def sess(xs: list[np.ndarray]) -> np.ndarray:
    a = np.concatenate(xs, 1)
    yc, y, v = a[29:54], a[:25], a[54] > 0.5
    q = np.percentile(yc, (10, 50, 90), axis=1).reshape(-1)
    m = y[:, v].mean(1) if v.any() else np.zeros(25, np.float32)
    return np.concatenate([q, m, [v.mean()]]).astype(np.float32)


def load_pair(kind: str, voice: str, name: str) -> dict:
    out = {}
    for tag, base in (("c", CLEAN), ("x", CHAIN)):
        p = base / kind / voice / f"{name}.npz"
        u = T.load_utt(p)
        out[tag] = frames(u["y"], u["yc"], u["v"]).astype(np.float16)
    n = min(out["c"].shape[1], out["x"].shape[1])
    return {k: v[:, :n] for k, v in out.items()} | {"kind": kind, "name": name}


class Blk(nn.Module):
    def __init__(self, ch: int, d: int, cond: bool) -> None:
        super().__init__()
        self.d = d
        self.conv = nn.Conv1d(ch, 2 * ch, 3, dilation=d)
        self.film = nn.Linear(128, 2 * ch) if cond else None
        self.proj = nn.Conv1d(ch, ch, 1)

    def forward(self, h: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
        z = self.conv(Fn.pad(h, (2 * self.d, 0)))
        if self.film is not None:
            g, b = self.film(s).chunk(2, -1)
            a, q = z.chunk(2, 1)
            z = torch.cat([a * (1 + g[..., None]), q + b[..., None]], 1)
        a, q = z.chunk(2, 1)
        return h + self.proj(torch.tanh(a) * torch.sigmoid(q))


class Inv(nn.Module):
    def __init__(self, cond: bool, ch: int = 128) -> None:
        super().__init__()
        self.cond = cond
        self.inp = nn.Conv1d(D_IN, ch, 1)
        self.cin = nn.Sequential(nn.Linear(D_S, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU()) if cond else None
        self.blocks = nn.ModuleList([Blk(ch, d, cond) for _ in range(2) for d in DIL])
        self.out = nn.Conv1d(ch, D_OUT, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        c = self.cin(s) if self.cin is not None else None
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, c)
        d = self.out(h)
        return torch.cat([x[:, :25] + d[:, :25], x[:, 29:54] + d[:, 25:]], 1)


def apply_inv(net: Inv, y: np.ndarray, yc: np.ndarray, v: np.ndarray, s: np.ndarray, dev: str) -> tuple[np.ndarray, np.ndarray]:
    x = torch.from_numpy(frames(y, yc, v))[None].to(dev)
    with torch.no_grad():
        o = net(x, torch.from_numpy(s)[None].to(dev))[0].float().cpu().numpy()
    y2, yc2 = y.copy(), yc.copy()
    y2[:25], yc2[:25] = o[:25], o[25:]
    return y2, yc2


def load_net(path: Path, dev: str) -> Inv:
    ck = torch.load(path, map_location=dev)
    net = Inv(bool(ck["cond"])).to(dev)
    net.load_state_dict(ck["net"])
    return net.eval()


def causal_check(net: Inv) -> float:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, D_IN, 400, generator=g, dtype=torch.float64)
    s = torch.randn(1, D_S, generator=g, dtype=torch.float64)
    m = Inv(net.cond).double()
    m.load_state_dict({k: v.double() for k, v in net.state_dict().items()})
    for p in m.out.parameters():
        nn.init.normal_(p, std=0.1)
    x2 = x.clone()
    x2[..., 200:] = torch.randn(1, D_IN, 200, generator=g, dtype=torch.float64)
    with torch.no_grad():
        a, b = m(x, s), m(x2, s)
    moved = float((a[..., 200:] - b[..., 200:]).abs().max())
    assert moved > 1e-3, "未来の編集が出力を動かさない(INCONCLUSIVE)"
    return float((a[..., :200] - b[..., :200]).abs().max())


class Data:
    def __init__(self, voices: list[str], seed: int, p_clean: float, kinds: tuple = ("e1", "e1nv")) -> None:
        self.rng = random.Random(seed)
        self.p_clean = p_clean
        jobs = [(k, v, p.stem) for v in voices for k in kinds for p in sorted((CLEAN / k / v).glob("*.npz"))]
        with ThreadPoolExecutor(16) as ex:
            us = list(ex.map(lambda j: load_pair(*j), jobs))
        self.by: dict = {}
        for (k, v, _), u in zip(jobs, us):
            self.by.setdefault(v, []).append(u)
        self.voices = sorted(self.by)
        self.enr: dict = {}
        for v in self.voices:
            e1 = [u for u in self.by[v] if u["kind"] == "e1"]
            trip = [self.rng.sample(range(len(e1)), 3) for _ in range(8)]
            self.enr[v] = [({e1[i]["name"] for i in t}, {q: sess([e1[i][q].astype(np.float32) for i in t]) for q in ("c", "x")}) for t in trip]

    def sample(self, bs: int, crop: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        X, Y, S, M = [], [], [], []
        for _ in range(bs):
            v = self.rng.choice(self.voices)
            u = self.rng.choice(self.by[v])
            ok = [e for e in self.enr[v] if u["name"] not in e[0] or u["kind"] != "e1"]
            names, st = self.rng.choice(ok or self.enr[v])
            q = "c" if self.rng.random() < self.p_clean else "x"
            n = u["c"].shape[1]
            s0 = self.rng.randint(0, max(0, n - crop))
            L = min(crop, n - s0)
            x, y, m = np.zeros((D_IN, crop), np.float32), np.zeros((D_OUT, crop), np.float32), np.zeros(crop, np.float32)
            x[:, :L] = u[q][:, s0:s0 + L]
            c = u["c"][:, s0:s0 + L].astype(np.float32)
            y[:25, :L], y[25:, :L] = c[:25], c[29:54]
            m[:L] = 1.0
            X.append(x), Y.append(y), S.append(st[q]), M.append(m)
        t = lambda z: torch.from_numpy(np.stack(z))
        return t(X), t(Y), t(S), t(M)

    def full(self) -> list[tuple]:
        out = []
        for v in self.voices:
            names, st = self.enr[v][0]
            for u in self.by[v]:
                if u["kind"] == "e1" and u["name"] in names:
                    continue
                out.append((u, st))
        return out


def l1(o: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    w = m[:, None]
    return ((o - y).abs() * w).sum() / (w.sum() * D_OUT).clamp(min=1.0)


@torch.no_grad()
def evaluate(net: Inv, data: Data, dev: str) -> dict:
    net.eval()
    tot = {"inv_x": [0.0, 0.0], "id_x": [0.0, 0.0], "inv_c": [0.0, 0.0]}
    for u, st in data.full():
        c = u["c"].astype(np.float32)
        tgt = torch.from_numpy(np.concatenate([c[:25], c[29:54]], 0))[None].to(dev)
        for q, key in (("x", "inv_x"), ("c", "inv_c")):
            x = torch.from_numpy(u[q].astype(np.float32))[None].to(dev)
            o = net(x, torch.from_numpy(st[q])[None].to(dev))
            tot[key][0] += float((o - tgt).abs().sum())
            tot[key][1] += tgt.numel()
            if q == "x":
                tot["id_x"][0] += float((torch.cat([x[:, :25], x[:, 29:54]], 1) - tgt).abs().sum())
                tot["id_x"][1] += tgt.numel()
    net.train()
    return {k: round(a / max(b, 1.0), 5) for k, (a, b) in tot.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cond", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--p_clean", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prereg", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    assert str(T.FEAT).endswith("data/snv_p_feat_v5") and T.ENVC, "SNV_FEAT=data/snv_p_feat_v5 と SNV_ENVC=1 で読む(回路の学習の特徴と同じ前段)"
    out = ROOT / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    if not a.smoke:
        assert a.prereg and (ROOT / a.prereg).exists(), "事前登録が無い"
    print("prereg", ROOT / a.prereg if a.prereg else "(smoke)", "cond", a.cond, "steps", a.steps, flush=True)
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    voices = sorted(p.name for p in (CLEAN / "e1").iterdir() if p.is_dir() and (CHAIN / "e1" / p.name).exists())
    tr, va = T.split(voices)
    if a.smoke:
        tr, va, a.steps = tr[:12], va[:3], min(a.steps, 60)
    t0 = time.time()
    kinds = ("e1",) if a.smoke else ("e1", "e1nv")
    dtr, dva = Data(tr, a.seed, a.p_clean, kinds), Data(va, 12345, 0.0, kinds)
    print("voices", len(dtr.voices), len(dva.voices), "load", round(time.time() - t0), "s", flush=True)
    net = Inv(bool(a.cond)).to(dev)
    print("causal: 未来の編集で過去が動いた最大", causal_check(net.cpu()), flush=True)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    log = []
    for step in range(1, a.steps + 1):
        x, y, s, m = (z.to(dev) for z in dtr.sample(a.bs, a.crop))
        loss = l1(net(x, s), y, m)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if step % 2000 == 0 or step == a.steps:
            rec = {"step": step, "loss": round(float(loss), 5)} | evaluate(net, dva, dev)
            log.append(rec)
            print(json.dumps(rec), flush=True)
            torch.save({"net": net.state_dict(), "cond": a.cond, "step": step, "args": vars(a), "log": log}, out / "last.pt")
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print("done", round(time.time() - t0), "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
