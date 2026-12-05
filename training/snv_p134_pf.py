"""段 P134 step h(results/snv_p134_pf/prereg.yaml): 変換網の出力の包絡 0〜24 行を自然の包絡の分布に整える因果の後段。敵対的な学習(判定器は最初から学ぶ)+ 対の L1。先読み 0。
    cd training && uv run --no-sync python snv_p134_pf.py --tag snv_p134_pf --prereg results/snv_p134_pf/prereg.yaml
推論: SNV_YPF=<重み> で snv_p1_eval.Ens.convert が平均した出力に apply を掛ける。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F_
from torch.nn.utils import weight_norm

import train_snv_p1 as T

ROOT = Path(__file__).resolve().parent.parent
YK, YT = ROOT / "data/snv_p128_y", ROOT / "data/snv_p122_feat"
NE, NY = 25, 29
DIL = (1, 2, 4, 8, 16, 1)
CROP = 256


class Block(torch.nn.Module):
    def __init__(self, ch: int, d: int) -> None:
        super().__init__()
        self.d = d
        self.c1 = weight_norm(torch.nn.Conv1d(ch, ch, 3, dilation=d))
        self.c2 = weight_norm(torch.nn.Conv1d(ch, ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(F_.pad(F_.gelu(x), (2 * self.d, 0)))
        return x + self.c2(F_.gelu(h))


class PF(torch.nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor, ch: int = 128) -> None:
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())
        self.inp = weight_norm(torch.nn.Conv1d(NY, ch, 3))
        self.blocks = torch.nn.ModuleList([Block(ch, d) for d in DIL])
        self.out = torch.nn.Conv1d(ch, NE, 1)
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()

    def norm(self, e: torch.Tensor) -> torch.Tensor:
        return (e - self.mean[None, :, None]) / self.std[None, :, None]

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.norm(y[:, :NE]), y[:, NE:NY]], 1)
        h = self.inp(F_.pad(x, (2, 0)))
        for b in self.blocks:
            h = b(h)
        return torch.cat([y[:, :NE] + self.out(F_.gelu(h)) * self.std[None, :, None], y[:, NE:]], 1)


class D2(torch.nn.Module):
    def __init__(self, pool: int) -> None:
        super().__init__()
        self.pool = pool
        ch = (32, 64, 128, 128)
        cs, c0 = [], 1
        for i, c in enumerate(ch):
            cs.append(weight_norm(torch.nn.Conv2d(c0, c, (3, 5), stride=(1 if i == 0 else 2, 2), padding=(1, 2))))
            c0 = c
        self.cs = torch.nn.ModuleList(cs)
        self.head = weight_norm(torch.nn.Conv2d(c0, 1, (3, 3), padding=(1, 1)))

    def forward(self, e: torch.Tensor) -> tuple[torch.Tensor, list]:
        x = e[:, None]
        if self.pool > 1:
            x = F_.avg_pool2d(x, (1, self.pool))
        fs = []
        for c in self.cs:
            x = F_.leaky_relu(c(x), 0.2)
            fs.append(x)
        return self.head(x), fs


def pairs(voices: list[str]) -> list[tuple[Path, Path]]:
    out = []
    for sub in ("e1", "e1nv"):
        for v in voices:
            for p in sorted((YK / sub / v).glob("*.npz")):
                q = YT / sub / v / p.name
                if q.exists():
                    out.append((p, q))
    return out


def load(p: Path, q: Path) -> tuple[np.ndarray, np.ndarray]:
    yk = np.load(p)["y"][:NY].astype(np.float32)
    d = np.load(q)
    yt = T.to_y(d["env"], d["per"], d["f0"].astype(np.float32))[:NE]
    n = min(yk.shape[1], yt.shape[1])
    return yk[:, :n], yt[:, :n]


class Crops(torch.utils.data.Dataset):
    def __init__(self, ps: list, n: int, seed: int) -> None:
        self.ps, self.n, self.seed = ps, n, seed

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        g = np.random.default_rng((self.seed, i))
        while True:
            yk, yt = load(*self.ps[int(g.integers(len(self.ps)))])
            if yk.shape[1] >= CROP:
                break
        s = int(g.integers(0, yk.shape[1] - CROP + 1))
        return {"yk": torch.from_numpy(yk[:, s:s + CROP].copy()), "yt": torch.from_numpy(yt[:, s:s + CROP].copy())}


_PF: dict = {}


@torch.no_grad()
def apply(yo: torch.Tensor, ck: str) -> torch.Tensor:
    if ck not in _PF:
        st = torch.load(ROOT / ck, map_location="cpu", weights_only=False)
        M = PF(st["mean"], st["std"], st["cfg"]["ch"]).eval()
        M.load_state_dict(st["G"])
        _PF[ck] = M
    M = _PF[ck].to(yo.device)
    return M(yo[:, :NY].float()).to(yo.dtype)


def unit(mean: torch.Tensor, std: torch.Tensor, ps: list) -> None:
    torch.manual_seed(0)
    M = PF(mean, std).eval()
    with torch.no_grad():
        M.out.weight.normal_(0, 0.05)
        a = torch.from_numpy(load(*ps[0])[0])[None]
        b = torch.from_numpy(load(*ps[1])[0])[None]
        n = min(a.shape[-1], b.shape[-1])
        t0 = n // 2
        a2 = torch.cat([a[..., :t0], b[..., t0:n]], -1)
        o1, o2 = M(a[..., :n]), M(a2)
    assert torch.equal(o1[..., :t0], o2[..., :t0]), "未来不変性: 前半の出力が変わった"
    assert float((o1[..., t0:] - o2[..., t0:]).abs().max()) > 1e-3, "未来不変性: 差し替えが出力を動かしていない(INCONCLUSIVE)"
    M0 = PF(mean, std).eval()
    with torch.no_grad():
        assert torch.equal(M0(a[..., :n]), a[..., :n]), "初期値は恒等"
    print("unit ok: 未来不変性(CPU・本物の特徴・先読み 0)・初期値は恒等・受容野", 3 + 2 * sum(DIL) * 1, "frames", flush=True)


def amounts(e: np.ndarray, act: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    lp = sosfiltfilt(butter(2, 8.0 / 100.0, output="sos"), e.astype(np.float64), axis=1)
    sl, fa = lp - e[:, act].mean(1, keepdims=True), e - lp
    g = lambda x, a, b: float((x[a:b][:, act] ** 2).mean())
    return np.array([g(sl, 1, 7), g(fa, 1, 7), g(sl, 7, 13), g(fa, 7, 13), g(sl, 13, 25), g(fa, 13, 25)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prereg", default="results/snv_p134_pf/prereg.yaml")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w_rec", type=float, default=5.0)
    ap.add_argument("--w_fm", type=float, default=2.0)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = ROOT / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    if not a.smoke and not (ROOT / a.prereg).exists():
        print(f"{a.prereg} が無い: 起動しない", flush=True)
        return 1
    print("prereg", ROOT / a.prereg, "paper current/paper_snv.md", flush=True)
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    tr_v, va_v = T.split(voices)
    tr, va = pairs(tr_v), pairs(va_v)
    g = np.random.default_rng(0)
    st = np.concatenate([load(*tr[int(i)])[1] for i in g.integers(0, len(tr), 300)], 1)
    mean, std = torch.from_numpy(st.mean(1)), torch.from_numpy(st.std(1) + 1e-3)
    unit(mean, std, tr)
    print("pairs train", len(tr), "val", len(va), "voices", len(tr_v), len(va_v), flush=True)
    dev = a.device
    torch.manual_seed(a.seed)
    G = PF(mean, std, a.ch).to(dev)
    Ds = torch.nn.ModuleList([D2(p) for p in (1, 2, 4)]).to(dev)
    print("params G", sum(p.numel() for p in G.parameters()), "D", sum(p.numel() for p in Ds.parameters()), flush=True)
    steps = 200 if a.smoke else a.steps
    og = torch.optim.Adam(G.parameters(), a.lr, betas=(0.5, 0.9))
    od = torch.optim.Adam(Ds.parameters(), a.lr, betas=(0.5, 0.9))
    sg = torch.optim.lr_scheduler.LambdaLR(og, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)) * 0.9 + 0.1)
    sd = torch.optim.lr_scheduler.LambdaLR(od, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)) * 0.9 + 0.1)
    dl = torch.utils.data.DataLoader(Crops(tr, steps * a.bs, a.seed), batch_size=a.bs, num_workers=a.workers, worker_init_fn=lambda i: torch.set_num_threads(1), drop_last=True)
    vsel = [va[i] for i in range(0, len(va), max(1, len(va) // 120))]

    @torch.no_grad()
    def evaluate() -> dict:
        G.eval()
        ak, ap_, at, l1k, l1p = np.zeros(6), np.zeros(6), np.zeros(6), [], []
        for p, q in vsel:
            yk, yt = load(p, q)
            yp = G(torch.from_numpy(yk)[None].to(dev))[0, :NE].cpu().numpy()
            act = yt[0] > yt[0].max() - 4.0
            if act.sum() < 20:
                continue
            ak += amounts(yk[:NE], act)
            ap_ += amounts(yp, act)
            at += amounts(yt, act)
            sdv = std.numpy()[:, None]
            l1k.append(float(np.abs((yk[:NE] - yt) / sdv)[:, act].mean()))
            l1p.append(float(np.abs((yp - yt) / sdv)[:, act].mean()))
        G.train()
        names = ("lo_slow", "lo_fast", "mid_slow", "mid_fast", "hi_slow", "hi_fast")
        return {"l1_K": round(float(np.mean(l1k)), 4), "l1_PF": round(float(np.mean(l1p)), 4), "amount_K": {n: round(float(np.sqrt(x / y)), 3) for n, x, y in zip(names, ak, at)}, "amount_PF": {n: round(float(np.sqrt(x / y)), 3) for n, x, y in zip(names, ap_, at)}}

    log, t0 = [], time.time()
    for step, b in enumerate(dl, 1):
        yk, yt = b["yk"].to(dev), b["yt"].to(dev)
        yp = G(yk)
        real, fake = G.norm(yt), G.norm(yp[:, :NE])
        ld = sum(((D(real)[0] - 1) ** 2).mean() + (D(fake.detach())[0] ** 2).mean() for D in Ds)
        od.zero_grad(set_to_none=True)
        ld.backward()
        od.step()
        adv, fm = 0.0, 0.0
        for D in Ds:
            pf_, ff = D(fake)
            with torch.no_grad():
                _, fr = D(real)
            adv = adv + ((pf_ - 1) ** 2).mean()
            fm = fm + sum((x - y).abs().mean() for x, y in zip(ff, fr)) / len(ff)
        rec = (fake - real).abs().mean()
        lg = adv + a.w_fm * fm + a.w_rec * rec
        og.zero_grad(set_to_none=True)
        lg.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(G.parameters(), 100.0))
        og.step()
        sg.step()
        sd.step()
        if step % 200 == 0:
            print(f"step {step} d {float(ld):.4f} adv {float(adv):.4f} fm {float(fm):.4f} rec {float(rec):.4f} gn {gn:.2f} {(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % 5000 == 0 or step == steps:
            e = evaluate() | {"step": step}
            log.append(e)
            print("eval", json.dumps(e), flush=True)
            torch.save({"G": G.state_dict(), "D": Ds.state_dict(), "mean": mean, "std": std, "cfg": {"ch": a.ch, "dil": list(DIL), "w_rec": a.w_rec, "w_fm": a.w_fm, "steps": steps, "seed": a.seed}}, out / "last.pt")
            (out / "train_log.json").write_text(json.dumps(log, indent=1))
        if step >= steps:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
