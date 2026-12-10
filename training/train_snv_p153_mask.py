"""段 P153(current/paper_snv.md 主張 7 の 6d・§6.3 段 P153・results/snv_p153/prereg.yaml): 録音の経路の升の選びの推定器。
入力の波形に 2048 点の左寄せの窓(ホップ 240・先読み 0)の升ごとの重み m(t, f) ∈ [0, 1] を掛ける因果の網(train_snv_mask の MaskNet と同じ形)を、同じ場の登録の要約 ĉ で条件づけて学ぶ。
当てる先 = 鎖 v2 のうち識別できる成分だけを外した音 S(床の雑音・電源の唸り・機器の雑音・遅い残響を外す。息の雑音・早い反射・マイクの色・音量は S に残す)と残り N = X − S の理想の比の重み |S|² / (|S|² + |N|²)。損失は train_snv_mask.loss_fn(乱れた音のパワーの 0.3 乗の重みの L1 + 帯の誤差 λ)。
場 = 声 × 部屋の版 k(snv_d5_chain.room(<声>, k)・k = 100〜115)。鎖は切り出し(800 フレーム)とその前の 0.75 秒(残響の尾の長さ 1.5 × rt60 ≤ 0.6 秒を覆う)にだけ掛ける(発話の頭では前が無い)。ĉ = 同じ場の登録(同じ声の普通の発話 t00〜t02 に同じ部屋の鎖を掛けた物)の Front の特徴の 10・50 百分位(2 × D_IN 次元・場ごとに先に計算して保存)。
きれいな場(p_clean)= 鎖なしの音・きれいな登録(恒等を教える)。入力側だけ・当てる先は同じ発話の鎖の成分から(合成の鎖・本物の録音を使わない)。
    cd training && uv run --no-sync python train_snv_p153_mask.py --tag snv_p153_c --cond 1 --prereg results/snv_p153/prereg.yaml [--steps 20000] [--bs 16] [--smoke]
    cd training && uv run --no-sync python train_snv_p153_mask.py --sess_only   (場の要約だけを作る)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.fft as SF
import torch
import torch.nn as nn

import snv_d5_chain as CH
import snv_p0_front as P
import train_snv_mask as MK
import train_snv_p1 as T
import train_snv_sep as SEP

ROOT = Path(__file__).resolve().parent.parent
H, NB, SR = SEP.H, MK.NB, P.SR
KS = tuple(range(100, 116))
K_VAL = 100
ENR = ("t00", "t01", "t02")
NC = 2 * SEP.D_IN
SESS = ROOT / "results/snv_p153/sess.npz"
E1, E1NV = ROOT / "data/snv_e1", ROOT / "data/snv_e1nv"
PRE = int(0.75 * SR)


def conv(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(y)
    L = SF.next_fast_len(n + len(h), real=True)
    return SF.irfft(SF.rfft(y, L) * SF.rfft(h, L), L)[:n]


def chain_split(x: np.ndarray, r: dict, g: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = x.astype(np.float64)
    n = len(y)
    rms = np.sqrt((y ** 2).mean()) + 1e-12
    if r.get("asp_db") is not None:
        y = CH.aspirate(y, r, g)
    he = CH.early(r)
    if he is not None:
        z = conv(y, he)
        y = z * (rms / (np.sqrt((z ** 2).mean()) + 1e-12))
    s = y.copy()
    if r["rt60"] > 0:
        z = conv(y, CH.rir(r))
        k = rms / (np.sqrt((z ** 2).mean()) + 1e-12)
        y, s = z * k, s * k
    if r["floor_db"] is not None:
        y = y + CH.colored(n, r["beta"], g) * rms * 10 ** (r["floor_db"] / 20)
    if r["hum_db"] is not None:
        tt = np.arange(n) / SR
        ph = g.uniform(0, 2 * np.pi, 3)
        hm = sum(a * np.sin(2 * np.pi * r["hum_hz"] * (i + 1) * tt + p) for i, (a, p) in enumerate(zip(r["hum_h"], ph)))
        y = y + hm / (np.sqrt((hm ** 2).mean()) + 1e-12) * rms * 10 ** (r["hum_db"] / 20)
    y, s = CH.color(y, r), CH.color(s, r)
    if r["hiss_db"] is not None:
        y = y + g.standard_normal(n) * rms * 10 ** (r["hiss_db"] / 20)
    gg = 10 ** (r["gain_db"] / 20)
    return np.clip(y * gg, -1.0, 1.0).astype(np.float32), np.clip(s * gg, -1.0, 1.0).astype(np.float32)


def read(p: Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(p), dtype="float32")
    assert sr == SR, (p, sr)
    return x


def fast_pad(x: np.ndarray, n_min: int = 0) -> np.ndarray:
    L = SF.next_fast_len(max(len(x), n_min), real=True)
    return np.concatenate([x, np.zeros(L - len(x), np.float32)])


_FRONT: list = []


def front_np(x: np.ndarray) -> np.ndarray:
    if not _FRONT:
        _FRONT.append(SEP.Front().eval())
    with torch.no_grad():
        return _FRONT[0](torch.from_numpy(np.asarray(x, np.float32))[None])[0].numpy()


def sess_stats(feats: list[np.ndarray]) -> np.ndarray:
    a = np.concatenate(feats, 1)
    return np.concatenate([np.percentile(a, 10, axis=1), np.percentile(a, 50, axis=1)]).astype(np.float32)


def sess_job(job: tuple) -> tuple[str, np.ndarray]:
    torch.set_num_threads(1)
    v, k = job
    fs = []
    for n in ENR:
        x = read(E1 / v / f"{n}.wav")
        if k >= 0:
            x = chain_split(fast_pad(x), CH.room(v, k), np.random.default_rng(CH.seed_of(f"p153enr|{v}|{k}|{n}")))[0][: len(x)]
        fs.append(front_np(x[: (len(x) // H) * H]))
    return f"{v}|{k}", sess_stats(fs)


def build_sess(voices: list[str], workers: int) -> dict:
    jobs = [(v, k) for v in voices for k in (-1,) + KS]
    out = {}
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, (key, c) in enumerate(ex.map(sess_job, jobs, chunksize=8)):
            out[key] = c
            if (i + 1) % 2000 == 0:
                print("sess", i + 1, "/", len(jobs), round(time.time() - t0), "s", flush=True)
    SESS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SESS, keys=np.array(list(out)), c=np.stack(list(out.values())))
    return out


def load_sess() -> dict:
    d = np.load(SESS)
    return dict(zip(d["keys"].tolist(), d["c"]))


def utt_list(v: str) -> list[Path]:
    return sorted((E1 / v).glob("t*.wav")) + sorted((E1NV / v).glob("*.wav"))


class Sess(torch.utils.data.Dataset):
    def __init__(self, voices: list[str], sess: dict, seed: int, n: int, crop: int, p_clean: float, fixed: list | None = None) -> None:
        self.voices, self.sess, self.seed, self.n, self.crop, self.p_clean, self.fixed = voices, sess, seed, n, crop, p_clean, fixed
        self.utts = {v: utt_list(v) for v in voices}

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        g = np.random.default_rng((self.seed, i))
        if self.fixed is not None:
            v, wi, k = self.fixed[i]
        else:
            v = self.voices[int(g.integers(len(self.voices)))]
            wi = int(g.integers(len(self.utts[v])))
            k = -1 if g.random() < self.p_clean else KS[int(g.integers(len(KS)))]
        x = read(self.utts[v][wi])
        Tn = max(len(x) // H, 1)
        st = int(g.integers(0, max(0, Tn - self.crop) + 1)) if self.fixed is None else 0
        a = max(0, st * H - PRE)
        seg = x[a:(st + self.crop) * H]
        xf = fast_pad(seg, (st + self.crop) * H - a)
        if k >= 0:
            X, S = chain_split(xf, CH.room(v, k), g)
        else:
            X = S = xf.astype(np.float32)
        sl = slice(st * H - a, st * H - a + self.crop * H)
        X, S = X[sl], S[sl]
        return {"x": torch.from_numpy(X.copy()), "s": torch.from_numpy(S.copy()), "n": torch.from_numpy((X - S).astype(np.float32)), "c": torch.from_numpy(self.sess[f"{v}|{k}"]), "k": torch.tensor(k)}


class CMask(nn.Module):
    def __init__(self, ch: int = 256, cond: bool = True, dil: tuple = SEP.DIL) -> None:
        super().__init__()
        self.m = MK.MaskNet(ch, MK.B0, NB, dil)
        self.use_cond = cond
        if cond:
            self.rel = nn.Conv1d(SEP.D_IN, ch, 1)
            self.proj = nn.Sequential(nn.Linear(NC, ch), nn.GELU(), nn.Linear(ch, ch))
            with torch.no_grad():
                self.rel.weight.zero_()
                self.rel.bias.zero_()
                self.proj[2].weight.zero_()
                self.proj[2].bias.zero_()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        f = self.m.front(x)
        h = self.m.inp(f)
        if self.use_cond:
            h = h + self.rel(f - c[:, : SEP.D_IN, None]) + self.proj(c)[:, :, None]
        for b in self.m.blocks:
            h = b(h)
        return self.m.head(self.m.ln(h.transpose(1, 2)).transpose(1, 2))


def load_net(path: Path, dev: str) -> CMask:
    st = torch.load(path, map_location="cpu", weights_only=False)
    M = CMask(st["cfg"]["ch"], bool(st["cfg"]["cond"]), tuple(st["cfg"]["dil"])).to(dev).eval()
    M.load_state_dict(st["M"])
    return M


def stft_l(x: torch.Tensor) -> torch.Tensor:
    Tn = x.shape[-1] // H
    fr = torch.nn.functional.pad(x, (SEP.NFFT - H, 0)).unfold(-1, SEP.NFFT, H)[..., :Tn, :]
    return torch.fft.rfft(fr * torch.hann_window(SEP.NFFT, periodic=False, dtype=x.dtype, device=x.device), n=SEP.NFFT)


def istft_l(X: torch.Tensor, n: int) -> torch.Tensor:
    Tn = X.shape[-2]
    w = torch.hann_window(SEP.NFFT, periodic=False, dtype=torch.float64, device=X.device)
    fr = torch.fft.irfft(X, n=SEP.NFFT).double() * w
    L = (Tn - 1) * H + SEP.NFFT
    y = torch.zeros(L, dtype=torch.float64, device=X.device)
    den = torch.zeros(L, dtype=torch.float64, device=X.device)
    idx = (torch.arange(Tn, device=X.device)[:, None] * H + torch.arange(SEP.NFFT, device=X.device)[None]).reshape(-1)
    y.index_add_(0, idx, fr.reshape(-1))
    den.index_add_(0, idx, (w * w).repeat(Tn))
    y = y / den.clamp_min(1e-6)
    return y[SEP.NFFT - H: SEP.NFFT - H + n]


EXT = SEP.NFFT // H + 1


@torch.no_grad()
def apply_mask(x: np.ndarray, m: torch.Tensor) -> np.ndarray:
    Tn = len(x) // H
    xt = torch.from_numpy(np.concatenate([np.asarray(x[: Tn * H], np.float64), np.zeros(EXT * H)]))
    m = m[:Tn].double()
    m = torch.cat([m, m[-1:].expand(EXT, -1)], 0)
    y = istft_l(stft_l(xt) * m, Tn * H).numpy()
    return np.concatenate([y, np.asarray(x[Tn * H:], np.float64)]).astype(np.float32)


@torch.no_grad()
def predict(M: CMask, x: np.ndarray, c: np.ndarray, dev: str) -> torch.Tensor:
    Tn = len(x) // H
    z = M(torch.from_numpy(np.asarray(x[: Tn * H], np.float32))[None].to(dev), torch.from_numpy(c)[None].to(dev))[0]
    return torch.sigmoid(z.double()).transpose(0, 1).cpu().sqrt()


def unit_tests() -> None:
    v = "ef000"
    x = read(E1 / v / "t00.wav")[: 48000 * 3]
    r = CH.room(v, 7) | {"rt60": 0.3, "floor_db": -30.0, "hum_db": -40.0, "hiss_db": -50.0, "asp_db": -15.0, "refl": [[1.0, -6.0, 1.0]]}
    a = CH.apply(x, r, np.random.default_rng(5))
    b, s = chain_split(x, r, np.random.default_rng(5))
    assert float(np.abs(a - b).max()) < 1e-5, ("鎖の分割が snv_d5_chain.apply と違う", float(np.abs(a - b).max()))
    r0 = r | {"floor_db": None, "hum_db": None, "hiss_db": None, "rt60": 0.0}
    b0, s0 = chain_split(x, r0, np.random.default_rng(5))
    assert float(np.abs(b0 - s0).max()) == 0.0, "外す成分が無い場で S ≠ X"
    rr = r | {"floor_db": None, "hum_db": None, "hiss_db": None}
    br, sr = chain_split(x, rr, np.random.default_rng(5))
    assert float(np.abs(br - sr).max()) > 1e-3 and float(np.corrcoef(br, sr)[0, 1]) > 0.5, "残響の分け方"
    Tx = len(x) // H
    y = apply_mask(x, torch.ones(Tx, NB, dtype=torch.float64))
    assert float(np.abs(y - x).max()) < 1e-6, ("左寄せの STFT の往復が恒等でない", float(np.abs(y - x).max()))
    for cond in (True, False):
        M = CMask(32, cond).double().eval()
        if cond:
            with torch.no_grad():
                for p in (M.rel.weight, M.proj[2].weight):
                    p.normal_(0, 0.05)
        c = torch.randn(1, NC, dtype=torch.float64)
        z = torch.randn(1, 600 * H, dtype=torch.float64) * 0.1
        z2 = z.clone()
        z2[:, 301 * H:] = torch.randn(1, z.shape[1] - 301 * H, dtype=torch.float64)
        with torch.no_grad():
            o, o2 = M(z, c), M(z2, c)
        assert float((o[..., :301] - o2[..., :301]).abs().max()) < 1e-9, ("推定器に先読みがある", cond)
        assert float((o[..., 301:] - o2[..., 301:]).abs().max()) > 1e-6, ("未来の書き換えで後ろが動かない(検査が無効)", cond)
    print("unit tests ok(鎖の分割 = snv_d5_chain.apply・往復が恒等・先読み 0 を CPU の倍精度で・条件あり / なし)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--cond", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ch", type=int, default=256)
    ap.add_argument("--band", type=float, default=0.2)
    ap.add_argument("--p_clean", type=float, default=0.1)
    ap.add_argument("--crop", type=int, default=SEP.CROP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sess_only", action="store_true")
    ap.add_argument("--prereg", default="results/snv_p153/prereg.yaml")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    voices = sorted(p.name for p in E1.iterdir() if p.is_dir())
    tr, va = T.split(voices)
    unit_tests()
    if a.sess_only or not SESS.exists():
        build_sess(tr + va, 16)
        print("sess", SESS, flush=True)
        if a.sess_only:
            return 0
    if not a.smoke and not (ROOT / a.prereg).exists():
        print(f"{a.prereg} が無い: 起動しない", flush=True)
        return 1
    print("prereg", ROOT / a.prereg, "paper current/paper_snv.md", flush=True)
    sess = load_sess()
    out = ROOT / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = a.device
    M = CMask(a.ch, bool(a.cond)).to(dev)
    print("voices train", len(tr), "val", len(va), "params", sum(p.numel() for p in M.parameters()), "cond", a.cond, "受容野", 1 + 2 * sum(SEP.DIL), "frames", flush=True)
    steps = 200 if a.smoke else a.steps
    opt = torch.optim.AdamW(M.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    dl = torch.utils.data.DataLoader(Sess(tr, sess, a.seed, steps * a.bs, a.crop, a.p_clean), batch_size=a.bs, num_workers=a.workers, worker_init_fn=lambda i: torch.set_num_threads(1),
                                     persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None, drop_last=True)
    vg = np.random.default_rng(1234)
    vfix = []
    for v in va:
        us = utt_list(v)
        for wi in vg.choice(len(us), 3 if a.smoke else 6, replace=False):
            vfix.append((v, int(wi), K_VAL))
            vfix.append((v, int(wi), -1))
    vbatches = list(torch.utils.data.DataLoader(Sess(va, sess, 999, len(vfix), a.crop, 0.0, vfix), batch_size=8, num_workers=4))

    @torch.no_grad()
    def evaluate() -> dict:
        M.eval()
        rows: dict = {}
        for vb in vbatches:
            b = {kk: q.to(dev) for kk, q in vb.items()}
            m = torch.sigmoid(M(b["x"], b["c"])).transpose(1, 2)
            ps, pn, px = MK.power(b["s"]), MK.power(b["n"]), MK.power(b["x"])
            irm = ps / (ps + pn + 1e-10)
            w = (px + 1e-10) ** 0.3
            for i in range(b["x"].shape[0]):
                key = "clean" if int(b["k"][i]) < 0 else "chain"
                r = rows.setdefault(key, {"l1w": [], "l1w_id": [], "lb": [], "noise_kept": [], "voice_kept": [], "mask_mean": []})
                r["l1w"].append(float((w[i] * (m[i] - irm[i]).abs()).sum() / w[i].sum()))
                r["l1w_id"].append(float((w[i] * (1.0 - irm[i]).abs()).sum() / w[i].sum()))
                r["lb"].append(float(MK.band_err(m[i], irm[i], px[i]).mean()))
                r["noise_kept"].append(float((m[i] * pn[i]).sum() / (pn[i].sum() + 1e-10)))
                r["voice_kept"].append(float((m[i] * ps[i]).sum() / (ps[i].sum() + 1e-10)))
                r["mask_mean"].append(float(m[i].mean()))
        M.train()
        return {c: {kk: round(float(np.mean(x)), 4) for kk, x in r.items()} for c, r in rows.items()}

    hist, t0, it = [], time.time(), iter(dl)
    M.train()
    for step in range(1, steps + 1):
        b = {k: q.to(dev, non_blocking=True) for k, q in next(it).items()}
        loss, parts = MK.loss_fn(M(b["x"], b["c"]), b, a.band)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0))
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            print(json.dumps({"step": step, "loss": round(float(loss), 4)} | {k: round(v, 4) for k, v in parts.items()} | {"gn": round(gn, 2), "s_per_step": round((time.time() - t0) / step, 3)}), flush=True)
        if step % 2000 == 0 or step == steps:
            ev = evaluate()
            hist.append({"step": step, "val": ev})
            print("val", step, json.dumps(ev), flush=True)
            st = {"M": M.state_dict(), "cfg": {"ch": a.ch, "cond": a.cond, "dil": list(SEP.DIL), "crop": a.crop, "nfft": SEP.NFFT, "hop": H, "band": a.band, "p_clean": a.p_clean, "ks": list(KS), "enr": list(ENR), "nc": NC},
                  "step": step, "tag": a.tag, "prereg": a.prereg}
            torch.save(st, out / "last.pt.tmp")
            (out / "last.pt.tmp").replace(out / "last.pt")
            (out / "train_log.json").write_text(json.dumps(hist))
    print("done", steps, f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
