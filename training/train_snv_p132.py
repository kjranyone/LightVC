"""段 P132 step d(results/snv_p132_t/prereg.yaml・paper_snv §9 O45): 学習する因果の高さと有声の追跡器。
門と同じ形の因果の網(train_snv_mask.MaskNet)が、乱した入力から、澄んだ音の教師の読み(data/snv_p122_feat = harvest)の有声と高さの級を当てる。先読み 0。
    cd training && uv run --no-sync python train_snv_p132.py --tag snv_p132_t --prereg results/snv_p132_t/prereg.yaml
    cd training && uv run --no-sync python train_snv_p132.py --tag snv_p132_t --eval_only results/snv_p132_t/last.pt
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

import snv_f0v4 as V4
import snv_p0_front as P
import train_snv_mask as MK
import train_snv_sep as SEP

ROOT = MK.ROOT
H, SR = SEP.H, SEP.SR
TEACH = ROOT / "data/snv_p122_feat"
FMIN, BPO, NBIN = 50.0, 60, 300
V_ROW = 0
SIGMA = 1.25
NV = ("cry_0", "laugh_0", "mixed_0", "moan_0", "pant_0", "scream_0", "sigh_0")


def teach_path(npz: Path) -> Path:
    return TEACH / npz.parent.parent.name / npz.parent.name / npz.name


def teacher(npz: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(teach_path(npz))
    f0 = d["f0"].astype(np.float32)
    lf = np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32)
    c0 = d["env"][0, : len(f0)].astype(np.float32)
    return (c0 - c0.max())[None], (f0 > 0).astype(np.float32), lf


def to_bin(f0: torch.Tensor) -> torch.Tensor:
    return BPO * torch.log2(f0.clamp(min=1.0) / FMIN)


def from_bin(b: torch.Tensor) -> torch.Tensor:
    return FMIN * torch.pow(2.0, b / BPO)


def loss_fn(z: torch.Tensor, v: torch.Tensor, lf: torch.Tensor, rel: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    lv = F_.binary_cross_entropy_with_logits(z[:, V_ROW], v)
    b = to_bin(200.0 * torch.exp(lf))
    k = torch.arange(NBIN, device=z.device, dtype=z.dtype)[None, :, None]
    q = torch.exp(-0.5 * ((k - b[:, None]) / SIGMA) ** 2)
    q = q / q.sum(1, keepdim=True).clamp(min=1e-9)
    ce = -(q * F_.log_softmax(z[:, 1:], 1)).sum(1)
    ok = ((v > 0.5) & (b >= 0) & (b <= NBIN - 1)).float()
    if rel is not None:
        ok = ok * ((rel + 40.0) / 15.0).clamp(0.0, 1.0)
    lp = (ce * ok).sum() / ok.sum().clamp(min=1)
    return lv + lp, {"bce": float(lv.detach()), "ce": float(lp.detach())}


@torch.no_grad()
def decode(z: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    pv = torch.sigmoid(z[:, V_ROW])
    p = torch.softmax(z[:, 1:], 1)
    k = p.argmax(1)
    idx = (k[:, None] + torch.arange(-3, 4, device=z.device)[None, :, None]).clamp(0, NBIN - 1)
    w = p.gather(1, idx)
    b = (w * idx).sum(1) / w.sum(1).clamp(min=1e-9)
    return torch.where(pv >= thr, from_bin(b), torch.zeros_like(b))


class PitchNet(torch.nn.Module):
    """入力に周期性の曲線(前段の CMNDF を高さの級の遅れで読んだ 300 本)を足した追跡器。"""

    def __init__(self, ch: int, dil: tuple) -> None:
        super().__init__()
        self.front = SEP.Front()
        self.inp = torch.nn.Conv1d(SEP.D_IN + NBIN, ch, 1)
        self.blocks = torch.nn.ModuleList([SEP.Block(ch, d) for d in dil])
        self.ln = torch.nn.LayerNorm(ch)
        self.head = torch.nn.Conv1d(ch, NBIN + 1, 1)
        with torch.no_grad():
            self.head.weight.mul_(0.01)
            self.head.bias.zero_()
        self.register_buffer("lag", SR / (FMIN * torch.pow(2.0, torch.arange(NBIN, dtype=torch.float64) / BPO)), persistent=False)
        self.kind = "f0c"

    def salience(self, xl: torch.Tensor) -> torch.Tensor:
        Tn = xl.shape[-1] // H
        dn, _ = V4.cmndf_seg_ms(P._segments(xl.double(), V4.W_YIN_V4 + P.TMAX, Tn), V4.W_YIN_V4)
        i0 = self.lag.floor().long().clamp(0, P.TMAX - 1)
        fr = self.lag - i0
        return (1.0 - (dn[..., i0] * (1 - fr) + dn[..., i0 + 1] * fr).clamp(0, 2)).float().transpose(1, 2)

    def forward(self, x: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        h = self.inp(torch.cat([self.front(x), self.salience(xl)], 1))
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln(h.transpose(1, 2)).transpose(1, 2))


LOWCUT_HZ = (80.0, 350.0)


def lowcut(x: np.ndarray, g: np.random.Generator) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    fc = float(np.exp(g.uniform(math.log(LOWCUT_HZ[0]), math.log(LOWCUT_HZ[1]))))
    return sosfilt(butter(2 if g.random() < 0.5 else 4, fc / (SR / 2), "highpass", output="sos"), x.astype(np.float64)).astype(np.float32)


HPEAK_DB, HPEAK_BW, HPEAK_SEG = (10.0, 24.0), (0.08, 0.2), (0.1, 0.8)


def hpeak(x: torch.Tensor, f0: torch.Tensor, g: np.random.Generator) -> torch.Tensor:
    n_fft = 2048
    X = torch.stft(x.double(), n_fft, H, window=torch.hann_window(n_fft, dtype=torch.float64), center=True, return_complex=True)
    T = min(X.shape[-1], len(f0))
    on = np.zeros(X.shape[-1], np.float64)
    t = int(g.uniform(0.0, HPEAK_SEG[1]) * SR / H)
    while t < T:
        d = int(g.uniform(*HPEAK_SEG) * SR / H)
        on[t: t + d] = 1.0
        t += d + int(g.uniform(*HPEAK_SEG) * SR / H)
    on = np.convolve(on, np.ones(5) / 5.0, "same")
    fz = torch.zeros(X.shape[-1], dtype=torch.float64)
    fz[:T] = f0[:T].double()
    k = 2.0 if g.random() < 0.8 else 3.0
    amp = 10.0 ** (float(g.uniform(*HPEAK_DB)) / 20.0) - 1.0
    bw = float(g.uniform(*HPEAK_BW))
    fr = torch.arange(n_fft // 2 + 1, dtype=torch.float64)[:, None] * (SR / n_fft)
    gain = 1.0 + amp * torch.from_numpy(on)[None] * (fz > 0)[None] * torch.exp(-0.5 * ((fr - k * fz[None]) / (bw * fz[None].clamp(min=1.0))) ** 2)
    y = torch.istft(X * gain, n_fft, H, window=torch.hann_window(n_fft, dtype=torch.float64), center=True, length=x.shape[-1])
    return (y * (x.double().pow(2).mean().sqrt() / y.pow(2).mean().sqrt().clamp(min=1e-9))).float()


HRAND_DB, HRAND_P, HRAND_K = 18.0, 0.6, 4


def hrand(x: torch.Tensor, f0: torch.Tensor, g: np.random.Generator) -> torch.Tensor:
    n_fft = 2048
    win = torch.hann_window(n_fft, dtype=torch.float64)
    X = torch.stft(x.double(), n_fft, H, window=win, center=True, return_complex=True)
    T = min(X.shape[-1], len(f0))
    fz = torch.zeros(X.shape[-1], dtype=torch.float64)
    fz[:T] = f0[:T].double()
    fr = torch.arange(n_fft // 2 + 1, dtype=torch.float64)[:, None] * (SR / n_fft)
    lg = torch.zeros(n_fft // 2 + 1, X.shape[-1], dtype=torch.float64)
    for k in range(1, HRAND_K + 1):
        on = np.zeros(X.shape[-1], np.float64)
        t = int(g.uniform(0.0, HPEAK_SEG[1]) * SR / H)
        while t < T:
            d = int(g.uniform(*HPEAK_SEG) * SR / H)
            on[t: t + d] = float(g.uniform(-HRAND_DB, HRAND_DB)) if g.random() < HRAND_P else 0.0
            t += d
        on = np.convolve(on, np.ones(5) / 5.0, "same")
        bw = float(g.uniform(*HPEAK_BW))
        lg = lg + torch.from_numpy(on)[None] * (fz > 0)[None] * torch.exp(-0.5 * ((fr - k * fz[None]) / (bw * fz[None].clamp(min=1.0))) ** 2)
    y = torch.istft(X * torch.pow(10.0, lg / 20.0), n_fft, H, window=win, center=True, length=x.shape[-1])
    return (y * (x.double().pow(2).mean().sqrt() / y.pow(2).mean().sqrt().clamp(min=1e-9))).float()


SLOW_R = (0.6, 1.0)
SUBH_DEPTH, SUBH_SEG, SUBH_P = (0.15, 0.6), (0.1, 0.8), 0.6


def subh(x: torch.Tensor, f0: torch.Tensor, g: np.random.Generator) -> torch.Tensor:
    """段 P140: 教師の高さの半分の周波数の振幅変調(倍の周期の成分)を区間ごとに掛ける。入力側だけ・教師は動かさない。"""
    n, T = x.shape[-1], len(f0)
    f = torch.zeros(n, dtype=torch.float64)
    q = torch.repeat_interleave(f0.double(), H)[:n]
    f[: len(q)] = q
    ph = math.pi * torch.cumsum(f, 0) / SR + float(g.uniform(0.0, 2.0 * math.pi))
    on = np.zeros(T, np.float64)
    t = int(g.uniform(0.0, SUBH_SEG[1]) * SR / H)
    while t < T:
        d = int(g.uniform(*SUBH_SEG) * SR / H)
        on[t: t + d] = float(g.uniform(*SUBH_DEPTH)) if g.random() < SUBH_P else 0.0
        t += d
    on = np.convolve(on, np.ones(5) / 5.0, "same")
    dp = torch.zeros(n, dtype=torch.float64)
    r = torch.repeat_interleave(torch.from_numpy(on), H)[:n]
    dp[: len(r)] = r
    return (x.double() * (1.0 + dp * torch.cos(ph) * (f > 0))).float()




def slow_item(o: dict, g: np.random.Generator) -> dict:
    import librosa
    r = float(np.exp(g.uniform(math.log(SLOW_R[0]), math.log(SLOW_R[1]))))
    x = o["x"].numpy()
    T = len(x) // H
    y = librosa.resample(x.astype(np.float64), orig_sr=SR, target_sr=int(round(SR / r)), res_type="soxr_hq").astype(np.float32)
    st = int(g.integers(0, max(1, len(y) // H - T + 1)))
    y = y[st * H:(st + T) * H]
    if len(y) < T * H:
        return o
    idx = torch.from_numpy(np.clip(np.round((st + np.arange(T)) * r).astype(np.int64), 0, T - 1))
    v = o["v"][idx]
    return o | {"x": torch.from_numpy(y.copy()), "v": v, "lf": torch.where(v > 0.5, o["lf"][idx] + math.log(r), torch.zeros_like(v)), "y": o["y"][:, idx], "pad": o["pad"][idx]}


class WithLP(torch.utils.data.Dataset):
    """周期性の曲線の入力 xl を足す。入力側だけの乱し(教師は動かさない): p_lc = 低い帯の切り落とし、p_hp = 教師の高さの 2 倍(か 3 倍)の倍音だけを区間ごとに持ち上げる狭い山、p_hr = 倍音 1〜4 の強さを区間ごとに独立に動かす、p_sl = 遅回し(標本化の変換で高さと共鳴を r 倍・教師の読みは時間と高さを同じ r で写す = 族に薄い低い高さを足す)。"""

    def __init__(self, d: torch.utils.data.Dataset, p_lc: float = 0.0, salt: int = 0, p_hp: float = 0.0, p_hr: float = 0.0, p_sl: float = 0.0, p_sh: float = 0.0) -> None:
        self.d, self.p_lc, self.salt, self.p_hp, self.p_hr, self.p_sl, self.p_sh = d, p_lc, salt, p_hp, p_hr, p_sl, p_sh

    def __len__(self) -> int:
        return len(self.d)

    def __getitem__(self, i: int) -> dict:
        o = self.d[i]
        g = np.random.default_rng((1334, self.salt, i))
        if self.p_sl > 0 and g.random() < self.p_sl:
            o = slow_item(o, g)
        if self.p_sh > 0 and g.random() < self.p_sh:
            o["x"] = subh(o["x"], torch.where(o["v"] > 0.5, 200.0 * torch.exp(o["lf"]), torch.zeros_like(o["lf"])), g)
        if self.p_lc > 0 and g.random() < self.p_lc:
            o["x"] = torch.from_numpy(lowcut(o["x"].numpy(), g))
        if self.p_hp > 0 and g.random() < self.p_hp:
            o["x"] = hpeak(o["x"], torch.where(o["v"] > 0.5, 200.0 * torch.exp(o["lf"]), torch.zeros_like(o["lf"])), g)
        if self.p_hr > 0 and g.random() < self.p_hr:
            o["x"] = hrand(o["x"], torch.where(o["v"] > 0.5, 200.0 * torch.exp(o["lf"]), torch.zeros_like(o["lf"])), g)
        return o | {"xl": P.lowpass(o["x"]).float()}


def make(ch: int, dil: tuple, pin: bool = False) -> torch.nn.Module:
    if pin:
        return PitchNet(ch, dil)
    M = MK.MaskNet(ch, 0.0, NBIN + 1, dil)
    M.kind = "f0"
    return M


def run(M: torch.nn.Module, x: torch.Tensor, xl: torch.Tensor | None = None) -> torch.Tensor:
    if getattr(M, "kind", "") != "f0c":
        return M(x)
    return M(x, P.lowpass(x).float().to(x.device) if xl is None else xl)


def unit_tests(dev: str) -> None:
    f = torch.tensor([55.0, 110.0, 233.3, 440.0, 987.0, 1500.0])
    z = torch.full((1, NBIN + 1, len(f)), -20.0)
    z[0, V_ROW] = 20.0
    b = to_bin(f)
    for i in range(len(f)):
        lo = int(torch.floor(b[i]))
        fr = float(b[i] - lo)
        z[0, 1 + lo, i] = math.log(max(1 - fr, 1e-6))
        z[0, 1 + lo + 1, i] = math.log(max(fr, 1e-6))
    g = decode(z)[0]
    assert float((1200 * torch.log2(g / f)).abs().max()) < 5.0, "級と周波数の往復"
    z[0, V_ROW] = -20.0
    assert float(decode(z).abs().max()) == 0.0, "無声の復号"
    import soundfile as sf
    x = torch.from_numpy(sf.read(str(ROOT / "data/snv_e1/ef032/t05.wav"), dtype="float32")[0][: 3 * SR])
    y = torch.from_numpy(sf.read(str(ROOT / "data/snv_e1/em594/t05.wav"), dtype="float32")[0][: 3 * SR])
    torch.manual_seed(0)
    for pin in (False, True):
        M = make(64, SEP.DIL, pin).eval()
        with torch.no_grad():
            for p in M.head.parameters():
                p.add_(torch.randn_like(p) * 0.1)
            t0 = 300
            x2 = torch.cat([x[: t0 * H], y[t0 * H:]])
            a, b2 = run(M, x[None]), run(M, x2[None])
        assert torch.equal(a[..., :t0], b2[..., :t0]), f"未来不変性: 前半の出力が変わった(pin {pin})"
        assert float((a[..., t0:] - b2[..., t0:]).abs().max()) > 1e-3, "未来不変性: 差し替えが出力を動かしていない(INCONCLUSIVE)"
    M = make(64, SEP.DIL, True).eval()
    with torch.no_grad():
        tt = torch.arange(2 * SR) / SR
        tone = sum(torch.sin(2 * math.pi * 220.0 * h * tt) / h for h in range(1, 6)).float() * 0.1
        sal = M.salience(P.lowpass(tone)[None])[0, :, 200]
    assert abs(float(1200 * torch.log2(from_bin(sal.argmax().float()) / 220.0))) < 25.0, "周期性の曲線の山が 220 Hz の級に無い"
    print("unit ok: 級の往復 < 5 cent・無声の復号・未来不変性(CPU・実音声・先読み 0)", flush=True)


def counts(f: np.ndarray, ft: np.ndarray, c: np.ndarray, lags: range) -> dict:
    vt = ft > 0
    sil = ~vt & (c < c.max() - 40.0)
    act = ~vt & ~sil
    loud = vt & (c >= c.max() - 25.0)
    out = {}
    best = None
    for d in lags:
        fs = np.concatenate([f[d:], np.zeros(d, f.dtype)])
        v = fs > 0
        both = vt & v
        ce = np.abs(1200 * np.log2(np.maximum(fs[both], 1e-6) / ft[both]))
        r = {"miss": int((vt & ~v).sum()), "false_sil": int((sil & v).sum()), "false_act": int((act & v).sum()), "gross": int((ce > 100).sum()), "octave": int((ce > 500).sum()), "both": int(both.sum()), "miss_loud": int((loud & ~v).sum()),
             "vt": int(vt.sum()), "sil": int(sil.sum()), "act": int(act.sum()), "loud": int(loud.sum()), "lag": d}
        sc = int((vt == v).sum()) - r["gross"]
        if d == 0:
            out["lag0"] = r
        if best is None or sc > best[0]:
            best = (sc, r)
    out["best"] = best[1]
    return out


@torch.no_grad()
def sieve(M: torch.nn.Module, dev: str, thr: float = 0.5) -> dict:
    import librosa
    import pyworld
    import snv_f0v4 as V4
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    jobs = [("syn", ROOT / f"data/snv_e1/{v}/t{t:02d}.wav", TEACH / f"e1/{v}/t{t:02d}.npz") for v in val for t in (5, 6)]
    jobs += [("nv", ROOT / f"data/snv_e1nv/{v}/{k}.wav", TEACH / f"e1nv/{v}/{k}.npz") for v in val[::3] for k in NV if (ROOT / f"data/snv_e1nv/{v}/{k}.wav").exists()]
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    jobs += [("real", ROOT / f"data/snv_p_feat_v4/cv/{s['speaker']}_{s['src'][0]['name']}.wav", None) for s in [q for q in man["speakers"] if q["split"] == "devA"][:16]]
    acc: dict = {}
    M.eval()
    for kind, wav, npz in jobs:
        x = librosa.load(str(wav), sr=SR, mono=True)[0].astype(np.float32)
        n = len(x) // H
        x = x[: n * H]
        f = decode(run(M, torch.from_numpy(x)[None].to(dev)), thr)[0].cpu().numpy().astype(np.float32)
        c = V4.short_c0(x, n, 20.0) * 10.0
        ft = np.load(npz)["f0"].astype(np.float32) if npz else pyworld.harvest(x.astype(np.float64), SR, f0_floor=55.0, f0_ceil=500.0, frame_period=5.0)[0].astype(np.float32)
        m = min(n, len(ft), len(f))
        r = counts(f[:m], ft[:m], c[:m], range(0, 5))
        a = acc.setdefault(kind, {"lag0": {}, "best": {}, "lags": []})
        a["lags"].append(r["best"]["lag"])
        for w in ("lag0", "best"):
            for k, q in r[w].items():
                a[w][k] = a[w].get(k, 0) + q
    out = {}
    for kind, a in acc.items():
        out[kind] = {"lag_median": float(np.median(a["lags"]))}
        for w in ("lag0", "best"):
            q = a[w]
            out[kind][w] = {"miss": q["miss"] / max(1, q["vt"]), "miss_loud": q["miss_loud"] / max(1, q["loud"]), "false_sil": q["false_sil"] / max(1, q["sil"]), "false_act": q["false_act"] / max(1, q["act"]), "gross": q["gross"] / max(1, q["both"]), "octave": q["octave"] / max(1, q["both"])}
    return out


def verdict(s: dict) -> dict:
    b = {k: s[k]["best"] for k in ("syn", "nv", "real")}
    syn = b["syn"]["miss_loud"] <= 0.05 and b["syn"]["false_sil"] <= 0.04 and b["syn"]["false_act"] <= 0.10 and b["syn"]["gross"] <= 0.05 and b["syn"]["octave"] <= 0.02 and b["nv"]["miss_loud"] <= 0.10 and b["nv"]["gross"] <= 0.10
    real = b["real"]["miss_loud"] <= 0.12 and b["real"]["false_act"] <= 0.15 and b["real"]["gross"] <= 0.08
    lag = max(s[k]["lag_median"] for k in ("syn", "nv", "real")) <= 2
    return {"syn": bool(syn), "real": bool(real), "lag": bool(lag), "fork": "T_pass" if syn and real and lag else "T_real" if syn else "T_fail"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--prereg", default="results/snv_p132_t/prereg.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fam", default="i22", choices=sorted(SEP.FAMS))
    ap.add_argument("--eval_only", default="")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--crop", type=int, default=SEP.CROP)
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--wloud", action="store_true")
    ap.add_argument("--lowcut", type=float, default=0.0)
    ap.add_argument("--hpeak", type=float, default=0.0)
    ap.add_argument("--hrand", type=float, default=0.0)
    ap.add_argument("--slow", type=float, default=0.0)
    ap.add_argument("--subh", type=float, default=0.0)
    a = ap.parse_args()
    out = ROOT / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    if not a.smoke and not (ROOT / a.prereg).exists():
        print(f"{a.prereg} が無い: 起動しない", flush=True)
        return 1
    print("prereg", ROOT / a.prereg, "paper current/paper_snv.md", flush=True)
    dev = a.device
    if a.eval_only:
        st = torch.load(ROOT / a.eval_only, map_location="cpu", weights_only=False)
        M = make(st["cfg"]["ch"], tuple(st["cfg"]["dil"]), bool(st["cfg"].get("pin"))).to(dev)
        M.load_state_dict(st["M"])
        s = sieve(M, dev, a.thr)
        s["verdict"] = verdict(s)
        print(json.dumps(s, ensure_ascii=False, indent=1), flush=True)
        (out / ("sieve.json" if a.thr == 0.5 else f"sieve_thr{a.thr}.json")).write_text(json.dumps(s, ensure_ascii=False, indent=1))
        return 0
    torch.manual_seed(a.seed)
    unit_tests(dev)
    SEP.target = teacher
    SEP.P_BG = (("none", 0.35), ("music", 0.30), ("noise", 0.35))
    fam = SEP.FAMS[a.fam]
    split = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())
    keep = lambda us: [(q, w) for q, w in us if teach_path(q).exists()]
    tr, va = keep(SEP.utterances(split["train"])), keep(SEP.utterances(split["val"]))
    bs_ = SEP.bg_split()
    ptr, pdv = SEP.make_pools(bs_, fam)
    print("fam", a.fam, fam, "utts train", len(tr), "val", len(va), "P_BG", SEP.P_BG, flush=True)
    M = make(a.ch, SEP.DIL, a.pin).to(dev)
    assert (a.lowcut == 0.0 and a.hpeak == 0.0 and a.hrand == 0.0 and a.slow == 0.0 and a.subh == 0.0) or a.pin, "--lowcut・--hpeak・--hrand・--slow は --pin の腕だけ"
    wrap = (lambda d, salt=0: WithLP(d, a.lowcut, salt, a.hpeak, a.hrand, a.slow, a.subh)) if a.pin else (lambda d, salt=0: d)
    fwd = lambda b: run(M, b["x"].to(dev, non_blocking=True), b["xl"].to(dev, non_blocking=True) if a.pin else None)
    print("params", sum(p.numel() for p in M.parameters()), "受容野", 1 + 2 * sum(SEP.DIL), "frames", flush=True)
    steps = 200 if a.smoke else a.steps
    opt = torch.optim.AdamW(M.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    dl = torch.utils.data.DataLoader(wrap(SEP.Mix(tr, ptr, a.seed, steps * a.bs, fam=fam, crop=a.crop)), batch_size=a.bs, num_workers=a.workers, worker_init_fn=lambda i: torch.set_num_threads(1),
                                     persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None, drop_last=True)
    vdl = list(torch.utils.data.DataLoader(wrap(SEP.Mix(va, pdv, 999, 96, fam=fam, crop=a.crop), 1), batch_size=8, num_workers=2))

    @torch.no_grad()
    def evaluate() -> dict:
        M.eval()
        ag = {"bce": [], "ce": [], "miss": 0, "vt": 0, "false": 0, "uv": 0, "gross": 0, "both": 0}
        for b in vdl:
            v, lf = b["v"].to(dev), b["lf"].to(dev)
            z = fwd(b)
            _, d = loss_fn(z, v, lf)
            ag["bce"].append(d["bce"])
            ag["ce"].append(d["ce"])
            f = decode(z)
            ft = torch.where(v > 0.5, 200.0 * torch.exp(lf), torch.zeros_like(lf))
            both = (f > 0) & (ft > 0)
            ag["miss"] += int(((ft > 0) & (f <= 0)).sum())
            ag["vt"] += int((ft > 0).sum())
            ag["false"] += int(((ft <= 0) & (f > 0)).sum())
            ag["uv"] += int((ft <= 0).sum())
            ag["gross"] += int(((1200 * torch.log2(f.clamp(min=1e-6) / ft.clamp(min=1e-6))).abs()[both] > 100).sum())
            ag["both"] += int(both.sum())
        M.train()
        return {"bce": float(np.mean(ag["bce"])), "ce": float(np.mean(ag["ce"])), "miss": ag["miss"] / max(1, ag["vt"]), "false": ag["false"] / max(1, ag["uv"]), "gross": ag["gross"] / max(1, ag["both"]), "voiced_rate": ag["vt"] / max(1, ag["vt"] + ag["uv"])}

    e0 = evaluate()
    p = e0["voiced_rate"]
    hb = -(p * math.log(p) + (1 - p) * math.log(1 - p))
    print(f"floors: 初期値 bce {e0['bce']:.4f}(有声の率 {p:.3f} の床 {hb:.4f}・ln2 = 0.6931)・ce {e0['ce']:.4f}(一様の床 ln {NBIN} = {math.log(NBIN):.4f})", flush=True)
    assert abs(e0["ce"] - math.log(NBIN)) / math.log(NBIN) < 0.05, "高さの項の初期値が一様の床に無い"
    assert abs(e0["bce"] - math.log(2.0)) / math.log(2.0) < 0.05, "有声の項の初期値が ln2 に無い"
    cfg = {"ch": a.ch, "dil": list(SEP.DIL), "kind": "f0", "fmin": FMIN, "bpo": BPO, "nbin": NBIN, "fam": a.fam, "teacher": "data/snv_p122_feat", "pin": a.pin, "wloud": a.wloud, "lowcut": a.lowcut, "lowcut_hz": list(LOWCUT_HZ), "hpeak": a.hpeak, "hpeak_db": list(HPEAK_DB), "hpeak_bw": list(HPEAK_BW), "hpeak_seg": list(HPEAK_SEG), "hrand": a.hrand, "hrand_db": HRAND_DB, "hrand_p": HRAND_P, "hrand_k": HRAND_K, "slow": a.slow, "slow_r": list(SLOW_R), "subh": a.subh, "subh_depth": list(SUBH_DEPTH), "subh_seg": list(SUBH_SEG), "subh_p": SUBH_P}
    log = {"floors": e0, "evals": []}
    t0 = time.time()
    M.train()
    for step, b in enumerate(dl, 1):
        loss, d = loss_fn(fwd(b), b["v"].to(dev), b["lf"].to(dev), b["y"][:, 0].to(dev) if a.wloud else None)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f"step {step} bce {d['bce']:.4f} ce {d['ce']:.4f} gn {float(gn):.2f} {(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % 2000 == 0 or step == steps:
            e = evaluate() | {"step": step, "sec": time.time() - t0}
            log["evals"].append(e)
            print("eval", json.dumps(e), flush=True)
            torch.save({"M": M.state_dict(), "cfg": cfg, "step": step, "tag": a.tag, "prereg": a.prereg}, out / "last.pt")
            (out / "train_log.json").write_text(json.dumps(log, indent=1))
        if step >= steps:
            break
    if not a.smoke:
        for thr in (0.5, 0.8):
            s = sieve(M, dev, thr)
            s["verdict"] = verdict(s)
            print("SIEVE", thr, json.dumps(s, ensure_ascii=False, indent=1), flush=True)
            (out / ("sieve.json" if thr == 0.5 else f"sieve_thr{thr}.json")).write_text(json.dumps(s, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
