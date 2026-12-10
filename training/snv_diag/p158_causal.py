"""段 P158(results/snv_p158/prereg.yaml): 段 P153 の升の重みを、重ねて足す合成(約 42 ms 先の窓を使う)でなく、因果の最小位相の時変フィルタとして入力の波形に掛ける。
ホップ k(標本 k·240 〜 (k+1)·240)には、窓が (k+1)·240 で終わるフレーム k の重み m_k の振幅を最小位相の FIR(2048 タップ・ケプストラムの折り返し)にして掛け、
前のホップの重み m_{k−1} のフィルタの出力からホップの中で線形に移る。出力はフレーム k の窓の内の入力だけで決まる = 製品のフレームの単位で先読み 0。
出力の波形をそのまま製品 K64 の前段に通すので、前段の特徴は全て実在の波形の特徴になる(整合性)。
腕: QU = 推定器 snv_p153_u の重み・QUs = 同じ重みを過去 8 フレームで平均・QO = 当てる先 S を知る理想の比の重み(記録)。源: X = 版 x16・CH = 鎖だけ・SELF = 元の声。
出力 results/snv_p158/wav/<腕>_<源>/<声>/t0{0,1,2,5}.wav → p134_make の P134_SRC で変換する。
    cd training && uv run --no-sync python snv_diag/p158_causal.py test
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p158_causal.py arms=QU,QO srcs=X,CH,SELF oracle=X,CH
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.fft as SF
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import snv_d5_chain as CH
import train_snv_p153_mask as PM
import train_snv_p1 as T

ROOT = PM.ROOT
OUT = ROOT / "results/snv_p158/wav"
P151 = ROOT / "results/diag_p151_px1a/parts"
SRC = {"X": ROOT / "data/snv_p_wav_x16/e1", "CH": P151 / "CH", "SELF": ROOT / "data/snv_e1"}
CLEAN = {"X": P151 / "WRA", "CH": ROOT / "data/snv_e1"}
NAMES = ("t00", "t01", "t02", "t05")
H = PM.H
NB = PM.NB
NM = 8192
L = 2048
NF = 4096
FLOOR = 1e-3
TAPER = 256
CHUNK = 256
SMOOTH = 8


def min_phase(amp: np.ndarray) -> np.ndarray:
    n = amp.shape[0]
    j = np.arange(NM // 2 + 1)
    i0 = np.minimum(j // 4, NB - 2)
    fr = (j - 4 * i0) / 4.0
    la = np.log(np.clip(amp, FLOOR, 1.0))
    lu = la[:, i0] * (1.0 - fr) + la[:, i0 + 1] * fr
    c = SF.irfft(lu, n=NM, axis=1)
    f = np.zeros_like(c)
    f[:, 0] = c[:, 0]
    f[:, 1: NM // 2] = 2.0 * c[:, 1: NM // 2]
    f[:, NM // 2] = c[:, NM // 2]
    h = SF.irfft(np.exp(SF.rfft(f, axis=1)), n=NM, axis=1)[:, :L]
    w = np.ones(L)
    w[L - TAPER:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, TAPER + 1) / TAPER))
    assert h.shape == (n, L)
    return h * w


def causal_filter(x: np.ndarray, amp: np.ndarray) -> np.ndarray:
    Tn = len(x) // H
    assert amp.shape == (Tn, NB), ("重みの形", amp.shape, Tn)
    xp = np.concatenate([np.zeros(L - 1), np.asarray(x[: Tn * H], np.float64)])
    seg = np.lib.stride_tricks.sliding_window_view(xp, L - 1 + H)[::H][:Tn]
    w = (np.arange(H) + 1.0) / H
    y = np.zeros(Tn * H)
    hp = None
    for a in range(0, Tn, CHUNK):
        b = min(Tn, a + CHUNK)
        Hf = SF.rfft(min_phase(amp[a:b]), n=NF, axis=1)
        prev = np.concatenate([Hf[:1] if hp is None else hp, Hf[:-1]], 0)
        Xf = SF.rfft(seg[a:b], n=NF, axis=1)
        yc = SF.irfft(Xf * Hf, n=NF, axis=1)[:, L - 1: L - 1 + H]
        yp = SF.irfft(Xf * prev, n=NF, axis=1)[:, L - 1: L - 1 + H]
        y[a * H: b * H] = ((1.0 - w) * yp + w * yc).reshape(-1)
        hp = Hf[-1:]
    return np.concatenate([y, np.asarray(x[Tn * H:], np.float64)]).astype(np.float32)


def smooth(a: np.ndarray, k: int = SMOOTH) -> np.ndarray:
    c = np.concatenate([np.zeros((1, a.shape[1])), np.cumsum(a, 0)], 0)
    i = np.arange(1, a.shape[0] + 1)
    lo = np.maximum(0, i - k)
    return (c[i] - c[lo]) / (i - lo)[:, None]


def amp_net(M: PM.CMask, x: np.ndarray, dev: str) -> np.ndarray:
    return PM.predict(M, x, np.zeros(PM.NC, np.float32), dev).numpy()


def amp_oracle(x: np.ndarray, S: np.ndarray) -> np.ndarray:
    Tn = min(len(x), len(S)) // H
    Xs = PM.stft_l(torch.from_numpy(x[: Tn * H].astype(np.float64)))
    Ss = PM.stft_l(torch.from_numpy(S[: Tn * H].astype(np.float64)))
    return (Ss.abs() / (Xs.abs() + 1e-12)).clamp(0.0, 1.0).numpy()


def self_test() -> None:
    torch.set_num_threads(1)
    x = PM.read(ROOT / "data/snv_e1/ef000/t00.wav")[: 48000 * 4].astype(np.float64)
    o = PM.read(ROOT / "data/snv_e1/ef001/t01.wav")[: 48000 * 4].astype(np.float64)
    Tn = len(x) // H
    y = causal_filter(x, np.ones((Tn, NB)))
    assert float(np.abs(y - x).max()) < 1e-7, ("重み 1 のフィルタが恒等でない", float(np.abs(y - x).max()))
    g = np.full((Tn, NB), 0.5)
    y = causal_filter(x, g)
    assert float(np.abs(y[L:] - 0.5 * x[L:]).max()) < 1e-6, ("一定の重み 0.5 が 0.5 倍でない", float(np.abs(y[L:] - 0.5 * x[L:]).max()))
    rng = np.random.default_rng(0)
    a = np.exp(rng.normal(0, 1.0, (Tn, NB))).clip(0, 1)
    h = min_phase(a[:4])
    Hm = np.abs(SF.rfft(h, n=L, axis=1))
    err = float(np.median(np.abs(np.log(Hm[:, ::8] + 1e-9) - np.log(np.clip(a[:4, ::8], FLOOR, 1.0)))))
    print("最小位相の振幅の誤差の中央値(対数)", round(err, 4), flush=True)
    M = PM.load_net(ROOT / "results/snv_p153_u/last.pt", "cpu").double()
    for t in (100, 257, 401):
        x2 = x.copy()
        x2[t * H:] = o[t * H:]
        with torch.no_grad():
            m1 = torch.sigmoid(M(torch.from_numpy(x)[None], torch.zeros(1, PM.NC, dtype=torch.float64))[0]).transpose(0, 1).sqrt().numpy()
            m2 = torch.sigmoid(M(torch.from_numpy(x2)[None], torch.zeros(1, PM.NC, dtype=torch.float64))[0]).transpose(0, 1).sqrt().numpy()
        y1, y2 = causal_filter(x, m1).astype(np.float64), causal_filter(x2, m2).astype(np.float64)
        d0 = float(np.abs(y1[: t * H] - y2[: t * H]).max())
        d1 = float(np.abs(y1[t * H:] - y2[t * H:]).max())
        assert d0 == 0.0, ("因果のフィルタに先読みがある", t, d0)
        assert d1 > 1e-3, ("未来の書き換えで後ろが動かない(検査が無効)", t, d1)
        y1s, y2s = causal_filter(x, smooth(m1)).astype(np.float64), causal_filter(x2, smooth(m2)).astype(np.float64)
        assert float(np.abs(y1s[: t * H] - y2s[: t * H]).max()) == 0.0, ("平均つきのフィルタに先読みがある", t)
        print(f"t={t}: 過去の差 {d0} ・未来の差 {d1:.4f}", flush=True)
    print("self test ok(恒等・一定の重み・実音声の未来の書き換え t = 100・257・401 で過去が 1 bit 同じ・CPU)", flush=True)


def write(arm: str, v: str, n: str, y: np.ndarray) -> None:
    import soundfile as sf
    dst = OUT / arm / v / f"{n}.wav"
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, np.clip(y, -1.0, 1.0).astype(np.float32), PM.SR, subtype="PCM_16")


def main() -> None:
    if "test" in sys.argv[1:]:
        self_test()
        return
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    dev = os.environ.get("SNV_DEV", "cuda")
    arms = opt.get("arms", "QU,QO").split(",")
    srcs = opt.get("srcs", "X,CH,SELF").split(",")
    oracle = [s for s in opt.get("oracle", "X,CH").split(",") if s]
    M = PM.load_net(ROOT / "results/snv_p153_u/last.pt", dev) if "QU" in arms else None
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    man = json.loads((ROOT / "data/snv_p_wav_x16/manifest.json").read_text())["voices"]
    stats: dict = {}
    s_srcs = opt.get("s_srcs", "X,SELF").split(",") if "QUs" in arms else []
    for v in val:
        if M is not None:
            for sk in sorted(set(srcs) | set(s_srcs)):
                for n in NAMES:
                    x = PM.read(SRC[sk] / v / f"{n}.wav")
                    a = amp_net(M, x, dev)
                    if sk in srcs:
                        write(f"QU_{sk}", v, n, causal_filter(x, a))
                    if sk in s_srcs:
                        write(f"QUs_{sk}", v, n, causal_filter(x, smooth(a)))
                    if n == "t05":
                        stats.setdefault(f"QU_{sk}", []).append(float((a ** 2).mean()))
        if "QO" in arms:
            for sk in oracle:
                for n in NAMES:
                    x = PM.read(SRC[sk] / v / f"{n}.wav")
                    cl = PM.read(CLEAN[sk] / v / f"{n}.wav")
                    Xm, S = PM.chain_split(cl, man[v]["room"], np.random.default_rng(CH.seed_of(f"p16|{v}|e1|{n}")))
                    Lm = min(len(x), len(S))
                    a = amp_oracle(x[:Lm], S[:Lm])
                    write(f"QO_{sk}", v, n, causal_filter(x[:Lm], a))
                    if n == "t05":
                        stats.setdefault(f"QO_{sk}", []).append(float((a ** 2).mean()))
        print(v, {k: round(q[-1], 3) for k, q in stats.items()}, flush=True)
    meta = {"voices": val, "arms": arms, "srcs": srcs, "oracle": oracle, "filter": {"taps": L, "cep_grid": NM, "floor": FLOOR, "taper": TAPER, "crossfade": "ホップの中で線形"},
            "mean_power_gain_t05": {k: round(float(np.mean(q)), 4) for k, q in stats.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
