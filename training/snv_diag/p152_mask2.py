"""段 P152 step e(results/snv_p152/prereg.yaml・記録・学習なし): 現実の上限 2 つ。IBM = 声が勝つ升だけ残す理想の 2 値のマスク(他は −20 dB)・WIE = 同じ場の登録(t00〜t02 の鎖の波形)の升ごとのパワーの 10 百分位を雑音の床とし √max(1 − N̂²/|X|², 0.01) を掛ける(学習なし・きれいな音を使わない)。
版 x16 の源(きれい = parts/WRA)。出力 = results/snv_p152/mask/{IBM,WIE}/<声>/t0{0,1,2,5}.wav。
    cd training && uv run --no-sync python snv_diag/p152_mask2.py [vars=IBM,WIE] [src=X]
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/snv_p152/mask"
P151 = ROOT / "results/diag_p151_px1a/parts"
SRC = {"X": (ROOT / "data/snv_p_wav_x16/e1", P151 / "WRA"), "CH": (P151 / "CH", ROOT / "data/snv_e1")}
NF, HOP = 1024, 256


def stft(x: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.stft(x, n_fft=NF, hop_length=HOP, window="hann")


def work(job: tuple) -> str:
    import librosa
    import soundfile as sf

    var, src, v = job
    noisy_d, clean_d = SRC[src]
    ld = lambda d, n: librosa.load(str(d / v / f"{n}.wav"), sr=48000, mono=True)[0].astype(np.float64)
    names = ("t00", "t01", "t02", "t05")
    xs = {n: ld(noisy_d, n) for n in names}
    if var == "WIE":
        pw = np.concatenate([np.abs(stft(xs[n])) ** 2 for n in names[:3]], 1)
        nf = np.percentile(pw, 10, axis=1)[:, None]
    for n in names:
        x = xs[n]
        X = stft(x)
        if var == "IBM":
            c = ld(clean_d, n)
            L = min(len(x), len(c))
            x, c = x[:L], c[:L]
            x = x * (np.sqrt((c ** 2).mean()) / (np.sqrt((x ** 2).mean()) + 1e-12))
            X, C = stft(x), stft(c)
            m = np.where(np.abs(C) ** 2 > np.abs(X - C) ** 2, 1.0, 0.1)
        else:
            m = np.sqrt(np.maximum(1.0 - nf / (np.abs(X) ** 2 + 1e-20), 0.01))
        y = librosa.istft(X * m, hop_length=HOP, window="hann", length=len(x))
        dst = OUT / f"{var}_{src}" / v / f"{n}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst, np.clip(y, -1, 1).astype(np.float32), 48000, subtype="PCM_16")
    return f"{var}_{src} {v} m_mean {float(m.mean()):.3f}"


def main() -> None:
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    vars_ = opt.get("vars", "IBM,WIE").split(",")
    src = opt.get("src", "X")
    voices = sorted(p.name for p in (P151 / "WRA").iterdir() if p.is_dir())
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(work, [(var, src, v) for var in vars_ for v in voices]))
    print(len(res), res[:2], res[-1], flush=True)


if __name__ == "__main__":
    main()
