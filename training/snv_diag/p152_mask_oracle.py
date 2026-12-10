"""段 P152 step d(results/snv_p152/prereg.yaml・記録・学習なし): 理想の比のマスクの上限。鎖の波形の音量を元に合わせ、STFT(n_fft 1024・hop 256・ハン)の升ごとに m = clip(|S_きれい| / |S_鎖|, 0, 1) を掛けて鎖の位相のまま戻す。
MCH = parts/CH(きれい = data/snv_e1)・MX = data/snv_p_wav_x16/e1(きれい = parts/WRA)。出力 = results/snv_p152/mask/{MCH,MX}/<声>/t0{0,1,2,5}.wav。
    cd training && uv run --no-sync python snv_diag/p152_mask_oracle.py
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/snv_p152/mask"
P151 = ROOT / "results/diag_p151_px1a/parts"
PAIRS = {"MCH": (P151 / "CH", ROOT / "data/snv_e1"), "MX": (ROOT / "data/snv_p_wav_x16/e1", P151 / "WRA")}


def work(job: tuple) -> str:
    import librosa
    import soundfile as sf

    var, v, n = job
    noisy_d, clean_d = PAIRS[var]
    x = librosa.load(str(noisy_d / v / f"{n}.wav"), sr=48000, mono=True)[0].astype(np.float64)
    c = librosa.load(str(clean_d / v / f"{n}.wav"), sr=48000, mono=True)[0].astype(np.float64)
    L = min(len(x), len(c))
    x, c = x[:L], c[:L]
    x = x * (np.sqrt((c ** 2).mean()) / (np.sqrt((x ** 2).mean()) + 1e-12))
    X = librosa.stft(x, n_fft=1024, hop_length=256, window="hann")
    C = librosa.stft(c, n_fft=1024, hop_length=256, window="hann")
    m = np.clip(np.abs(C) / (np.abs(X) + 1e-9), 0.0, 1.0)
    y = librosa.istft(X * m, hop_length=256, window="hann", length=L)
    dst = OUT / var / v / f"{n}.wav"
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, np.clip(y, -1, 1).astype(np.float32), 48000, subtype="PCM_16")
    return f"{var} {v} {n} m_mean {m.mean():.3f}"


def main() -> None:
    voices = sorted(p.name for p in (P151 / "WRA").iterdir() if p.is_dir())
    jobs = [(var, v, f"t0{j}") for var in PAIRS for v in voices for j in (0, 1, 2, 5)]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(work, jobs))
    print(len(res), res[:2], flush=True)


if __name__ == "__main__":
    main()
