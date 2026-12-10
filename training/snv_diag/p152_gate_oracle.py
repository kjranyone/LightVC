"""段 P152 step c(results/snv_p152/prereg.yaml・記録・学習なし): 出力を N に時刻を合わせ、N の静かなフレーム(20 ms・最大から −35 dB 未満)で −60 dB まで下げた版 <腕>_G を results/snv_p134/wav に書く(5 ms の傾斜)。
    cd training && uv run --no-sync python snv_diag/p152_gate_oracle.py [arms=K144_SELF,K144_CH,K144]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_rule as R

FR = 960
TH_DB = -35.0
FLOOR = 10 ** (-60 / 20)
RAMP = 240


def mask(xn: np.ndarray, n: int) -> np.ndarray:
    k = len(xn) // FR
    e = np.array([np.sqrt(np.mean(xn[i * FR:(i + 1) * FR] ** 2) + 1e-12) for i in range(k)])
    db = 20 * np.log10(e + 1e-9)
    g = np.where(db > db.max() + TH_DB, 1.0, FLOOR)
    s = np.repeat(g, FR)
    s = np.concatenate([s, np.full(max(0, n - len(s)), s[-1])])[:n]
    w = np.ones(RAMP) / RAMP
    return np.convolve(s, w, mode="same")


def main() -> None:
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    arms = opt.get("arms", "K144_SELF,K144_CH,K144").split(",")
    voices = sorted(p.stem for p in (R.W / "N").glob("*.wav"))
    for a in arms:
        (R.W / f"{a}_G").mkdir(parents=True, exist_ok=True)
        for v in voices:
            xn = R.load("N", v)
            w = R.lag_align(R.load(a, v), xn)
            sf.write(R.W / f"{a}_G" / f"{v}.wav", (w * mask(xn, len(w))).astype(np.float32), R.SR, subtype="PCM_16")
        print(a, "done", flush=True)


if __name__ == "__main__":
    main()
