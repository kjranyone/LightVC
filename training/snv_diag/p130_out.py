"""段 P130 step f(diag): 出力部だけの較正。元の音・WORLD の分析合成・段 P118 の B(rvoc3hi + 学習時の条件・耳「Bで消える」)・今の描画器の教師の条件の写し(A)を同じ発話で並べる。
    cd training && uv run --no-sync python snv_diag/p130_out.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import pyworld
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p119_copy as C9
from p125_eval import wb_pesq_opt

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/snv_p130/ear_f"
SR = 48000


def main() -> None:
    res: dict = {}
    for v in ("ef032", "ef100"):
        x = librosa.load(str(ROOT / f"results/snv_p118/ear/{v}_orig.wav"), sr=SR, mono=True)[0].astype(np.float32)
        t5 = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=SR, mono=True)[0].astype(np.float32)
        n = min(len(x), len(t5))
        same = float(np.corrcoef(x[:n], t5[:n])[0, 1])
        f0, sp, ap = pyworld.wav2world(x.astype(np.float64), SR, frame_period=5.0)
        w = pyworld.synthesize(f0, sp, ap, SR, 5.0).astype(np.float32)
        arms = {"W": w, "B": librosa.load(str(ROOT / f"results/snv_p118/ear/{v}_copy_native.wav"), sr=SR, mono=True)[0].astype(np.float32), "A": librosa.load(str(ROOT / f"results/snv_p130/ear_d/{v}_T.wav"), sr=SR, mono=True)[0].astype(np.float32) if (ROOT / f"results/snv_p130/ear_d/{v}_T.wav").exists() else None}
        r = {"same_as_t05": same, "len": [len(x), len(t5)]}
        g = lambda a: a * float(np.sqrt((x.astype(np.float64) ** 2).mean()) / (np.sqrt((a.astype(np.float64) ** 2).mean()) + 1e-9))
        sf.write(OUT / f"{v}_natural.wav", np.clip(x, -0.99, 0.99), SR, subtype="PCM_16")
        for a, y in arms.items():
            if y is None:
                continue
            r[a] = {"pesq": float(wb_pesq_opt(x, y)), "lm": float(C9.lm(x, y[: len(x)]))}
            sf.write(OUT / f"{v}_{a}.wav", np.clip(g(y), -0.99, 0.99), SR, subtype="PCM_16")
        res[v] = r
        print(v, json.dumps(r, ensure_ascii=False), flush=True)
    (ROOT / "results/snv_p130/out_calib.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
