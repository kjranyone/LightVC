"""段 P151 step c(results/diag_p151_px1a/prereg.yaml の step_c・記録・学習なし): 版 x16 の加工を 1 つずつ外した源の波形を検証の女声 30 声で作る(対の隔たりは p134_make の P134_SRC で測る)。
    cd training && OMP_NUM_THREADS=1 uv run --no-sync python snv_diag/p151_parts.py [W0,WR,WRA,CH,CHn,CHr,CHc]
    step d: CHn / CHr / CHc = 鎖の成分を 1 群だけ残す(雑音 / 部屋 / マイクの色と音量)
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/diag_p151_px1a/parts"
VARS = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("W0", "WR", "WRA", "CH")
OFF = {"noise": {"asp_db": None, "floor_db": None, "hum_db": None, "hiss_db": None}, "room": {"refl": [], "rt60": 0.0}, "color": {"hpf_hz": None, "shelf_db": 0.0, "tilt_db_oct": 0.0, "lpf_hz": None, "gain_db": 0.0}}
KEEP = {"CHn": "noise", "CHr": "room", "CHc": "color"}


def work(job: tuple) -> str:
    import librosa
    import soundfile as sf
    import torch
    import snv_d5_chain as CH
    import snv_d5_world as W
    import snv_p0_front as P

    var, voice, name, p = job
    torch.set_num_threads(1)
    dst = OUT / var / voice / f"{name}.wav"
    if dst.exists():
        return ""
    x = librosa.load(str(ROOT / f"data/snv_e1/{voice}/{name}.wav"), sr=P.SR, mono=True)[0].astype(np.float32)
    if not var.startswith("CH"):
        x = W.shift(x, P.SR, p["r"] if var in ("WR", "WRA") else 1.0, p["alpha"] if var == "WRA" else 1.0)
    else:
        room = dict(p["room"])
        for grp, off in OFF.items():
            if var in KEEP and KEEP[var] != grp:
                room |= off
        x = CH.apply(x, room, np.random.default_rng(CH.seed_of(f"p16|{voice}|e1|{name}")))
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, np.clip(x, -1.0, 1.0), P.SR, subtype="PCM_16")
    return ""


def main() -> None:
    import train_snv_p1 as T

    man = json.loads((ROOT / "data/snv_p_wav_x16/manifest.json").read_text())["voices"]
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    jobs = [(var, v, f"t0{j}", man[v]) for var in VARS for v in val for j in (0, 1, 2, 5)]
    with ProcessPoolExecutor(12) as ex:
        for m in ex.map(work, jobs, chunksize=4):
            if m:
                print(m, flush=True)
    print("voices", len(val), "files", {var: sum(1 for _ in (OUT / var).glob("*/*.wav")) for var in VARS}, flush=True)


if __name__ == "__main__":
    main()
