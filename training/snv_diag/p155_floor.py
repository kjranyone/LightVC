"""段 P155 の診断(学習なし・判定に引かない・paper_snv 命題 6a): 物差しの版 x16 の録音の鎖 v2 の重さが、本物の操作者の録音(本物の男声の開発の組 devA / devB・JVNV の男声)と揃っているかを、同じ測り方で比べる。
床 = 20 ms のフレーム(10 ms ずつ)のパワーの 5 百分位 − 上位 30 % のフレームのパワーの中央値(dB)。帯ごと(全帯・4 kHz より上)にも測る。
残響の目安 = 音のあるフレームの直後 50〜150 ms のフレームのパワーの、直前の音のあるフレームからの下がり(dB・下がりが小さいほど尾が長い)。
x16 は鎖の定数(floor_db・rt60)が分かっているので、測り方の較正(真の値と測った値の対応)にも使う。
    cd training && uv run --no-sync python snv_diag/p155_floor.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import train_snv_p1 as T

ROOT = Path(__file__).resolve().parents[2]
SR = 48000
FR, HP = int(0.02 * SR), int(0.01 * SR)
HI = butter(4, 4000, "highpass", fs=SR, output="sos")


def frames_db(x: np.ndarray) -> np.ndarray:
    n = 1 + max(0, (len(x) - FR) // HP)
    idx = np.arange(FR)[None] + HP * np.arange(n)[:, None]
    return 10 * np.log10(np.maximum((x[idx] ** 2).mean(1), 1e-14))


def measure(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64)
    out = {}
    for name, y in (("all", x), ("hi", sosfilt(HI, x))):
        e = frames_db(y)
        top = np.sort(e)[int(0.7 * len(e)):]
        out[f"floor_{name}"] = float(np.percentile(e, 5) - np.median(top))
    e = frames_db(x)
    thr = np.median(np.sort(e)[int(0.7 * len(e)):]) - 20
    act = e > thr
    ends = np.nonzero(act[:-15] & ~act[1:-14])[0]
    drops = [float(e[t] - e[t + 5:t + 15].mean()) for t in ends if not act[t + 5:t + 15].any()]
    out["decay_db"] = float(np.median(drops)) if drops else float("nan")
    out["n_decay"] = len(drops)
    return out


def load(p: Path) -> np.ndarray:
    return librosa.load(str(p), sr=SR, mono=True)[0]


def main() -> None:
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    man = json.loads((ROOT / "data/snv_p_wav_x16/manifest.json").read_text())["voices"]
    sets: dict = {"x16": [], "self": [], "devA": [], "devB": [], "jvnv": []}
    for v in val:
        for n in ("t00", "t01", "t05"):
            r = man[v]["room"]
            sets["x16"].append(measure(load(ROOT / f"data/snv_p_wav_x16/e1/{v}/{n}.wav")) | {"true_floor": r.get("floor_db"), "true_rt60": r.get("rt60"), "true_hiss": r.get("hiss_db")})
            sets["self"].append(measure(load(ROOT / f"data/snv_e1/{v}/{n}.wav")))
    cvm = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    for split in ("devA", "devB"):
        for s in [q for q in cvm["speakers"] if q["split"] == split]:
            for c in s["src"][:2]:
                p = ROOT / "data/snv_p_feat" / f"cv/{s['speaker']}_{c['name']}.wav"
                if p.exists():
                    sets[split].append(measure(load(p)))
    for p in sorted((ROOT / "data/jvnv/jvnv_v1").glob("M*/**/*.wav"))[:48]:
        sets["jvnv"].append(measure(load(p)))
    summ = {}
    for k, rows in sets.items():
        if not rows:
            continue
        summ[k] = {"n": len(rows)} | {q: [round(float(np.nanpercentile([r[q] for r in rows], p)), 1) for p in (10, 50, 90)] for q in ("floor_all", "floor_hi", "decay_db")}
    xr = sets["x16"]
    cal = {}
    for lo, hi in ((-62, -50), (-50, -40), (-40, -30), (-30, -18)):
        sel = [r for r in xr if r["true_floor"] is not None and lo <= r["true_floor"] < hi]
        if sel:
            cal[f"floor_db {lo}..{hi}"] = {"n": len(sel), "floor_all_med": round(float(np.median([r["floor_all"] for r in sel])), 1)}
    sel0 = [r for r in xr if r["true_floor"] is None]
    if sel0:
        cal["floor_db none"] = {"n": len(sel0), "floor_all_med": round(float(np.median([r["floor_all"] for r in sel0])), 1)}
    for nm, cond in (("rt60 0", lambda r: not r["true_rt60"]), ("rt60 > 0", lambda r: bool(r["true_rt60"]))):
        sel = [r for r in xr if cond(r)]
        cal[nm] = {"n": len(sel), "decay_med": round(float(np.nanmedian([r["decay_db"] for r in sel])), 1)}
    out = {"summary": summ, "x16_calibration": cal}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/snv_p155").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/snv_p155/floor.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
