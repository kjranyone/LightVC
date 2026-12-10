"""段 P159(paper_snv 系 5c・results/snv_p159/prereg.yaml): 擬似の操作者の版の話者の変換の族を広げる。
版 x16(snv_p38_wav)と同じ声ごとの高さの比 r と部屋(録音の鎖 v2・同じ乱数)を使い、包絡の変換だけを広い族に替える:
  周波数の軸の区分線形の伸縮(折れ点 b1 ∈ U(700, 1800) Hz・b2 ∈ U(2200, 4500) Hz・3 区間の傾き α1・α2・α3 ∈ U(0.90, 1.35) を互いに独立・r とも独立)、
  対数周波数の上の滑らかな音色(余弦 1〜5 次・各 U(−1.2, 1.2) dB)、1 kHz 基準の傾き U(−2, 2) dB/oct、4 kHz より下の非周期性 ap + U(0, 0.25)·(1 − ap)。
引数は声ごとに 1 つ引く(同じ声の源と登録は同じ変換 = 運用の 1 人の操作者と同じ)。版 x16 の点(α1 = α2 = α3 = α・音色 0・傾き 0・非周期性 0)は族の内に在る。
加工は入力側だけ。出力 data/snv_p_wav_xw/{e1,e1nv}/<声>/<発話>.wav(48 kHz・16 bit)・台帳 data/snv_p_wav_xw/manifest.json。
    cd training && OMP_NUM_THREADS=1 uv run --no-sync python snv_p159_wav.py test
    cd training && OMP_NUM_THREADS=1 uv run --no-sync python snv_p159_wav.py [workers=14]
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import snv_d5_chain as CH
import snv_d5_world as W
import snv_p0_front as P
import snv_p16_feat as X

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/snv_p_wav_xw"
MAN16 = ROOT / "data/snv_p_wav_x16/manifest.json"


def draw(voice: str) -> dict:
    g = np.random.default_rng(CH.seed_of(f"p159|{voice}"))
    return {"b1": float(g.uniform(700.0, 1800.0)), "b2": float(g.uniform(2200.0, 4500.0)), "alpha": [float(a) for a in g.uniform(0.90, 1.35, 3)],
            "eq_db": [float(a) for a in g.uniform(-1.2, 1.2, 5)], "tilt": float(g.uniform(-2.0, 2.0)), "ap_add": float(g.uniform(0.0, 0.25))}


def src_hz(hz: np.ndarray, w: dict) -> np.ndarray:
    a1, a2, a3 = w["alpha"]
    b1, b2 = w["b1"], w["b2"]
    return np.where(hz < b1, hz * a1, np.where(hz < b2, b1 * a1 + (hz - b1) * a2, b1 * a1 + (b2 - b1) * a2 + (hz - b2) * a3))


def warp_pw(sp: np.ndarray, w: dict, sr: int) -> np.ndarray:
    n = sp.shape[1]
    hz = np.arange(n) * sr / (2 * (n - 1))
    src = np.minimum(src_hz(hz, w) * 2 * (n - 1) / sr, n - 1.0)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    f = src - i0
    return np.ascontiguousarray(sp[:, i0] * (1 - f) + sp[:, i1] * f)


def gain_db(hz: np.ndarray, w: dict) -> np.ndarray:
    u = np.clip(np.log(np.maximum(hz, 50.0) / 50.0) / np.log(24000.0 / 50.0), 0.0, 1.0)
    eq = sum(a * np.cos((k + 1) * np.pi * u) for k, a in enumerate(w["eq_db"]))
    return eq + w["tilt"] * np.log2(np.maximum(hz, 50.0) / 1000.0)


def transform(x: np.ndarray, sr: int, r: float, w: dict) -> np.ndarray:
    import pyworld
    f0, sp, ap = W.analyze(x, sr)
    sp, ap = warp_pw(sp, w, sr), np.clip(warp_pw(ap, w, sr), 0.0, 1.0)
    hz = np.arange(sp.shape[1]) * sr / (2 * (sp.shape[1] - 1))
    sp = np.ascontiguousarray(sp * (10.0 ** (gain_db(hz, w) / 10.0))[None])
    ap = np.ascontiguousarray(np.clip(ap + w["ap_add"] * (1 - ap) * np.clip((4000.0 - hz) / 1000.0, 0.0, 1.0)[None], 0.0, 1.0))
    y = pyworld.synthesize(np.ascontiguousarray(f0 * r), sp, ap, sr, 5.0)
    return y[: len(x)].astype(np.float32)


def work(job: tuple) -> str:
    import librosa
    kind, voice, name, p, w = job
    torch.set_num_threads(1)
    dst = OUT / kind / voice / f"{name}.wav"
    if dst.exists():
        return ""
    x = librosa.load(str(X.SRC[kind] / voice / f"{name}.wav"), sr=P.SR, mono=True)[0].astype(np.float32)
    x = transform(x, P.SR, p["r"], w)
    x = CH.apply(x, p["room"], np.random.default_rng(CH.seed_of(f"p16|{voice}|{kind}|{name}")))
    pk = float(np.abs(x).max())
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.wav")
    sf.write(tmp, np.clip(x, -1.0, 1.0), P.SR, subtype="PCM_16")
    tmp.rename(dst)
    return f"{kind}/{voice}/{name}: 尖頭値 {pk:.2f} > 1(切った)" if pk > 1.0 else ""


def self_test() -> None:
    import librosa
    man = json.loads(MAN16.read_text())["voices"]
    v = "ef000"
    p = man[v]
    x = librosa.load(str(X.SRC["e1"] / v / "t00.wav"), sr=P.SR, mono=True)[0].astype(np.float32)[: P.SR * 3]
    w0 = {"b1": 1000.0, "b2": 3000.0, "alpha": [p["alpha"]] * 3, "eq_db": [0.0] * 5, "tilt": 0.0, "ap_add": 0.0}
    hz = np.linspace(0, 24000, 2049)
    assert np.allclose(src_hz(hz, w0), hz * p["alpha"]), "傾きが揃うと一律の伸縮にならない"
    a = W.shift(x, P.SR, p["r"], p["alpha"])
    b = transform(x, P.SR, p["r"], w0)
    assert float(np.abs(a - b).max()) < 1e-4, ("版 x16 の点が族の内に無い", float(np.abs(a - b).max()))
    ws = [draw(f"ef{i:03d}") for i in range(200)]
    s = np.array([src_hz(np.array([5000.0]), q)[0] / 5000.0 for q in ws])
    gmax = np.array([np.abs(gain_db(hz[1:], q)).max() for q in ws])
    assert all(np.all(np.diff(src_hz(hz, q)) > 0) for q in ws), "伸縮が単調でない"
    print("self test ok(版 x16 の点 = 一律の伸縮・単調)・5 kHz の伸縮の 5/50/95 %", np.round(np.percentile(s, [5, 50, 95]), 3), "音色と傾きの最大 dB の 50/95 %", np.round(np.percentile(gmax, [50, 95]), 2), flush=True)


def main() -> int:
    if "test" in sys.argv[1:]:
        self_test()
        return 0
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    man = json.loads(MAN16.read_text())
    ws = {v: draw(v) for v in man["voices"]}
    kinds = opt.get("kinds", "e1,e1nv").split(",")
    files = [(kind, q.parent.name, q.stem) for kind in kinds for q in sorted((X.FEAT / kind).glob("*/*.npz"))]
    jobs = [(kind, v, name, man["voices"][v], ws[v]) for kind, v, name in files]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps({"stage": "paper_snv 段 P159(系 5c・広い変換の族)", "use": "入力側だけ", "same_r_room_as": "data/snv_p_wav_x16", "chain": CH.VER,
                                                     "voices": {v: man["voices"][v] | {"wide": ws[v]} for v in man["voices"]}}, ensure_ascii=False, indent=1))
    print("発話", len(jobs), "声", len(man["voices"]), flush=True)
    notes = []
    with ProcessPoolExecutor(int(opt.get("workers", 14))) as ex:
        for i, e in enumerate(ex.map(work, jobs, chunksize=8)):
            if e:
                notes.append(e)
            if (i + 1) % 1000 == 0:
                print(i + 1, "/", len(jobs), "切った発話", len(notes), flush=True)
    (OUT / "clipped.json").write_text(json.dumps(notes, ensure_ascii=False, indent=0))
    print("done", len(jobs), "切った発話", len(notes), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
