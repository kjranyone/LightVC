"""段 P157(current/paper_snv.md 命題 6g・results/snv_p157/prereg.yaml): 符号器の升の枝の入力 = 門と同じ SEP.Front
(2048 点の左寄せの窓の線形 64 本(〜1.5 kHz)+ mel 160 帯 + 512 点の窓の mel 32 帯・log(P + 1e-6) / 4・ホップ 240・フレーム t は標本 (t+1)·240 で終わる = 先読み 0)を、学習の発話ごとに前計算する。
版 v = きれいな声(data/snv_e1・data/snv_e1nv)・ch16 = 鎖だけ(data/snv_p_wav_ch16)・x16 = 版(data/snv_p_wav_x16)。
出力 data/snv_p_bins_<版>/front.f16(時刻が先の [フレーム, 256] の f16 の連結)と index.json(発話 "e1/<声>/<名>" → [始まり, 長さ]・発話ごとの 10 百分位 fl = 場の床・全フレームの次元ごとの平均 mu と標準偏差 sd)。
フレームの数は同じ版の特徴(data/snv_p_feat_v5・ch16_v5・x16_v5)と 1 本ずつ一致を確かめる。self_test = 実音声で未来を書き換えても過去のフレームが 1 bit 同じ(CPU)。
    cd training && uv run --no-sync python snv_p157_bins.py ver=v|ch16|x16
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import train_snv_sep as SEP

ROOT = Path(__file__).resolve().parent.parent
WAV = {"v": {"e1": ROOT / "data/snv_e1", "e1nv": ROOT / "data/snv_e1nv"}, "ch16": {k: ROOT / f"data/snv_p_wav_ch16/{k}" for k in ("e1", "e1nv")}, "x16": {k: ROOT / f"data/snv_p_wav_x16/{k}" for k in ("e1", "e1nv")}}
FEAT = {"v": ROOT / "data/snv_p_feat_v5", "ch16": ROOT / "data/snv_p_feat_ch16_v5", "x16": ROOT / "data/snv_p_feat_x16_v5"}
NB = SEP.D_IN
Q_FLOOR = 0.10
_FR: dict = {}


def front(x: np.ndarray, dev: str = "cuda") -> np.ndarray:
    if dev not in _FR:
        _FR[dev] = SEP.Front().to(dev).eval()
    with torch.no_grad():
        return _FR[dev](torch.from_numpy(np.ascontiguousarray(x, np.float32))[None].to(dev))[0].float().cpu().numpy()


def floor_of(b: np.ndarray) -> np.ndarray:
    return np.quantile(np.asarray(b, np.float32), Q_FLOOR, axis=1).astype(np.float32)


def self_test() -> None:
    x = sf.read(WAV["v"]["e1"] / "ef000/t00.wav", dtype="float32")[0][: 240 * 600]
    y = sf.read(WAV["v"]["e1"] / "ef001/t01.wav", dtype="float32")[0][: 240 * 600]
    for t in (100, 257, 401):
        x2 = np.concatenate([x[: t * 240], y[t * 240:]])
        a, b = front(x, "cpu"), front(x2, "cpu")
        assert a.shape == (NB, 600), a.shape
        assert np.array_equal(a[:, :t], b[:, :t]), ("Front が未来を読む", t)
        assert not np.array_equal(a[:, t:], b[:, t:]), ("書き換えが出力を動かさない(INCONCLUSIVE)", t)
    print("self_test ok: Front は実音声で未来不変(t = 100・257・401 で過去のフレームが 1 bit 同じ・未来は動く)", flush=True)


def items(ver: str) -> list[tuple[str, Path, Path]]:
    out = []
    for vd in sorted((FEAT["v"] / "e1").iterdir()):
        for kind, pat in (("e1", "t*.npz"), ("e1nv", "*.npz")):
            for p in sorted((FEAT["v"] / kind / vd.name).glob(pat)):
                out.append((f"{kind}/{vd.name}/{p.stem}", WAV[ver][kind] / vd.name / f"{p.stem}.wav", FEAT[ver] / kind / vd.name / p.name))
    return out


def main(ver: str) -> None:
    self_test()
    out = ROOT / f"data/snv_p_bins_{ver}"
    out.mkdir(parents=True, exist_ok=True)
    its = items(ver)
    idx, fls = {}, []
    s1, s2, nf = np.zeros(NB), np.zeros(NB), 0
    t0, off = time.time(), 0
    with open(out / "front.f16", "wb") as fh:
        for i, (key, w, f) in enumerate(its):
            if not f.exists():
                continue
            n = int(np.load(f)["f0"].shape[0])
            x, sr = sf.read(w, dtype="float32")
            assert sr == 48000 and x.ndim == 1, (w, sr, x.shape)
            assert len(x) // 240 == n, ("フレームの数が特徴と違う", key, len(x) // 240, n)
            b = front(x[: n * 240])
            assert b.shape == (NB, n) and np.isfinite(b).all(), (key, b.shape)
            fh.write(np.ascontiguousarray(b.T).astype(np.float16).tobytes())
            idx[key] = [off, n, len(fls)]
            fls.append(floor_of(b))
            s1 += b.sum(1, dtype=np.float64)
            s2 += (b.astype(np.float64) ** 2).sum(1)
            nf += n
            off += n
            if i % 2000 == 0:
                print(ver, i, len(its), key, f"{time.time() - t0:.0f}s", flush=True)
    mu = s1 / nf
    sd = np.sqrt(np.maximum(s2 / nf - mu ** 2, 1e-8))
    np.save(out / "floor.npy", np.stack(fls).astype(np.float32))
    (out / "index.json").write_text(json.dumps({"ver": ver, "nb": NB, "frames": off, "q_floor": Q_FLOOR, "front": "train_snv_sep.Front(nfft 2048 lin 64 + mel 160・nfft 512 mel 32・log(P+1e-6)/4)", "mu": mu.tolist(), "sd": sd.tolist(), "utts": idx}))
    print(ver, "done", len(idx), "utts", off, "frames", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:])["ver"])
