"""版 ch16 = 版 x16 から WORLD の分析合成(高さ r 倍・声道 α 倍)を外し、録音の鎖 v2 だけを同じ声の発話に掛けたもの(段 P151 step c の CH を全ての声へ・入力側だけ)。
部屋は声ごとの x16 の台帳(data/snv_p_wav_x16/manifest.json)・雑音の種も x16 と同じ(p16|<声>|<種類>|<発話>)= x16 と違うのは WORLD の有無だけ。
波形 data/snv_p_wav_ch16/{e1,e1nv}/<声>/<発話>.wav(PCM 16 bit)と、前段 v5(追跡器 t3・回路の学習の特徴 data/snv_p_feat_v5 と同じ前段)の特徴 data/snv_p_feat_ch16_v5・固定の窓(40 ms)の包絡 data/snv_p_feat_st_ch16_v5 を作る。
    cd training && OMP_NUM_THREADS=1 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V5=results/snv_p132_t3/last.pt uv run --no-sync python snv_ch16.py [workers=14] [limit=0] [k=0]
    k=1,2,… = 部屋を snv_d5_chain.room(<声>, k) で引き直した版(data/snv_p_wav_ch16k<k>・data/snv_p_feat_ch16k<k>_v5・data/snv_p_feat_st_ch16k<k>_v5・同じ声に別の場 = 声と場を分けて識別できるようにする)
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = {"e1": ROOT / "data/snv_e1", "e1nv": ROOT / "data/snv_e1nv"}
REF = ROOT / "data/snv_p_feat_v5"
KR = int(dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a).get("k", 0))
SUF = f"ch16k{KR}" if KR else "ch16"
WAV = ROOT / f"data/snv_p_wav_{SUF}"
OUT = ROOT / f"data/snv_p_feat_{SUF}_v5"
OUT_ST = ROOT / f"data/snv_p_feat_st_{SUF}_v5"
ST_WIN_MS = 40.0


def work(job: tuple) -> str:
    import librosa
    import soundfile as sf
    import torch
    import snv_d5_chain as CH
    import snv_p0_front as P
    import snv_p125_feat as F

    kind, voice, name, room = job
    torch.set_num_threads(1)
    w = WAV / kind / voice / f"{name}.wav"
    fo, so = OUT / kind / voice / f"{name}.npz", OUT_ST / kind / voice / f"{name}.npz"
    if fo.exists() and so.exists():
        return ""
    if not w.exists():
        x = librosa.load(str(SRC[kind] / voice / f"{name}.wav"), sr=P.SR, mono=True)[0].astype(np.float32)
        x = CH.apply(x, room, np.random.default_rng(CH.seed_of(f"p152|{voice}|{kind}|{name}|k{KR}" if KR else f"p16|{voice}|{kind}|{name}")))
        w.parent.mkdir(parents=True, exist_ok=True)
        tmp = w.with_suffix(".tmp.wav")
        sf.write(tmp, np.clip(x, -1.0, 1.0), P.SR, subtype="PCM_16")
        tmp.rename(w)
    x = librosa.load(str(w), sr=P.SR, mono=True)[0].astype(np.float32)
    n = len(np.load(REF / kind / voice / f"{name}.npz")["f0"])
    f = F.analyze_v4(x[: P.n_frames(len(x)) * P.H])
    if f["env"].shape[1] != n:
        return f"{kind}/{voice}/{name}: フレーム数 {f['env'].shape[1]} != {n}"
    F.save(fo, f)
    F.save(so, {"env": P.fixed_env(x, n, ST_WIN_MS), "f0": f["f0"], "per": f["per"], "ap": f["ap"]})
    return ""


def main() -> int:
    import snv_p0_front as P
    import snv_p125_feat as F

    for k, v in F.CONST.items():
        assert getattr(P, k) == v, (k, getattr(P, k), v)
    assert os.environ.get("SNV_F0V5", "").endswith("snv_p132_t3/last.pt") and not os.environ.get("SNV_F0V5_VETO"), "回路の学習の特徴 v5 と同じ前段(追跡器 t3・拒否なし)で読む"
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    nw, limit = int(opt.get("workers", 14)), int(opt.get("limit", 0))
    man = json.loads((ROOT / "data/snv_p_wav_x16/manifest.json").read_text())["voices"]
    import snv_d5_chain as CH

    jobs = [(kind, q.parent.name, q.stem, CH.room(q.parent.name, KR) if KR else man[q.parent.name]["room"]) for kind in ("e1", "e1nv") for q in sorted((REF / kind).glob("*/*.npz")) if q.parent.name in man]
    jobs = jobs[:: max(1, len(jobs) // limit)][:limit] if limit else jobs
    print("発話", len(jobs), "声", len({j[1] for j in jobs}), flush=True)
    t0, bad = time.time(), []
    with ProcessPoolExecutor(nw) as ex:
        for i, e in enumerate(ex.map(work, jobs, chunksize=4)):
            if e:
                bad.append(e)
            if (i + 1) % 500 == 0:
                print(i + 1, "/", len(jobs), round(time.time() - t0), "s", flush=True)
    for q in bad[:20]:
        print(q)
    if not limit:
        meta = {"stage": "paper_snv 段 P151 step c の CH を全ての声へ(版 ch16)" + (f"・段 P152 の部屋の追加の引き k={KR}" if KR else ""), "use": "入力側だけ", "what": "版 x16 から WORLD を外し録音の鎖 v2 だけを掛けた同じ声の発話(training/snv_ch16.py)", "chain": "v2", "room": f"snv_d5_chain.room(<声>, {KR})" if KR else "x16 の台帳と同じ", "seed": f"p152|<声>|<種類>|<発話>|k{KR}" if KR else "p16|<声>|<種類>|<発話>(x16 と同じ)", "front": {"F0V5": os.environ["SNV_F0V5"], "const": F.CONST}, "voices": {v: {"room": CH.room(v, KR)} for v in man} if KR else man}
        for d in (WAV, OUT, OUT_ST):
            (d / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print("done", len(jobs), "不一致", len(bad), round(time.time() - t0), "s", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
