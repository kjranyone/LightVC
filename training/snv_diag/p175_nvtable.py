"""段 P175 step a(学習なし・results/snv_p175/prereg.yaml): 目標の参照の表に音素の無い発声を足すと、+12 の音素の無い発声の変換は目標の声へ寄るか。
源 = 検証の男声 6 声の音素の無い発声 7 種の _0 の録り(操作者の登録 = t00〜t02)・目標 = 検証の女声 30 声から源ごとに 5 声・k = 12・系 = 製品(製品の環境)。
表 A = 目標の t00〜t02・表 B = 表 A + 目標の音素の無い発声のうち源の種類 T と並びの次の 2 種(TYPES の順で巡る)の 3 本(z・白くする統計・鍵・値は全てのフレームから = Rust の製品と同じ)。
物差し = WavLM-large 6 層の平均の、目標の残り 4 種をつないだ基準(表 B と重ならない)への余弦と 30 声の中の 1 位(段 P139・検証の声の音素の無い発声は種類ごとに 1 本)。
普通の発話の守り = 同じ男声の t03・t06 を同じ 5 声へ k = 12・表 A と表 B_all(7 種を全て足す = プリセットの形)・ECAPA の目標の t00〜t02 への余弦。
    cd training && HF_HUB_DISABLE_IMPLICIT_TOKEN=1 uv run --no-sync python snv_diag/p175_nvtable.py out=results/snv_p175/nv.json [n=4]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PRODUCT_ENV = {"SNV_RCK": "results/snv_p123_s/snap/ema_20k.pt", "SNV_ESM": "1", "SNV_WIN_CAP_MS": "7.5", "SNV_W_YIN": "600", "SNV_TAU_UV": "500", "SNV_F0V4": "1",
               "SNV_F0V5": "results/snv_p133_t5/last.pt", "SNV_F0V5_VETO": "1", "SNV_GATE_IF0": "none", "SNV_FEAT": "data/snv_p_feat_v5t5f", "SNV_ENVC": "1"}
for _k, _v in PRODUCT_ENV.items():
    os.environ.setdefault(_k, _v)

import librosa
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p125_eval as PE
import p134_make as MK
import p139_ruler as RU
import p161_eval as PV
import snv_p1_eval as EV

ROOT = EV.ROOT
TYPES = ("cry", "laugh", "mixed", "moan", "pant", "scream", "sigh")
K = 12.0
NT = 5


def to16(w: np.ndarray) -> np.ndarray:
    y = librosa.resample(np.asarray(w, np.float32), orig_sr=EV.SR, target_sr=16000)
    return librosa.effects.trim(y, top_db=40)[0].astype(np.float32)


@torch.no_grad()
def main() -> int:
    opt = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    val = json.loads((ROOT / "results/snv_p1_n/split.json").read_text())["val"]
    F = sorted(v for v in val if v.startswith("ef"))
    M = sorted(v for v in val if v.startswith("em"))
    E = RU.embedders()
    wl6 = lambda y: E["wl"](y[: 16000 * 30])["wl6"]
    ec = lambda y: E["ecapa"](y[: 16000 * 30])
    lw = lambda p: MK.lw(p)
    e1 = lambda v, j: ROOT / f"data/snv_e1/{v}/t0{j}.wav"
    nvp = lambda v, t, i: ROOT / f"data/snv_e1nv/{v}/{t}_{i}.wav"
    cache: dict = {}

    def ru(p: Path) -> dict:
        if p not in cache:
            cache[p] = PE.raw_utt(lw(p))
        return cache[p]
    tab = lambda t: [TYPES[(TYPES.index(t) + d) % len(TYPES)] for d in range(3)]
    ref_nv = {(v, t): wl6(np.concatenate([RU.lw(nvp(v, q, 0)) for q in TYPES if q not in tab(t)])) for v in F for t in TYPES}
    ref_sp = {v: ec(np.concatenate([RU.lw(e1(v, j)) for j in range(3)])) for v in F}
    print("基準を作った", len(ref_nv), flush=True)
    trials = [(m, t, F[(i * 7 + ti + 6 * q) % len(F)]) for i, m in enumerate(M) for ti, t in enumerate(TYPES) for q in range(NT)]
    sp_trials = [(m, j, F[(i * 7 + jj + 6 * q) % len(F)]) for i, m in enumerate(M) for jj, j in enumerate((3, 6)) for q in range(NT)]
    if "n" in opt:
        trials, sp_trials = trials[: int(opt["n"])], sp_trials[: int(opt["n"])]
    S = EV.System(PV.ALL["P"], EV.load_gen())
    res: dict = {"probe": "段 P175 step a: 表に音素の無い発声を足す", "k": K, "types": TYPES, "env": {k: os.environ.get(k) for k in PRODUCT_ENV}, "nv": [], "sp": [], "ref": []}
    norm = lambda v: [ru(e1(v, j)) for j in range(3)]
    for v in sorted({q[2] for q in trials} | {q[2] for q in sp_trials}):
        for m, t, vv in trials:
            if vv != v:
                continue
            for tb in ("A", "B"):
                st = S.structure(f"A|{v}", norm(v)) if tb == "A" else S.structure(f"B|{t}|{v}", norm(v) + [ru(nvp(v, q, 0)) for q in tab(t)])
                w = PV.conv(S, ru(nvp(m, t, 0)), norm(m), st, K)[0]
                e = wl6(to16(w))
                cs = {u: float(e @ ref_nv[(u, t)]) for u in F}
                res["nv"].append({"tab": tb, "m": m, "t": t, "v": v, "cos": round(cs[v], 5), "top1": int(max(cs, key=cs.get) == v), "spec": round(cs[v] - float(np.mean([x for u, x in cs.items() if u != v])), 5)})
        for m, j, vv in sp_trials:
            if vv != v:
                continue
            for tb in ("A", "B_all"):
                st = S.structure(f"A|{v}", norm(v)) if tb == "A" else S.structure(f"Ball|{v}", norm(v) + [ru(nvp(v, q, 0)) for q in TYPES])
                w = PV.conv(S, ru(e1(m, j)), norm(m), st, K)[0]
                e = ec(to16(w))
                res["sp"].append({"tab": tb, "m": m, "j": j, "v": v, "ecos": round(float(e @ ref_sp[v]), 5)})
        PV.clear(S)
        S.cache.clear() if hasattr(S, "cache") else None
        for p_ in getattr(S, "parts", []):
            p_.cache.clear()
        print(v, len(res["nv"]), len(res["sp"]), flush=True)
    for m, t, v in trials:
        for kind, y in (("src", RU.lw(nvp(m, t, 0))), ("nat", RU.lw(nvp(v, t, 0)))):
            e = wl6(y)
            cs = {u: float(e @ ref_nv[(u, t)]) for u in F}
            res["ref"].append({"kind": kind, "m": m, "t": t, "v": v, "cos": round(cs[v], 5), "top1": int(max(cs, key=cs.get) == v)})
    out = ROOT / opt.get("out", "results/snv_p175/nv.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
