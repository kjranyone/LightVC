"""段 P128 step c の条件: 擬似の操作者の版 x16 を製品 K3G-v4 の回路(3 組の平均)で元の声へ変換した出力 Y(29 行)を data/snv_p128_y に書く。
既定は速い経路 = 保存済みの前段 v4 の特徴(data/snv_p_feat_x16_v4)を直接読み、門と錨の差し替えを通さない(澄んだ版では門がほぼ開かない。製品の経路との差は results/snv_p128/prereg.yaml の追記に記録)。
gate=1 で製品の経路(門つき・波形から前段を読み直す・1 声 60 秒)。
描画器 snv_p128_y の学習で、条件の包絡と周期性をこの Y に差し替える(高さは教師・教師の音は澄んだ元の声)。
参照と登録は、変換する発話を含まない 3 本(t00〜t02。変換する発話が t00〜t02 のときは t03〜t05)。高さは版の中央値を元の声の中央値へ合わせる。
    cd training && SNV_ESM=1 SNV_ENVC=1 SNV_WF16=1 SNV_KV16=1 SNV_FEAT=data/snv_p_feat_v4 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 \
        SNV_RCK=results/snv_p123_s/snap/ema_20k.pt SNV_F0V4=1 SNV_GUARD=1 uv run --no-sync python snv_p128_ycond.py <shard> <n_shard> [limit=N] [out=data/...] [xf=data/...] [mem=a,b,e の回路]
段 P176 step c(製品 C5F-K64): SNV_FEAT=data/snv_p_feat_v5 ... snv_p128_ycond.py 0 1 out=data/snv_p176_y xf=data/snv_p_feat_x16_v5 mem=snv_p144a_c,snv_p144b_c,snv_p144e_c
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
OUT = ROOT / "data/snv_p128_y"
XF = ROOT / "data/snv_p_feat_x16_v4"
XW = ROOT / "data/snv_p_wav_x16"
G = "+mask:snv_p126_gate_i80+fb:anch"
MEM = ("snv_p125a_c", "snv_p125b_c", "snv_p125e_c")
SETS = ((0, 1, 2), (3, 4, 5))


def med(us: list[dict]) -> float:
    return float(np.median(np.concatenate([u["f0"][u["f0"] > 0] for u in us])))


@torch.no_grad()
def main() -> int:
    shard, n_shard = int(sys.argv[1]), int(sys.argv[2])
    opt = dict(a.split("=", 1) for a in sys.argv[3:])
    os.environ["SNV_F0V4"] = "1"
    gate = opt.get("gate") == "1"
    global OUT, XF
    OUT = ROOT / opt.get("out", "data/snv_p128_y")
    XF = ROOT / opt.get("xf", "data/snv_p_feat_x16_v4")
    mem = tuple(opt["mem"].split(",")) if "mem" in opt else MEM
    S = EV.Ens("ens:" + "|".join(f"{t}{G if gate else ''}" for t in mem), EV.load_gen())
    print("out", OUT, "xf", XF, "mem", mem, "feat", T.FEAT, flush=True)
    voices = sorted(p.name for p in (T.FEAT / "e1").iterdir() if p.is_dir())[shard::n_shard]
    if "limit" in opt:
        voices = voices[: int(opt["limit"])]
    t0, done = time.time(), 0
    for vi, v in enumerate(voices):
        tgt = lambda j: T.load_utt(T.FEAT / f"e1/{v}/t0{j}.npz")
        opx = lambda rel: T.load_utt(XF / f"{rel}.npz") | ({"wav_path": str(XW / f"{rel}.wav")} if gate else {})
        if not all((XF / f"e1/{v}/t0{j}.npz").exists() and (T.FEAT / f"e1/{v}/t0{j}.npz").exists() for j in range(6)):
            print("skip", v, flush=True)
            continue
        ctx = []
        for ss in SETS:
            refs, enr = [tgt(j) for j in ss], [opx(f"e1/{v}/t0{j}") for j in ss]
            ctx.append((S.structure(f"{v}|{ss[0]}", refs), enr, 12.0 * float(np.log2(med(refs) / med([S.prep(q) for q in enr])))))
        jobs = [(f"e1/{v}/t0{j}", 1 if j in SETS[0] else 0) for j in range(10)]
        jobs += [(f"e1nv/{v}/{p.stem}", 0) for p in sorted((XF / "e1nv" / v).glob("*.npz"))] if (XF / "e1nv" / v).exists() else []
        for rel, ci in jobs:
            o = OUT / f"{rel}.npz"
            if o.exists() or not (XF / f"{rel}.npz").exists() or (gate and not (XW / f"{rel}.wav").exists()):
                continue
            st, enr, k = ctx[ci]
            u = opx(rel)
            yo = sum(p.convert(u, enr, s, k, with_y=True, draw=False)[1][:, :29].float() for p, s in zip(S.parts, st)) / len(S.parts)
            o.parent.mkdir(parents=True, exist_ok=True)
            tmp = o.with_suffix(".tmp.npz")
            np.savez(tmp, y=yo[0].cpu().numpy().astype(np.float16), k=np.float32(k))
            tmp.rename(o)
            done += 1
        for p in S.parts:
            p.pcache.clear()
            p.scache.clear()
            p.cache.clear()
        if vi % 10 == 0:
            print(vi, len(voices), v, done, round(time.time() - t0, 1), flush=True)
    print("done", done, round(time.time() - t0, 1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
