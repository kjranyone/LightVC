"""段 P171(学習なし・results/snv_p171/prereg.yaml): 声を跨ぐ変換の出力が、目標の声の自然な発話の分布にどれだけ近いか(対を要らない物差し)。
検証の女声 30 声の各声 v を目標に、別の声 u = v + d(d ∈ DS・30 声の並びで)の発話 t04・t05 の元の音を k = 0 で v へ変換し、WavLM の層 6・12 の特徴(2 フレームに 1 つ)を v の自然な発話 t06〜t09 の特徴と比べる。
声ごとにフレシェ距離 fd・平均の項 mean・共分散の項 cov・分散の比 var_ratio(出力 / 自然)を出す。PCA(64)は 30 声の自然な発話で 1 度だけ当て、results/snv_p171/pca_l{6,12}.npz に保存して全ての走行で使う。
床と天井(製品の描画器で描く): copy = u の発話をそのまま描く・ceil = v の同じ番号の発話を、高さの中央値だけ u の発話に合わせて描く(p3_ff_probe.py の copy・ceil と同じ)。
系の名前は p161_eval.ALL と同じ(加えて C5F = 段 P138 の製品・どちらにも無い名前は results の 1 組の回路に門と錨を付けた単体の系)。環境変数が無いときの既定は製品の環境(PRODUCT_ENV)。使った値は出力の env に残す。
名前の後ろの @self は源を目標の声そのもの(v の t04・t05・段 P172 の分解)、@d1 は d = 1 だけ(2 本)。copy@self = v の発話をそのまま描く。
    cd training && uv run --no-sync python snv_diag/p171_xdist.py copy ceil P jTf jTf_fz jTf_xz out=results/snv_p171/xd_a.json [nv=n] [memfrac=0.15]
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

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nvoc as N
import p125_eval as PE
import p134_make as MK
import p134_rule as R
import p161_eval as PV
import snv_p1_eval as EV
import train_rvoc as TR

ROOT = EV.ROOT
LY = (6, 12)
DS = (1, 11)
SRC_J = (4, 5)
NAT_J = (6, 7, 8, 9)
PCA_DIR = ROOT / "results/snv_p171"
EXTRA = {"C5F": "ens:" + "|".join(f"snv_p133{q}_c{PV.GATE}" for q in "abe")}


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    fd = R.frechet(a, b)
    mt = float(((a.mean(0) - b.mean(0)) ** 2).sum())
    return {"fd": round(fd, 3), "mean": round(mt, 3), "cov": round(fd - mt, 3), "var_ratio": round(float(np.trace(np.cov(a, rowvar=False)) / np.trace(np.cov(b, rowvar=False))), 4)}


@torch.no_grad()
def render(gen: torch.nn.Module, u: dict, fs: float) -> np.ndarray:
    f0 = (u["f0"] * fs).astype(np.float32)
    y = u["y"]
    v = (f0 > 0).astype(np.float32)
    lf = np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32)
    cond = torch.from_numpy(np.concatenate([y[:25], lf[None], v[None], np.clip(y[25:29], 0, 1.5) * v[None]], 0))[None].to(EV.DEV)
    ex = TR.excitation(torch.from_numpy(f0)[None].to(EV.DEV), cond.shape[-1] * N.HOP, torch.Generator().manual_seed(0))
    return gen(cond, ex)[0].float().cpu().numpy()[N.DELAY:].astype(np.float32)


def fit_pca(nat: dict, save: bool) -> dict:
    from sklearn.decomposition import PCA
    out = {}
    for l in LY:
        p = PCA_DIR / f"pca_l{l}.npz"
        if p.exists():
            z = np.load(p)
            out[l] = (z["mean"], z["comp"])
            continue
        pc = PCA(64, random_state=0).fit(np.concatenate([nat[v][l] for v in nat]))
        out[l] = (pc.mean_.astype(np.float32), pc.components_.astype(np.float32))
        if save:
            PCA_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(p, mean=out[l][0], comp=out[l][1])
    return out


@torch.no_grad()
def main() -> int:
    tags = [x for x in sys.argv[1:] if "=" not in x]
    opt = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if "memfrac" in opt and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(opt["memfrac"]))
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    nv = int(opt.get("nv", "0"))
    tg = voices[:nv] if nv else voices
    ssl = R.Ssl()
    gen = EV.load_gen()
    lw = lambda v, j: MK.lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")
    feat = lambda w: {l: h[::2] for l, h in ssl(np.asarray(w, np.float32)).items() if l in LY}
    nat = {}
    for v in tg:
        fs = [feat(lw(v, j)) for j in NAT_J]
        nat[v] = {l: np.concatenate([f[l] for f in fs]) for l in LY}
    pca = fit_pca(nat, save=not nv)
    proj = lambda h, l: (h - pca[l][0]) @ pca[l][1].T
    natp = {v: {l: proj(nat[v][l], l) for l in LY} for v in tg}
    cache: dict = {}

    def ru(v: str, j: int) -> dict:
        if (v, j) not in cache:
            cache[(v, j)] = PE.raw_utt(lw(v, j))
        return cache[(v, j)]

    med = lambda q: float(np.median(q["f0"][q["f0"] > 0]))
    def trials(v: str, mode: str) -> list:
        if mode == "self":
            return [(v, j) for j in SRC_J]
        return [(voices[(voices.index(v) + d) % len(voices)], j) for d in ((1,) if mode == "d1" else DS) for j in SRC_J]

    res: dict = {"probe": "段 P171: 声を跨ぐ変換の出力と目標の声の自然な発話の分布の距離", "DS": DS, "SRC_J": SRC_J, "NAT_J": NAT_J, "voices": tg, "env": {k: os.environ.get(k) for k in PRODUCT_ENV}, "sys": {}}
    for tag in tags:
        name, _, mode = tag.partition("@")
        S = None if name in ("copy", "ceil") else EV.System(EXTRA.get(name) or PV.ALL.get(name) or name + PV.GATE, gen)
        rows = {}
        for v in tg:
            hs: dict = {l: [] for l in LY}
            st = None if S is None else S.structure("t" + v, [ru(v, j) for j in (0, 1, 2)])
            for u, j in trials(v, mode):
                src = ru(u, j)
                if name == "copy":
                    w = render(gen, src, 1.0)
                elif name == "ceil":
                    tv = ru(v, j)
                    w = render(gen, tv, med(src) / med(tv))
                else:
                    w = PV.conv(S, src, [ru(u, q) for q in (0, 1, 2)], st, 0.0)[0]
                h = feat(w)
                for l in LY:
                    hs[l].append(h[l])
            rows[v] = {l: stats(proj(np.concatenate(hs[l]), l), natp[v][l]) for l in LY}
            if S is not None:
                PV.clear(S)
            print(tag[:40], v, rows[v][12], flush=True)
        res["sys"][tag] = rows
        del S
        torch.cuda.empty_cache()
    out = ROOT / opt.get("out", "results/snv_p171/xd.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
