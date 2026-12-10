"""段 P173 step a(学習なし・results/snv_p173/prereg.yaml): 内容の級ごとの構造の入れ替えは、源の声の手がかりをどれだけ外すか。
女声 24 声の ff の 432 試行(段 P3 の p3_ff_probe.py と同じ組・u の j 3〜8 → v・k = 0)で、学習なしの系を描いて ECAPA + LDA の 24 声中の 1 位を取る。
級 = 声ごとに登録(j 0〜2)の有声のフレームの平均と標準偏差で包絡 1〜24 行を正規化し、24 声で当てた k-means(K 個・種 0)の番号。
声 x の級 c の平均 m_x(c)・標準偏差 s_x(c) は登録の有声のフレームから(数が少ない級は全声の級の偏りへ縮める・κ = 10)。
系(全て u の高さのまま・包絡 0 行と周期性は元のまま・有声のフレームの 1〜24 行だけを替える):
  copy = u をそのまま・ceil = v の同じ番号の発話を u の高さの中央値で(p3_ff_probe と同じ)
  env1 = y + (v の有声の平均 − u の有声の平均)(周辺の 1 次)
  cls = y − m_u(c) + m_v(c)(級ごとの 1 次)・cls2 = (y − m_u(c)) · s_v(c) / s_u(c) + m_v(c)(級ごとの 2 次・比は 0.5〜2 に切る)
    cd training && uv run --no-sync python snv_diag/p173_swap.py copy ceil env1 cls cls2 out=results/snv_p173/swap.json [K=32] [n=8]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PRODUCT_ENV = {"SNV_RCK": "results/snv_p123_s/snap/ema_20k.pt", "SNV_ESM": "1", "SNV_WIN_CAP_MS": "7.5", "SNV_W_YIN": "600", "SNV_TAU_UV": "500", "SNV_F0V4": "1",
               "SNV_F0V5": "results/snv_p133_t5/last.pt", "SNV_F0V5_VETO": "1", "SNV_GATE_IF0": "none", "SNV_FEAT": "data/snv_p_feat_v5t5f", "SNV_ENVC": "1"}
for _k, _v in PRODUCT_ENV.items():
    os.environ.setdefault(_k, _v)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nvoc as N
import snv_p1_eval as EV
import train_rvoc as TR

ROOT = EV.ROOT
DEV = EV.DEV
LO, HI = 1, 25
KAPPA = 10.0


def vox(u: dict) -> np.ndarray:
    return u["y"][LO:HI, u["v"] > 0]


class Classes:
    def __init__(self, trefs: dict, K: int) -> None:
        from sklearn.cluster import KMeans
        self.mu = {v: np.concatenate([vox(r) for r in rs], 1).mean(1) for v, rs in trefs.items()}
        self.sd = {v: np.concatenate([vox(r) for r in rs], 1).std(1) + 1e-3 for v, rs in trefs.items()}
        z = np.concatenate([((np.concatenate([vox(r) for r in rs], 1) - self.mu[v][:, None]) / self.sd[v][:, None]).T for v, rs in trefs.items()])
        self.km = KMeans(K, n_init=4, random_state=0).fit(z.astype(np.float64))
        self.K = K
        lab = {v: self.label(v, np.concatenate([vox(r) for r in rs], 1)) for v, rs in trefs.items()}
        raw = {v: np.concatenate([vox(r) for r in rs], 1) for v, rs in trefs.items()}
        off = {v: np.stack([raw[v][:, lab[v] == c].mean(1) - self.mu[v] if (lab[v] == c).sum() > 0 else np.zeros(HI - LO) for c in range(K)]) for v in trefs}
        cnt = {v: np.array([(lab[v] == c).sum() for c in range(K)], float) for v in trefs}
        g = np.stack([off[v] for v in trefs]).mean(0)
        sdc = {v: np.stack([raw[v][:, lab[v] == c].std(1) if (lab[v] == c).sum() > 1 else self.sd[v] for c in range(K)]) for v in trefs}
        gs = np.stack([sdc[v] / self.sd[v][None] for v in trefs]).mean(0)
        self.m = {v: self.mu[v][None] + (cnt[v][:, None] * off[v] + KAPPA * g) / (cnt[v][:, None] + KAPPA) for v in trefs}
        self.s = {v: (cnt[v][:, None] * sdc[v] + KAPPA * gs * self.sd[v][None]) / (cnt[v][:, None] + KAPPA) for v in trefs}
        self.cnt = cnt

    def label(self, v: str, x: np.ndarray) -> np.ndarray:
        return self.km.predict(((x - self.mu[v][:, None]) / self.sd[v][:, None]).T.astype(np.float64))

    def swap(self, u: dict, src: str, tgt: str, mode: str) -> dict:
        y = u["y"].copy()
        vm = u["v"] > 0
        x = y[LO:HI, vm]
        if mode == "env1":
            x = x + (self.mu[tgt] - self.mu[src])[:, None]
        else:
            c = self.label(src, x)
            if mode == "cls":
                x = x - self.m[src][c].T + self.m[tgt][c].T
            else:
                r = np.clip(self.s[tgt][c] / self.s[src][c], 0.5, 2.0).T
                x = (x - self.m[src][c].T) * r + self.m[tgt][c].T
        y[LO:HI, vm] = x
        return u | {"y": y.astype(np.float32)}


def main() -> int:
    tags = [x for x in sys.argv[1:] if "=" not in x]
    opt = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    from snv_a0_measure import load, to16
    from snv_a0b_measure import proj
    from snv_n0_measure import trim
    from speechbrain.inference.speaker import EncoderClassifier
    gen = EV.load_gen()
    ec = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ROOT / "training/hf_models/spkrec-ecapa"), run_opts={"device": DEV})
    Tz = np.load(ROOT / "data/snv_e1_feat/ecapa_lda_T.npz")
    Tt = (Tz["mu"], Tz["scalings"])

    def emb(w16: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            e = ec.encode_batch(torch.from_numpy(w16).float()[None].to(DEV)).reshape(-1)
        return proj(torch.nn.functional.normalize(e, dim=0).cpu().numpy(), Tt)

    w16 = lambda w: to16(w.astype(np.float64), EV.SR).astype(np.float32)
    lw = lambda p: to16(*load(p)).astype(np.float32)
    tgts = json.loads((EV.A1 / "convert_meta.json").read_text())["targets"]
    Et = {v: emb(np.concatenate([lw(EV.A0 / f"wav/{v}_{j}.wav") for j in (0, 1, 2)])) for v in tgts}
    top = lambda e: max(tgts, key=lambda u: float(e @ Et[u]))

    def score3(e: np.ndarray, u: str, v: str) -> dict:
        sc = {t: float(e @ Et[t]) for t in tgts}
        return {"sv": round(sc[v], 5), "su": round(sc[u], 5), "so": round(float(np.mean([x for t, x in sc.items() if t not in (u, v)])), 5)}
    trefs = {v: [EV.utt(f"a0/{v}_{j}") for j in (0, 1, 2)] for v in tgts}
    js = [int(x) for x in opt.get("js", "3,4,5,6,7,8").split(",")]
    play = {(v, j): EV.utt(f"a0/{v}_{j}") for v in tgts for j in js}
    pairs = [(tgts[(i + d) % len(tgts)], v, j) for i, v in enumerate(tgts) for d in (1, 8, 15) for j in js]
    if "n" in opt:
        pairs = pairs[:int(opt["n"])]
    K = int(opt.get("K", "32"))
    CL = Classes(trefs, K)
    print("classes K", K, "登録の級ごとのフレーム数の中央値", float(np.median(np.concatenate(list(CL.cnt.values())))), "最小", float(np.min(np.concatenate(list(CL.cnt.values())))), flush=True)

    @torch.no_grad()
    def render(y: np.ndarray, f0: np.ndarray) -> np.ndarray:
        v = (f0 > 0).astype(np.float32)
        lf = np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32)
        cond = torch.from_numpy(np.concatenate([y[:25], lf[None], v[None], np.clip(y[25:29], 0, 1.5) * v[None]], 0))[None].to(DEV)
        ex = TR.excitation(torch.from_numpy(f0.astype(np.float32))[None].to(DEV), cond.shape[-1] * N.HOP, torch.Generator().manual_seed(0))
        return gen(cond, ex)[0].cpu().numpy()[N.DELAY:].astype(np.float32)

    med = lambda x: float(np.median(x["f0"][x["f0"] > 0]))
    res: dict = {"probe": "段 P173 step a: 内容の級ごとの構造の入れ替えが源の声の手がかりをどれだけ外すか", "K": K, "pairs": len(pairs), "js": js, "env": {k: os.environ.get(k) for k in PRODUCT_ENV}, "systems": {}, "trials": {}}
    for tag in tags:
        hit, src, scs = [], [], []
        for u, v, j in pairs:
            pu, pv = play[(u, j)], play[(v, j)]
            if tag == "copy":
                w = render(pu["y"], pu["f0"])
            elif tag == "ceil":
                w = render(pv["y"], pv["f0"] * (med(pu) / med(pv)))
            else:
                w = render(CL.swap(pu, u, v, tag)["y"], pu["f0"])
            e = emb(trim(w16(w)))
            t1 = top(e)
            hit.append(t1 == v), src.append(t1 == u), scs.append(score3(e, u, v))
        row = {"M_FF": round(float(np.mean(hit)), 4), "src_FF": round(float(np.mean(src)), 4), "other": round(1 - float(np.mean(hit)) - float(np.mean(src)), 4)}
        res["systems"][tag] = row
        res["trials"][tag] = [{"u": u, "v": v, "j": j, "hit": int(h), "src": int(c)} | q for (u, v, j), h, c, q in zip(pairs, hit, src, scs)]
        print(tag, json.dumps(row), flush=True)
    out = ROOT / opt.get("out", "results/snv_p173/swap.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
