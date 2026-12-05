"""段 P129 step c の c1(学習なし): 後段の倍率を掛ける行と帯を絞った形の r_B と PESQ(検証の女声 30 声・描画器 snv_p128_y)。
事前登録 = results/snv_p129/prereg.yaml(step_c)。出力 = results/snv_p129/restrict.json・gv_gain_<形>.npy。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import p128_tex as PT
import p129_detail as PD
import p129_sampler as PS
import snv_n2c_tex as TX
import snv_p0_front as P
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
OUT = ROOT / "results/snv_p129"


def gains() -> dict:
    g = np.load(ROOT / "results/snv_p128/gv_gain.npy").astype(np.float64)
    one = np.ones_like(g)
    g13, g7, g13f = one.copy(), one.copy(), one.copy()
    g13[12:], g7[6:], g13f[12:, 2] = g[12:], g[6:], g[12:, 2]
    out = {"Gall": g, "G13": g13, "G7": g7, "G13f": g13f}
    for k, v in out.items():
        np.save(OUT / f"gv_gain_{k}.npy", v.astype(np.float32))
    return out


@torch.no_grad()
def main() -> None:
    os.environ["SNV_F0V4"] = "1"
    gens = {}
    for name, ck in PD.RCKS.items():
        os.environ["SNV_RCK"] = ck
        gens[name] = EV.load_gen()
    S = EV.Ens(PT.SYS, gens["old"])
    scale = np.load(ROOT / "results/snv_n2c/tex_scale.npy")
    G = gains()
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    _, va = T.split(voices)
    val = [v for v in va if v.startswith("ef")]
    keys = ["old|T", "old|Kfull", "new|Kfull"] + [f"new|{k}" for k in G]
    Z: dict = {k: [] for k in keys}
    Pq: dict = {k: [] for k in keys}
    for v in val:
        c = PT.cross(S, v)
        d_h = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        fh0 = d_h["f0"].astype(np.float32)
        fh = np.concatenate([fh0[:1], fh0[:-1]])
        per_t = np.concatenate([d_h["per"][:, :1], d_h["per"][:, :-1]], 1)
        y_t = T.to_y(d_h["env"], per_t, fh)
        n = min(c["ys"][0].shape[-1], y_t.shape[1], len(fh), c["tc"]["y"].shape[1])
        f0 = fh[:n]
        tn = y_t[:29, :n].astype(np.float32)
        kn = (sum(c["ys"]) / 3)[0, :, :n].cpu().numpy().astype(np.float32)
        arms = {"old|T": tn, "old|Kfull": kn, "new|Kfull": kn} | {f"new|{k}": np.concatenate([kn[:1], PT.regain(kn[1:25], c["m"], g), kn[25:]], 0) for k, g in G.items()}
        vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
        lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
        x = c["x_tgt"][: n * P.H]
        st_x = TX.tex_stats(PT.to16(x))
        for key, yn in arms.items():
            gen = gens[key.split("|")[0]]
            ym = torch.from_numpy(yn.astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(f0)[None].to(EV.DEV), None), np.float32)
            Z[key].append((TX.tex_stats(PT.to16(w[: n * P.H])) - st_x) / scale)
            Pq[key].append(PE.wb_pesq_opt(x, w))
        print(v, {k: round(Pq[k][-1], 2) for k in keys}, flush=True)
    Z = {k: np.stack(z, 0) for k, z in Z.items()}
    rng = np.random.default_rng(0)
    bidx = [rng.integers(0, len(val), len(val)) for _ in range(2000)]
    base = np.array(Pq["old|Kfull"])
    res = {}
    for k in keys[2:]:
        bs = [PS.r_b(Z, k, i) for i in bidx]
        res[k] = {"r_B": round(PS.r_b(Z, k, np.arange(len(val))), 4), "r_B_ci95": [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)],
                  "pesq": round(float(np.mean(Pq[k])), 4), "pesq_minus_base": round(float((np.array(Pq[k]) - base).mean()), 4),
                  "B": {g: round(float(np.abs(Z[k][:, sl].mean(0)).mean()), 4) for g, sl in TX.GROUPS.items()}}
        print("SUM", k, json.dumps(res[k]), flush=True)
    (OUT / "restrict.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
