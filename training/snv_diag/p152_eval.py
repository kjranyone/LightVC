"""段 P152(results/snv_p152/prereg.yaml): 経路の除去網を製品 K64 の前段の後・符号の前に差し込み、学び直さずに変換する(包絡 y・yc の 0〜24 行だけを替え、高さ・有声・周期性・門は前段のまま)。
源 3 通り(X = 版 x16・CH = 鎖だけ・SELF = 元の声)× 網 2 つ(C = 登録で条件づけ・U = 条件なし)。登録の発話(t00〜t02)も同じ網に通す(符号の白色化の統計も除去後の包絡で取る)。
出力は results/snv_p134/wav/K152{C,U}_{X,CH,SELF}。
    cd training && SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f uv run --no-sync python snv_diag/p152_eval.py nets=C:results/snv_p152_c/last.pt,U:results/snv_p152_u/last.pt [srcs=X,CH,SELF]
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

import p134_make as MK
import train_snv_p152_inv as INV

EV, PE, T, ROOT = MK.EV, MK.PE, MK.T, MK.ROOT
SRC = {"X": ROOT / "data/snv_p_wav_x16/e1", "CH": ROOT / "results/diag_p151_px1a/parts/CH", "SELF": ROOT / "data/snv_e1"}
NAMES = ("t00", "t01", "t02", "t05")


@torch.no_grad()
def main() -> None:
    assert os.environ.get("SNV_F0V5") and os.environ.get("SNV_F0V5_VETO"), "製品の前段 v5_veto の環境変数が要る"
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    nets = {k: INV.load_net(ROOT / p, EV.DEV) for k, p in (q.split(":") for q in opt["nets"].split(","))}
    srcs = opt.get("srcs", "X,CH,SELF").split(",")
    gen = EV.load_gen()
    S = EV.Ens(MK.SYS["k144"], gen)
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    nv = int(os.environ.get("NV", "0"))
    val = val[:nv] if nv else val
    med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
    stats: dict = {}
    checked = False
    for v in val:
        if all((MK.OUT / f"K152{nk}_{sk}" / f"{v}.wav").exists() for nk in nets for sk in srcs) and os.environ.get("P152_SKIP", "1") == "1":
            print("skip", v, flush=True)
            continue
        refs = [PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        st = S.structure("t" + v, refs)
        for sk in srcs:
            us = {n: PE.raw_utt(MK.lw(SRC[sk] / v / f"{n}.wav")) for n in NAMES}
            ie = next(i for i, p in enumerate(S.parts) if p.envc)
            fp = {}
            for n in NAMES:
                fe = S.parts[ie].prep(us[n])
                fp[n] = [fe if i == ie else ({k: q for k, q in fe.items() if k != "yc"} if not p.envc else fe) for i, p in enumerate(S.parts)]
                if not checked:
                    checked = True
                    f0 = S.parts[0].prep(dict(us[n]))
                    assert set(f0) == set(fp[n][0]) and all(np.array_equal(np.asarray(f0[k]), np.asarray(fp[n][0][k])) for k in f0), "組ごとの前段の出力が違う(共有できない)"
            fs = {}
            for n in NAMES:
                fy = [f for f in fp[n] if "yc" in f]
                assert fy, "固定の窓の包絡 yc を読む組が無い"
                assert all(np.array_equal(f["y"], fp[n][0]["y"]) for f in fp[n]), "組ごとに前段の包絡が違う"
                fs[n] = fp[n][0] | {"yc": fy[0]["yc"]}
            s_hat = INV.sess([INV.frames(fs[n]["y"], fs[n]["yc"], fs[n]["v"]) for n in NAMES[:3]])
            for nk, net in nets.items():
                hs = {}
                for n in NAMES:
                    y2, yc2 = INV.apply_inv(net, fs[n]["y"], fs[n]["yc"], fs[n]["v"], s_hat, EV.DEV)
                    h = dict(us[n])
                    for p, f in zip(S.parts, fp[n]):
                        p.pcache[id(h)] = (h, f | {"y": y2} | ({"yc": np.concatenate([yc2[:25], f["yc"][25:]], 0)} if "yc" in f else {}))
                    hs[n] = h
                    if n == "t05":
                        stats.setdefault(f"{nk}_{sk}", []).append(float(np.abs(y2[:25] - fs[n]["y"][:25]).mean()))
                enr = [hs[n] for n in NAMES[:3]]
                k_st = float(12.0 * np.log2(med(refs) / med([S.parts[0].prep(q) for q in enr])))
                MK.wr(f"K152{nk}_{sk}", v, S.convert(hs["t05"], enr, st, k_st))
                print(f"K152{nk}_{sk}", v, round(k_st, 2), round(stats[f"{nk}_{sk}"][-1], 4), flush=True)
            for p in S.parts:
                p.pcache.clear()
                p.scache.clear()
    (MK.OUT / "meta_k152.json").write_text(json.dumps({"voices": val, "sys": MK.SYS["k144"], "nets": opt["nets"], "srcs": srcs, "mean_abs_change_y": {k: round(float(np.mean(q)), 4) for k, q in stats.items()}, "env": {k: os.environ.get(k, "") for k in ("SNV_RCK", "SNV_F0V5", "SNV_FEAT", "SNV_GATE_IF0")}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
