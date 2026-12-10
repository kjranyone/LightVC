"""段 P153 step b の道具(results/snv_p153/prereg.yaml): 升の選びの重み m_c を、波形でなく製品の前段の升の上で掛ける(製品の形・先読みを足さない)。
包絡 y と周期性 = 前段の門の重みと掛け合わせて features_with_mask へ(m = m_門 × m_c)・固定の窓の包絡 yc と短い窓の c0(c0_20)= 帯の通過の比 √((m_c² ⊙ P)·fb / P·fb) を mel の帯の振幅に掛ける。高さと有声と門は元の波形のまま。
重み: O = 当てる先 S を知る理想の比(p153_eval の O と同じ格子)・A<百分率> = 理想の比をパワーで恒等との間に寄せた形(1 − a(1 − m²))・C / U = 学んだ推定器(登録の t00〜t02 の ĉ)・Uy / Uc = 学んだ重みを包絡 y と周期性だけ / 固定の窓の包絡だけに掛ける(診断)。登録の発話も同じ形で通す。出力は results/snv_p134/wav/K144_153<重み>F_<源>。
    cd training && SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f uv run --no-sync python snv_diag/p153_feat.py masks=O[,C:results/snv_p153_c/last.pt] [srcs=X]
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
import snv_cmask as CM
import snv_d5_chain as CH
import train_snv_p153_mask as PM

EV, PE, T, ROOT = MK.EV, MK.PE, MK.T, MK.ROOT
SRC = {"X": ROOT / "data/snv_p_wav_x16/e1", "CH": ROOT / "results/diag_p151_px1a/parts/CH", "SELF": ROOT / "data/snv_e1"}
CLEAN = {"X": ROOT / "results/diag_p151_px1a/parts/WRA", "CH": ROOT / "data/snv_e1"}
NAMES = ("t00", "t01", "t02", "t05")
CHECKED: list = []
CM.install()


def self_test() -> None:
    CM.self_test(PM.read(ROOT / "data/snv_e1/ef000/t00.wav"))
    print("self test ok(重み 1 で固定の窓の包絡が元と同じ・重みの外は 1 bit 同じ)", flush=True)


def oracle_mask(v: str, sk: str, n: str, x: np.ndarray, man: dict) -> torch.Tensor:
    cl = PM.read(CLEAN[sk] / v / f"{n}.wav")
    _, S = PM.chain_split(cl, man[v]["room"], np.random.default_rng(CH.seed_of(f"p16|{v}|e1|{n}")))
    Tn = min(len(x), len(S)) // PM.H
    Xs = PM.stft_l(torch.from_numpy(x[: Tn * PM.H].astype(np.float64)))
    Ss = PM.stft_l(torch.from_numpy(S[: Tn * PM.H].astype(np.float64)))
    return (Ss.abs() / (Xs.abs() + 1e-12)).clamp(0.0, 1.0)


@torch.no_grad()
def main() -> None:
    assert os.environ.get("SNV_F0V5") and os.environ.get("SNV_F0V5_VETO"), "製品の前段 v5_veto の環境変数が要る"
    self_test()
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    masks = {}
    for q in opt["masks"].split(","):
        k, _, p = q.partition(":")
        masks[k] = PM.load_net(ROOT / p, EV.DEV) if p else None
    srcs = opt.get("srcs", "X").split(",")
    man = json.loads((ROOT / "data/snv_p_wav_x16/manifest.json").read_text())["voices"]
    gen = EV.load_gen()
    S = EV.Ens(MK.SYS["k144"], gen)
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    nv = int(os.environ.get("NV", "0"))
    val = val[:nv] if nv else val
    med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
    stats: dict = {}
    for v in val:
        if all((MK.OUT / f"K144_153{mk}F_{sk}" / f"{v}.wav").exists() for mk in masks for sk in srcs):
            print("skip", v, flush=True)
            continue
        refs = [PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        st = S.structure("t" + v, refs)
        for sk in srcs:
            xs = {n: PM.read(SRC[sk] / v / f"{n}.wav") for n in NAMES}
            c = PM.sess_stats([PM.front_np(xs[n][: (len(xs[n]) // PM.H) * PM.H]) for n in NAMES[:3]])
            for mk, M in masks.items():
                hs = {}
                ie = next(i for i, p in enumerate(S.parts) if p.envc)
                for n in NAMES:
                    if M is None:
                        mc = oracle_mask(v, sk, n, xs[n], man)
                        if mk.startswith("A"):
                            mc = (1.0 - int(mk[1:]) / 100.0 * (1.0 - mc.double().pow(2))).sqrt()
                    else:
                        mc = PM.predict(M, xs[n], c, EV.DEV)
                    h = PE.raw_utt(MK.lw(SRC[sk] / v / f"{n}.wav"))
                    with CM.active(mc, {"Uy": "y", "Uc": "yc"}.get(mk)):
                        f = S.parts[ie].prep(h)
                        if not CHECKED:
                            CHECKED.append(1)
                            f0 = S.parts[(ie + 1) % len(S.parts)].prep(dict(h))
                            assert set(f0) | {"yc"} == set(f) and all(np.array_equal(np.asarray(f0[k]), np.asarray(f[k])) for k in f0), "組ごとの前段の出力が違う(共有できない)"
                    for i, p in enumerate(S.parts):
                        p.pcache[id(h)] = (h, f if p.envc else {k: q for k, q in f.items() if k != "yc"})
                    hs[n] = h
                enr = [hs[n] for n in NAMES[:3]]
                k_st = float(12.0 * np.log2(med(refs) / med([S.parts[0].prep(q) for q in enr])))
                MK.wr(f"K144_153{mk}F_{sk}", v, S.convert(hs["t05"], enr, st, k_st))
                stats.setdefault(f"{mk}_{sk}", []).append(k_st)
                print(f"K144_153{mk}F_{sk}", v, round(k_st, 2), flush=True)
                for p in S.parts:
                    p.pcache.clear()
                    p.scache.clear()
    (MK.OUT / f"meta_k153f_{''.join(masks)}_{''.join(srcs)}.json").write_text(json.dumps({"voices": val, "masks": opt["masks"], "srcs": srcs, "k_st_mean": {k: round(float(np.mean(q)), 3) for k, q in stats.items()}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
