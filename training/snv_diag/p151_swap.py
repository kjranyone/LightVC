"""段 P151 step d(results/diag_p151_px1a/prereg.yaml の step_d・記録・学習なし): 製品 K64 の前段の出力を「前段の読み」と「包絡」に分け、鎖を掛けた入力(parts/CH)と元の声の間で 1 群だけ差し替えて変換する。
    CHF = 鎖の入力の包絡 + 元の声の前段の読み・CHE = 元の声の包絡 + 鎖の入力の前段の読み(源と登録の発話の両方)。出力は results/snv_p134/wav/K144_CHF・K144_CHE。
    cd training && SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f uv run --no-sync python snv_diag/p151_swap.py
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

EV, PE, T, ROOT = MK.EV, MK.PE, MK.T, MK.ROOT
FRONT = ("f0", "lf", "v", "vs", "vn", "ap", "f0_voc", "gate", "gate_p", "gate_open")
CHD = ROOT / "results/diag_p151_px1a/parts/CH"


def hybrid(S: EV.Ens, env_u: dict, front_u: dict) -> dict:
    h = dict(env_u)
    for p in S.parts:
        fe, ff = p.prep(env_u), p.prep(front_u)
        assert fe["y"].shape == ff["y"].shape, (fe["y"].shape, ff["y"].shape)
        p.pcache[id(h)] = (h, fe | {k: ff[k] for k in FRONT if k in ff})
    return h


@torch.no_grad()
def main() -> None:
    assert os.environ.get("SNV_F0V5") and os.environ.get("SNV_F0V5_VETO"), "製品の前段 v5_veto の環境変数が要る"
    gen = EV.load_gen()
    S = EV.Ens(MK.SYS["k144"], gen)
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    nv = int(os.environ.get("NV", "0"))
    val = val[:nv] if nv else val
    med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
    for v in val:
        refs = [PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        st = S.structure("t" + v, refs)
        cl = {n: PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/{n}.wav")) for n in ("t00", "t01", "t02", "t05")}
        ch = {n: PE.raw_utt(MK.lw(CHD / v / f"{n}.wav")) for n in ("t00", "t01", "t02", "t05")}
        for tag, env_d, front_d in (("K144_CHF", ch, cl), ("K144_CHE", cl, ch)):
            hs = {n: hybrid(S, env_d[n], front_d[n]) for n in env_d}
            enr = [hs[n] for n in ("t00", "t01", "t02")]
            k_st = float(12.0 * np.log2(med(refs) / med([S.parts[0].prep(q) for q in enr])))
            MK.wr(tag, v, S.convert(hs["t05"], enr, st, k_st))
            print(tag, v, round(k_st, 2), flush=True)
        for p in S.parts:
            p.pcache.clear()
            p.scache.clear()
    (MK.OUT / "meta_k151_swap.json").write_text(json.dumps({"voices": val, "sys": MK.SYS["k144"], "front_keys": FRONT, "env": {k: os.environ.get(k, "") for k in ("SNV_RCK", "SNV_F0V5", "SNV_FEAT", "SNV_GATE_IF0")}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
