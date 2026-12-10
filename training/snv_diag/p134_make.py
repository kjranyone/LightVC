"""段 P134 step a の材料: 検証の女声 30 声・発話 t05 の正解つきの対で、元の音 N・別の発話 N2・教師の読みの写し T・製品の前段の写し F・製品の変換 K(arm=base)、段 P129 の候補 K129(arm=k129)、段 P133 の候補 K133(arm=k133)を 48 kHz の wav に書く。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p134_make.py arm=base
    cd training && SNV_GUARD=1 SNV_DEV=cuda SNV_YGV=results/snv_p128/gv_gain.npy SNV_RCK=results/snv_p128_y/snap/ema_20k.pt uv run --no-sync python snv_diag/p134_make.py arm=k129
    cd training && SNV_GUARD=1 SNV_DEV=cuda SNV_FEAT=data/snv_p_feat_v5 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none uv run --no-sync python snv_diag/p134_make.py arm=k133
"""
from __future__ import annotations

import os

os.environ.setdefault("SNV_WIN_CAP_MS", "7.5")
os.environ.setdefault("SNV_W_YIN", "600")
os.environ.setdefault("SNV_TAU_UV", "500")
os.environ.setdefault("SNV_ENVC", "1")
os.environ.setdefault("SNV_ESM", "1")
os.environ.setdefault("SNV_WF16", "1")
os.environ.setdefault("SNV_KV16", "1")
os.environ.setdefault("SNV_FEAT", "data/snv_p_feat_v4")
os.environ.setdefault("SNV_RCK", "results/snv_p123_s/snap/ema_20k.pt")
os.environ["SNV_F0V4"] = "1"

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import snv_p0_front as P
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
OUT = ROOT / "results/snv_p134/wav"
G = "+mask:snv_p126_gate_i80+fb:anch"
SYS = {"base": "ens:" + "|".join(f"snv_p125{q}_c{G}" for q in "abe"), "k129": "ens:" + "|".join(f"snv_p125{q}_c{G}" for q in "abe"), "k133": "ens:" + "|".join(f"snv_p133{q}_c{G}" for q in "abe"), "k138c": "ens:" + "|".join(f"snv_p133{q}_c{G}" for q in "abe"), "k138f": "ens:" + "|".join(f"snv_p133{q}_c{G}" for q in "abe"), "k138r": "ens:" + "|".join(f"snv_p138{q}_c{G}" for q in "abe"), **{f"k142_{m}": "ens:" + "|".join(f"snv_p133{q}_c{G}" for q in m) for m in ("a", "b", "e", "ae", "ab", "be", "abe")}, "k143_k64a": f"ens:diag_p143_k64a_c{G}", "k144": "ens:" + "|".join(f"snv_p144{q}_c{G}" for q in "abe"), "k145": "ens:" + "|".join(f"snv_p145{q}_c{G}" for q in "abe"), **{f"k146_{r}": "ens:" + "|".join(f"snv_p144{q}_c{G}" for q in "abe") for r in ("r2c", "r3", "r6", "r9")}}
SYS |= {"k151_a": f"ens:snv_p144a_c{G}", "k151_px1a": f"ens:diag_p151_px1a_c{G}"}
SYS |= {"k150_64": "ens:" + "|".join(f"{t}{G}" for t in ("snv_p144a_c", "snv_p150b_c", "snv_p144e_c")), "k150_128": "ens:" + "|".join(f"{t}{G}" for t in ("snv_p145a_c", "snv_p150b128_c", "snv_p145e_c"))}
SYS |= {"k155": "ens:" + "|".join(f"snv_p155{q}_c{G}" for q in "abe")}
SYS |= {"k157": "ens:" + "|".join(f"snv_p157{q}_c{G}" for q in "abe"), "k157k": "ens:" + "|".join(f"snv_p157{q}_k{G}" for q in "abe")}
SYS |= {"k156": "ens:" + "|".join(f"snv_p156{q}_c{G}" for q in "abe"), "k156k": "ens:" + "|".join(f"snv_p156{q}_k{G}" for q in "abe")}
SYS |= {"k154c": "ens:" + "|".join(f"snv_p154{q}_c+mask:snv_p126_gate_i80+cm:snv_p153_u+fb:anch" for q in "abe"), "k154k": "ens:" + "|".join(f"snv_p154{q}_k{G}" for q in "abe")}
REFSPEC = {"k146_r2c": ((0, 1), 5.0), "k146_r6": ((0, 1, 2, 3, 4, 6), 0.0), "k146_r9": ((0, 1, 2, 3, 4, 6, 7, 8, 9), 0.0)}


def lw(p: Path) -> np.ndarray:
    return librosa.load(str(p), sr=EV.SR, mono=True)[0].astype(np.float32)


def wr(arm: str, v: str, w: np.ndarray) -> None:
    (OUT / arm).mkdir(parents=True, exist_ok=True)
    sf.write(OUT / arm / f"{v}.wav", np.clip(np.asarray(w, np.float32), -0.99, 0.99), EV.SR, subtype="PCM_16")


@torch.no_grad()
def main(arm: str) -> None:
    assert (arm in ("k133", "k138c", "k138f", "k138r") or arm.startswith(("k142_", "k143_", "k144", "k145", "k146", "k150", "k151", "k154", "k155", "k156", "k157"))) == bool(os.environ.get("SNV_F0V5")) and (arm in ("k138f", "k138r") or arm.startswith(("k142_", "k143_", "k144", "k145", "k146", "k150", "k151", "k154", "k155", "k156", "k157"))) == bool(os.environ.get("SNV_F0V5_VETO")) and (arm == "k129") == bool(os.environ.get("SNV_YGV")), "腕と環境変数が合わない"
    gen = EV.load_gen()
    S = EV.Ens(SYS[arm], gen)
    d480 = getattr(gen, "delay", 240) == 480
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    nv = int(os.environ.get("NV", "0"))
    val = val[:nv] if nv else val
    for v in val:
        rj, rs = REFSPEC.get(arm, ((0, 1, 2), 0.0))
        refs = [PE.raw_utt(lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")[: int(rs * EV.SR) if rs else None]) for j in rj]
        st = S.structure("t" + v, refs)
        sd = os.environ.get("P134_SRC") or ("data/snv_e1" if os.environ.get("P134_SELF") else "data/snv_p_wav_x16/e1")
        u = PE.raw_utt(lw(ROOT / f"{sd}/{v}/t05.wav"))
        enr = [PE.raw_utt(lw(ROOT / f"{sd}/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
        r3 = refs if rj == (0, 1, 2) and not rs else [PE.raw_utt(lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        k_st = float(12.0 * np.log2(med(r3) / med([S.parts[0].prep(q) for q in enr])))
        wr({"base": "K", "k129": "K129", "k133": "K133", "k138c": "K138C", "k138f": "K138F", "k138r": "K138R"}.get(arm, arm.upper()) + os.environ.get("P134_SUF", "_SELF" if os.environ.get("P134_SELF") else ""), v, S.convert(u, enr, st, k_st))
        if arm == "base":
            x = lw(ROOT / f"data/snv_e1/{v}/t05.wav")
            x = x[: P.n_frames(len(x)) * P.H]
            wr("N", v, x)
            x2 = lw(ROOT / f"data/snv_e1/{v}/t06.wav")
            wr("N2", v, x2[: P.n_frames(len(x2)) * P.H])
            d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
            f0, per = d["f0"].astype(np.float32), d["per"]
            if d480:
                f0, per = np.concatenate([f0[:1], f0[:-1]]), np.concatenate([per[:, :1], per[:, :-1]], 1)
            ym = torch.from_numpy(np.ascontiguousarray(T.to_y(d["env"], per, f0)[:29]))[None].to(EV.DEV).float()
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            wr("T", v, EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), x, f0))
            ux = PE.raw_utt(x)
            f = S.parts[0].prep(ux)
            wr("F", v, S.parts[0].render(f, torch.from_numpy(f["y"])[None].to(EV.DEV), 0, ux["wav"]))
        for p in S.parts:
            p.pcache.clear()
        print(arm, v, round(k_st, 2), flush=True)
    (OUT / f"meta_{arm}.json").write_text(json.dumps({"voices": val, "sys": SYS[arm], "env": {k: os.environ.get(k, "") for k in ("SNV_RCK", "SNV_YGV", "SNV_F0V5", "SNV_FEAT", "SNV_GATE_IF0")}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(dict(x.split("=", 1) for x in sys.argv[1:])["arm"])
