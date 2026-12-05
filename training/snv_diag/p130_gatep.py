"""段 P130 step b(diag): 門の確率 p の分布 = 澄んだ本物の男声・澄んだ合成の声・本物の手拍子・伴奏。閾となだらかな掛かり方で分けられるかを見る。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p130_gatep.py
"""
from __future__ import annotations

import json
import zlib

import librosa
import numpy as np
import torch

import i13_bgm_dev_probe as B
import p130_where as W

EV, P, DEV, ROOT = W.EV, W.P, W.DEV, W.ROOT
THS = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99)


def frame_pow(x: np.ndarray, n: int) -> np.ndarray:
    return (np.asarray(x[: n * P.H], np.float64).reshape(n, P.H) ** 2).mean(1)


def stat(p: np.ndarray) -> dict:
    if len(p) == 0:
        return {"n": 0}
    return {"n": int(len(p)), "q50": float(np.quantile(p, 0.5)), "q90": float(np.quantile(p, 0.9)), "q99": float(np.quantile(p, 0.99))} | {f"ge{t}": float((p >= t).mean()) for t in THS}


@torch.no_grad()
def main() -> None:
    E = EV.Ens(W.SYS, EV.load_gen())
    MK, M = E.parts[0].SEP, E.parts[0].sep

    def prob(x: np.ndarray) -> np.ndarray:
        n = P.n_frames(len(x))
        xt = torch.from_numpy(np.asarray(x[: n * P.H], np.float32))[None].to(DEV)
        return torch.sigmoid(M.gate(xt)[0, 0].double()).cpu().numpy()[:n]

    acc: dict = {k: [] for k in ("real_voiced", "real_unvoiced", "real_other", "syn_clean", "clap_alone", "clap_on_voice", "music_alone", "music_under_voice")}
    for _name, u, _enr in W.sources():
        x = np.asarray(u["wav"], np.float32)
        p = prob(x)
        _h, vo, un = W.reference(x, len(p))
        acc["real_voiced"].append(p[vo[: len(p)]])
        acc["real_unvoiced"].append(p[un[: len(p)]])
        acc["real_other"].append(p[~(vo | un)[: len(p)]])
    split = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    fem = [v for v in split if v.startswith("ef")]
    voices = [v for v in split if v.startswith("em")][:6] + fem[:: max(1, len(fem) // 6)][:6]
    evp = json.loads((ROOT / "data/snv_sep/fsd50k_eval_sources.json").read_text())["pools"]["clap"]
    import train_snv_sep as SEP
    music = SEP.bg_split()["dev"]["music"]
    a = int(B.LEAD * B.SR)
    for i, v in enumerate(voices):
        x = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=B.SR, mono=True)[0].astype(np.float64)
        seed = zlib.crc32(v.encode())
        acc["syn_clean"].append(prob(x))
        rms2 = float((x ** 2).mean())
        for key, (clean, noisy) in {"clap_lead": B.with_events(x, evp, seed, True, 15.0, 3), "clap": B.with_events(x, evp, seed, False, 0.0, 4), "lead": B.with_music(x, music[i % len(music)], seed, True, 0.0), "mus": B.with_music(x, music[i % len(music)], seed, False, 10.0)}.items():
            p = prob(noisy)
            n = len(p)
            pn, pc = frame_pow(noisy - clean, n), frame_pow(clean, n)
            sp = np.zeros(n, bool)
            sp[a // P.H : (a + len(x)) // P.H] = True
            if key == "clap_lead":
                acc["clap_alone"].append(p[~sp & (pn > 1e-3 * rms2)])
            elif key == "clap":
                acc["clap_on_voice"].append(p[pn > 0.01 * (pc + 1e-4 * rms2)])
            elif key == "lead":
                acc["music_alone"].append(p[~sp & (pn > 1e-3 * rms2)])
            else:
                acc["music_under_voice"].append(p[pn > 0.01 * (pc + 1e-4 * rms2)])
    out = {k: stat(np.concatenate(v)) for k, v in acc.items()}
    for k, r in out.items():
        print(k, json.dumps(r, ensure_ascii=False), flush=True)
    (W.OUT / "gate_p.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
