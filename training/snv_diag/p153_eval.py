"""段 P153(results/snv_p153/prereg.yaml): 升の選びの推定器を製品 K64 の前に波形の領域で掛ける(2048 点の左寄せの窓・ホップ 240・推定器と同じ格子・重ねて足す合成)。
源 3 通り(X = 版 x16・CH = 鎖だけ・SELF = 元の声)。登録の発話 t00〜t02 も同じ網に通し、ĉ は源の t00〜t02 の Front の特徴の 10・50 百分位(製品の登録と同じ時点で決まる)。
出力 results/snv_p153/wav/<腕>_<源>/<声>/t0{0,1,2,5}.wav → p134_make の P134_SRC で変換する。
O(oracle・記録)= 同じ格子で、当てる先 S(鎖のうち識別できる成分だけを外した音・train_snv_p153_mask.chain_split)を知る理想の比の重み clip(|S| / |X|, 0, 1)。版 x16 の S は WRA(WORLD だけ)に x16 の部屋と種で鎖を掛け直して作り、保存の x16 との一致を記録する。
    cd training && uv run --no-sync python snv_diag/p153_eval.py nets=C:results/snv_p153_c/last.pt,U:results/snv_p153_u/last.pt [srcs=X,CH,SELF] [oracle=X,CH]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import snv_d5_chain as CH
import train_snv_p153_mask as PM
import train_snv_p1 as T

ROOT = PM.ROOT
OUT = ROOT / "results/snv_p153/wav"
P151 = ROOT / "results/diag_p151_px1a/parts"
SRC = {"X": ROOT / "data/snv_p_wav_x16/e1", "CH": P151 / "CH", "SELF": ROOT / "data/snv_e1"}
CLEAN = {"X": P151 / "WRA", "CH": ROOT / "data/snv_e1"}
NAMES = ("t00", "t01", "t02", "t05")


def write(arm: str, v: str, n: str, y: np.ndarray) -> None:
    import soundfile as sf
    dst = OUT / arm / v / f"{n}.wav"
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, np.clip(y, -1.0, 1.0).astype(np.float32), PM.SR, subtype="PCM_16")


def main() -> None:
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    dev = os.environ.get("SNV_DEV", "cuda")
    nets = {k: PM.load_net(ROOT / p, dev) for k, p in (q.split(":") for q in opt["nets"].split(","))} if opt.get("nets") else {}
    srcs = opt.get("srcs", "X,CH,SELF").split(",") if nets else []
    oracle = [s for s in opt.get("oracle", "").split(",") if s]
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    man = json.loads((ROOT / "data/snv_p_wav_x16/manifest.json").read_text())["voices"]
    stats: dict = {}
    for v in val:
        for sk in srcs:
            xs = {n: PM.read(SRC[sk] / v / f"{n}.wav") for n in NAMES}
            c = PM.sess_stats([PM.front_np(xs[n][: (len(xs[n]) // PM.H) * PM.H]) for n in NAMES[:3]])
            for nk, M in nets.items():
                for n in NAMES:
                    m = PM.predict(M, xs[n], c, dev)
                    write(f"{nk}_{sk}", v, n, PM.apply_mask(xs[n], m))
                    if n == "t05":
                        stats.setdefault(f"{nk}_{sk}", []).append(float(m.pow(2).mean()))
            print(v, sk, {k: round(q[-1], 3) for k, q in stats.items() if k.endswith(sk)}, flush=True)
        for sk in oracle:
            for n in NAMES:
                x = PM.read(SRC[sk] / v / f"{n}.wav")
                cl = PM.read(CLEAN[sk] / v / f"{n}.wav")
                Xm, S = PM.chain_split(cl, man[v]["room"], np.random.default_rng(CH.seed_of(f"p16|{v}|e1|{n}")))
                L = min(len(x), len(S))
                stats.setdefault(f"O_{sk}_match", []).append(float(np.corrcoef(x[:L], Xm[:L])[0, 1]))
                Tn = L // PM.H
                Xs = PM.stft_l(torch.from_numpy(x[: Tn * PM.H].astype(np.float64)))
                Ss = PM.stft_l(torch.from_numpy(S[: Tn * PM.H].astype(np.float64)))
                m = (Ss.abs() / (Xs.abs() + 1e-12)).clamp(0.0, 1.0)
                write(f"O_{sk}", v, n, PM.apply_mask(x[:L], m))
                if n == "t05":
                    stats.setdefault(f"O_{sk}", []).append(float(m.pow(2).mean()))
            print(v, "oracle", sk, round(stats[f"O_{sk}_match"][-1], 5), flush=True)
    meta = {"voices": val, "nets": opt.get("nets", ""), "srcs": srcs, "oracle": oracle, "mean_power_gain_t05": {k: round(float(np.mean(q)), 4) for k, q in stats.items() if not k.endswith("_match")},
            "oracle_x_match_corr_min": {k: round(float(np.min(q)), 6) for k, q in stats.items() if k.endswith("_match")}}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join(sorted(nets)) + ("_O" + "".join(oracle) if oracle else "")
    (OUT / f"meta_{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
