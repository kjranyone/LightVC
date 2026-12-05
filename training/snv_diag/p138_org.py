"""段 P138 step a(diag・学習なし): 学習した追跡器 t3 が低い声の本物の男声で倍に読む誤りが、別の生成器(Qwen3-TTS)の低い男声で再現するか。条件 = そのまま / 低い帯の切り落とし 150 Hz / 250 Hz。対照 = Irodori の検証の男声。登録は results/snv_p138/prereg.yaml。
    cd training && uv run --no-sync python snv_diag/p138_org.py plan
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p138_org.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/snv_p138/qw"
O = ROOT / "results/snv_p138"
ATTR = {"age": ["二十代", "三十代", "四十代", "五十代"], "pitch": ["低い", "かなり低い", "とても低く太い", "やや低い"],
        "style": ["落ち着いてはっきり話す", "くだけた口調で気楽に話す", "ぼそぼそと小さな声で話す", "早口で話す", "低くかすれた声でゆっくり話す", "淡々と読み上げる", "明るく元気に話す", "疲れた様子で気だるく話す"]}
CONDS = {"plain": 0.0, "lc150": 150.0, "lc250": 250.0}
NV, NU = 32, 4


def plan() -> None:
    import random
    sys.path.insert(0, str(ROOT / "training"))
    import snv_e1_gen as E1
    rng = random.Random(13801)
    pool = E1.text_pool()
    voices = [{"voice": f"qm{i:02d}", "seed": 13800000 + 100 * i,
               "instruct": f"{ATTR['age'][i % 4]}の日本人男性。{ATTR['pitch'][(i // 4 + i) % 4]}声で、{ATTR['style'][i % 8]}。普通の部屋で録った自然な話し声。",
               "files": [{"t": f"t{j:02d}", "text": t} for j, t in enumerate(rng.sample(pool, NU))]} for i in range(NV)]
    D.mkdir(parents=True, exist_ok=True)
    if "more" in sys.argv[1:]:
        man = json.loads((D / "manifest.json").read_text())
        assert len(man["voices"]) == NV, "足しは 1 回だけ"
        rng = random.Random(13802)
        man["voices"] += [v | {"voice": f"qm{NV + i:02d}", "seed": 13900000 + 100 * i, "files": [{"t": f"t{j:02d}", "text": t} for j, t in enumerate(rng.sample(pool, NU))]} for i, v in enumerate(voices)]
        (D / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
        print("voices", len(man["voices"]))
        return
    assert not (D / "manifest.json").exists(), "台帳が既に在る"
    (D / "manifest.json").write_text(json.dumps({"design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "voices": voices}, ensure_ascii=False, indent=1))
    print("voices", len(voices))


def main() -> None:
    import librosa
    import torch
    from scipy.signal import butter, sosfilt

    import p130_where as W
    import p133_dec as DC
    import p133_guard as G
    import p133_sub as S
    import snv_f0v4 as V4
    P = W.P
    SR, H = P.SR, P.H
    nets = {"t3": DC.load(DC.CKS["t3"]), "t5": DC.load("results/snv_p133_t5/last.pt")}
    groups = {"qw": [(d.name, sorted(d.glob("t*.wav"))) for d in sorted(D.glob("qm*"))], "ir": [(v, [ROOT / f"data/snv_e1/{v}/t0{j}.wav" for j in (5, 6, 7, 8)]) for v in ("em594", "em595", "em596", "em597", "em598", "em599")]}
    out: dict = {}
    for grp, vs in groups.items():
        for v, files in vs:
            acc: dict = {c: {k: {"up": 0, "down": 0, "gross": 0, "uv": 0} for k in ("t3", "t5", "v4")} | {"loud": 0} for c in CONDS}
            hs = []
            for p in files:
                x0 = librosa.load(str(p), sr=SR, mono=True)[0].astype(np.float32)
                x0 = x0[: len(x0) // H * H]
                n = len(x0) // H
                h = W.harvest(x0, 55.0, 500.0, n).astype(np.float64)
                loud = S.loud_of(x0, h)
                hs.append(h[loud])
                for c, fc in CONDS.items():
                    x = x0 if fc <= 0 else sosfilt(butter(4, fc / (SR / 2), "highpass", output="sos"), x0.astype(np.float64)).astype(np.float32)
                    os.environ.pop("SNV_F0V5", None)
                    _, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
                    fs = {"v4": (fv4.numpy().astype(np.float64), 2)} | {k: (S.read(M, x)[0], 1) for k, M in nets.items()}
                    acc[c]["loud"] += int(loud.sum())
                    for k, (f, lag) in fs.items():
                        f = W.shift(np.pad(f, (0, max(0, n - len(f))))[:n], -lag)
                        ce = W.cents(f, h)
                        vv = loud & (f > 0)
                        acc[c][k]["up"] += int((vv & (np.abs(ce - 1200.0) < 150.0)).sum())
                        acc[c][k]["down"] += int((vv & (np.abs(ce + 1200.0) < 150.0)).sum())
                        acc[c][k]["gross"] += int((vv & (np.abs(ce) > 100.0)).sum())
                        acc[c][k]["uv"] += int((loud & (f <= 0)).sum())
            med = float(np.median(np.concatenate(hs))) if sum(len(q) for q in hs) else 0.0
            out[f"{grp}_{v}"] = {"f0_median": med, "n_utt": len(files), "acc": acc}
            print(grp, v, round(med, 1), {c: {k: round(acc[c][k]["up"] / max(1, acc[c]["loud"]), 4) for k in ("t3", "t5", "v4")} for c in CONDS}, flush=True)
    low = [k for k, r in out.items() if k.startswith("qw_") and 0 < r["f0_median"] < 130.0]
    ctl = [k for k in out if k.startswith("ir_")]
    rate = lambda ks, c, k, q: sum(out[u]["acc"][c][k][q] for u in ks) / max(1, sum(out[u]["acc"][c]["loud"] for u in ks))
    summ: dict = {"n_qw": sum(1 for k in out if k.startswith("qw_")), "low": low, "f0_median": {k: round(out[k]["f0_median"], 1) for k in out}}
    for nm, ks in (("low", low), ("ctl", ctl), ("qw_all", [k for k in out if k.startswith("qw_")])):
        summ[nm + "_rates"] = {c: {k: {q: round(rate(ks, c, k, q), 4) for q in ("up", "down", "gross", "uv")} for k in ("t3", "t5", "v4")} for c in CONDS}
    summ["low_voices_up_ge_2pct"] = {k: sorted(u for u in low if max(out[u]["acc"][c][k]["up"] / max(1, out[u]["acc"][c]["loud"]) for c in CONDS) >= 0.02) for k in ("t3", "t5", "v4")}
    U = max(summ["low_rates"][c]["t3"]["up"] for c in CONDS)
    C = max(summ["ctl_rates"][c]["t3"]["up"] for c in CONDS)
    nf = len(summ["low_voices_up_ge_2pct"]["t3"])
    summ["U"], summ["C"], summ["n_fail"] = U, C, nf
    summ["branch"] = "A_org" if (nf >= 2 and U >= 0.01 and U >= 3.0 * C) else ("A_weak" if (nf == 1 or 0.005 <= U < 0.01) else "A_none")
    O.mkdir(parents=True, exist_ok=True)
    (O / "org.json").write_text(json.dumps({"summary": summ, "voices": out}, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    plan() if "plan" in sys.argv[1:] else main()
