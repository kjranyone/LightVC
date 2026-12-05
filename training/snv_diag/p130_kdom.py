"""段 P130 step g(diag): K3G の出力は、学習の目標の読み(製品の前段の読み V)の乱れを写しているか、教師の読み(T)に近いか。段 P120 の対(擬似の操作者の版 → 元の声・正解つき)。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p130_kdom.py
"""
from __future__ import annotations

import json

import librosa
import numpy as np
import torch

import p130_where as W
import p125_eval as PE
import train_snv_p1 as T

EV, P, ROOT = W.EV, W.P, W.ROOT
VOICES = ("ef032", "ef100", "ef096", "em594", "ef048", "em596")


@torch.no_grad()
def main() -> None:
    S = EV.Ens(W.SYS, EV.load_gen())
    lw = lambda p: librosa.load(str(p), sr=EV.SR, mono=True)[0].astype(np.float32)
    rows: dict = {}
    for v in VOICES:
        refs = [PE.raw_utt(lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        st = S.structure("t" + v, refs)
        dh = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        dv = np.load(ROOT / f"data/snv_p_feat_v4/e1/{v}/t05.npz")
        yt = T.to_y(dh["env"], dh["per"], dh["f0"])
        yv = T.to_y(dv["env"], dv["per"], dv["f0"])
        u = PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav"))
        enr = [PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
        k_st = float(12.0 * np.log2(med(refs) / med([S.parts[0].prep(q) for q in enr])))
        _, yo = S.convert(u, enr, st, k_st, with_y=True)
        fs = S.parts[0].prep(u)["f0"]
        n = min(yo.shape[-1], yt.shape[1], yv.shape[1], len(fs))
        K, Tm, V = yo[0, :29, :n].float().cpu().numpy() * 10.0, yt[:29, :n] * 10.0, yv[:29, :n] * 10.0
        vt, vv, vs = dh["f0"][:n] > 0, dv["f0"][:n] > 0, fs[:n] > 0
        act = Tm[0] > Tm[0].max() - 40.0
        fl = act & (np.abs(V[0] - Tm[0]) >= 3.0)
        d2 = lambda a: float(np.sqrt((np.diff(a[act], 2) ** 2).mean()))
        r = {
            "env_K_T": float(np.abs(K[1:25] - Tm[1:25])[:, act & vt].mean()), "env_K_V": float(np.abs(K[1:25] - V[1:25])[:, act & vt].mean()), "env_V_T": float(np.abs(V[1:25] - Tm[1:25])[:, act & vt].mean()),
            "c0_K_T": float(np.abs(K[0] - Tm[0])[act].mean()), "c0_K_V": float(np.abs(K[0] - V[0])[act].mean()), "c0_V_T": float(np.abs(V[0] - Tm[0])[act].mean()),
            "flicker_per_s": float(fl.sum() / (n / 200.0)), "follow_c0": float(np.corrcoef((K[0] - Tm[0])[fl], (V[0] - Tm[0])[fl])[0, 1]) if fl.sum() > 5 else None,
            "follow_slope": float(np.polyfit((V[0] - Tm[0])[fl], (K[0] - Tm[0])[fl], 1)[0]) if fl.sum() > 5 else None,
            "d2_c0": {"T": d2(Tm[0]), "V": d2(V[0]), "K": d2(K[0])},
            "voiced": {"teacher": float(vt.mean()), "target_read": float(vv.mean()), "source_strict": float(vs.mean())},
            "teacher_voiced_drawn_unvoiced": float((vt & ~vs).sum() / max(1, vt.sum())),
            "per_K_on_teacher_voiced": float(K[25:29][:, vt & vs].mean()), "per_T_on_teacher_voiced": float(Tm[25:29][:, vt & vs].mean()), "per_K_where_src_unvoiced": float(K[25:29][:, vt & ~vs].mean()) if (vt & ~vs).any() else None,
        }
        rows[v] = r
        print(v, json.dumps(r, ensure_ascii=False), flush=True)
        for p in S.parts:
            p.pcache.clear()
    keys = ("env_K_T", "env_K_V", "env_V_T", "c0_K_T", "c0_K_V", "c0_V_T", "flicker_per_s", "follow_c0", "follow_slope", "teacher_voiced_drawn_unvoiced")
    summ = {k: float(np.mean([r[k] for r in rows.values() if r[k] is not None])) for k in keys} | {"d2_c0": {a: float(np.mean([r["d2_c0"][a] for r in rows.values()])) for a in "TVK"}}
    print("SUMMARY", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p130/kdom.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
