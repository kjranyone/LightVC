"""段 P153 step b の診断(results/snv_p153/prereg.yaml・学習なし・変換なし・判定に引かない): 製品の形で学んだ重み U が製品より悪くなる所を、変換網に入る特徴(包絡 y・固定の窓の包絡 yc)の段で切り分ける。
基準 = 当てる先 S(きれいな WRA に識別できない成分だけの鎖・p153_feat の理想の比と同じ作り)を重みなしで製品の前段に通した特徴。
比べる形: N = 重みなし(製品)・UF = U を前段の升の上・OF = 理想の比を前段の升の上・UW / OW = 波形の領域で掛けた音(results/snv_p153/wav)を重みなしで通す。
フレームの類 = S の特徴で: 有声・無声(音量の上位 75 %)・静か(S の yc の c0 の下位 25 %)。
    cd training && SNV_GUARD=1 SNV_DEV=cuda HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none SNV_FEAT=data/snv_p_feat_v5t5f uv run --no-sync python snv_diag/p153_diag.py [NV=30]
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

import p153_feat as FE

MK, CM, CH, PM, EV, PE, T, ROOT = FE.MK, FE.CM, FE.CH, FE.PM, FE.EV, FE.PE, FE.T, FE.ROOT
FORMS = ("N", "UF", "OF", "UW", "OW")


def target_wave(v: str, n: str, man: dict) -> np.ndarray:
    cl = PM.read(FE.CLEAN["X"] / v / f"{n}.wav")
    _, S = PM.chain_split(cl, man[v]["room"], np.random.default_rng(CH.seed_of(f"p16|{v}|e1|{n}")))
    return S.astype(np.float32)


def stats(f: dict, r: dict, cls: dict) -> dict:
    n = min(f["y"].shape[1], r["y"].shape[1])
    out: dict = {}
    for key in ("y", "yc"):
        a, b = f[key][:, :n].astype(np.float64), r[key][:, :n].astype(np.float64)
        for c, sel in cls.items():
            s = sel[:n]
            if s.sum() < 5:
                continue
            out[f"{key}_c0_bias_{c}"] = float((a[0, s] - b[0, s]).mean())
            out[f"{key}_c0_abs_{c}"] = float(np.abs(a[0, s] - b[0, s]).mean())
            out[f"{key}_shape_{c}"] = float(np.linalg.norm(a[1:25, s] - b[1:25, s], axis=0).mean())
        da = np.linalg.norm(np.diff(a[:25], axis=1), axis=0).mean()
        db = np.linalg.norm(np.diff(b[:25], axis=1), axis=0).mean()
        out[f"{key}_jitter_ratio"] = float(da / max(db, 1e-9))
        dc = np.abs(np.diff(a[0])).mean() / max(np.abs(np.diff(b[0])).mean(), 1e-9)
        out[f"{key}_c0_jitter_ratio"] = float(dc)
    a, b = f["y"][25:29, :n].astype(np.float64), r["y"][25:29, :n].astype(np.float64)
    vs = cls["voiced"][:n]
    out["per_abs_voiced"] = float(np.abs(a[:, vs] - b[:, vs]).mean()) if vs.sum() >= 5 else float("nan")
    out["v_agree"] = float(((f["v"][:n] > 0.5) == (r["v"][:n] > 0.5)).mean())
    return out


@torch.no_grad()
def main() -> None:
    assert os.environ.get("SNV_F0V5") and os.environ.get("SNV_F0V5_VETO"), "製品の前段 v5_veto の環境変数が要る"
    M = PM.load_net(ROOT / "results/snv_p153_u/last.pt", EV.DEV)
    man = json.loads((ROOT / "data/snv_p_wav_x16/manifest.json").read_text())["voices"]
    gen = EV.load_gen()
    S = EV.Ens(MK.SYS["k144"], gen)
    part = next(p for p in S.parts if p.envc)
    voices = sorted(p.name for p in (ROOT / "data/snv_e1").iterdir() if p.is_dir())
    val = [v for v in T.split(voices)[1] if v.startswith("ef")]
    nv = int(os.environ.get("NV", "0"))
    val = val[:nv] if nv else val
    rows: dict = {k: [] for k in FORMS}
    mstat: list = []

    def feat(w: np.ndarray, mc: torch.Tensor | None) -> dict:
        h = PE.raw_utt(np.asarray(w, np.float32))
        if mc is None:
            f = part.prep(h)
        else:
            with CM.active(mc):
                f = part.prep(h)
        part.pcache.clear()
        return f

    for v in val:
        x = PM.read(FE.SRC["X"] / v / "t05.wav")
        s = target_wave(v, "t05", man)
        mu = PM.predict(M, x, np.zeros(PM.NC, np.float32), EV.DEV)
        mo = FE.oracle_mask(v, "X", "t05", x, man)
        r = feat(s, None)
        yc0 = r["yc"][0]
        quiet = yc0 < np.percentile(yc0, 25)
        cls = {"voiced": (r["v"] > 0.5) & ~quiet, "unvoiced": (r["v"] <= 0.5) & ~quiet, "quiet": quiet}
        fs = {
            "N": feat(x, None),
            "UF": feat(x, mu),
            "OF": feat(x, mo),
            "UW": feat(MK.lw(ROOT / f"results/snv_p153/wav/U_X/{v}/t05.wav"), None),
            "OW": feat(MK.lw(ROOT / f"results/snv_p153/wav/O_X/{v}/t05.wav"), None),
        }
        for k in FORMS:
            rows[k].append(stats(fs[k], r, cls))
        n = min(mu.shape[0], mo.shape[0])
        mu2, mo2 = mu[:n].double().pow(2), mo[:n].double().pow(2)
        mstat.append({"u_mean": float(mu2.mean()), "o_mean": float(mo2.mean()), "u_jit": float((mu2[1:] - mu2[:-1]).abs().mean()), "o_jit": float((mo2[1:] - mo2[:-1]).abs().mean()), "corr": float(np.corrcoef(mu2.flatten().numpy(), mo2.flatten().numpy())[0, 1])})
        print(v, json.dumps({k: {q: round(rows[k][-1][q], 3) for q in ("y_shape_voiced", "y_c0_bias_quiet", "yc_c0_bias_quiet", "y_jitter_ratio")} for k in FORMS}), flush=True)
    out = {"voices": val, "forms": {k: {q: round(float(np.nanmean([r[q] for r in rows[k] if q in r])), 4) for q in sorted(set().union(*rows[k]))} for k in FORMS}, "mask": {q: round(float(np.mean([m[q] for m in mstat])), 4) for q in mstat[0]}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/snv_p153/diag_feat.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
