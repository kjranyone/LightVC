"""段 P149 step c の識別の監査(検査 I・学習なし・判定に引かない): 持続の門が開いたフレームで、マスクの後と前の c0 の差 r(dB・マスクが残した割合)が、声の無い時間と声の時間(有声・無声の子音)で分かれるか。
    cd training && [製品の環境変数] uv run --no-sync python snv_diag/p149_r.py [nv=36] [conds=lead0,mus10,mus0]
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p149"
P147 = ROOT / "results/snv_p147/bgm3.json"
R0 = (-30.0, -25.0, -20.0, -15.0, -12.0, -10.0, -8.0, -6.0)


def main(nv: int, conds: list[str]) -> None:
    import librosa
    import torch
    import i13_bgm_dev_probe as B
    import snv_f0v4 as V4
    import train_snv_mask as MK
    import train_snv_sep as SEP

    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    G = MK.load(ROOT / "results/snv_p126_gate_i80/last.pt", DEV)
    d = json.loads(P147.read_text())
    voices = d["voices"][:nv]
    pool = SEP.bg_split()["dev"]["music"]
    load = lambda p: librosa.load(str(p), sr=B.SR, mono=True)[0].astype(np.float64)
    H = B.P.H
    acc: dict = {}
    for vi, vv in enumerate(voices):
        xs = load(sorted((ROOT / "data/snv_e1" / vv).glob("t*.wav"))[0])
        src = pool[zlib.crc32(vv.encode()) % len(pool)]
        for c in conds:
            name, kind, lead, lvl = B.parse(c)
            clean, z = B.with_music(xs, src, 1 + vi, lead, lvl)
            z32 = z.astype(np.float32)
            f = MK.features(G, z32, DEV)
            Tn = len(f["gate"])
            xt = torch.from_numpy(z32[: Tn * H])
            fn, fv, bn = V4.f0_dual_track(xt)
            f_ep = torch.where((fv <= 0) & (fn > 0), fn, fv)
            fu = MK.features_with_mask(z32, torch.ones(Tn, MK.NB, dtype=torch.float64), (fn, bn), f0_env=f_ep)
            r = (f["y"][0] - fu["y"][0]) * 10
            cl = clean[: Tn * H].reshape(Tn, H)
            ec = 10 * np.log10((cl ** 2).mean(1) + 1e-12)
            pk = np.percentile(ec[ec > -100], 99) if (ec > -100).any() else 0.0
            vc = B.utt_of(clean.astype(np.float64))["v"][:Tn] > 0.5
            op = f["gate"][:Tn] > 0.5
            ea = 10 ** (f["y"][0][:Tn] * 10 / 10)
            cats = {"sil": op & (ec < -100), "sp_v": op & vc & (ec > pk - 50), "sp_uv": op & ~vc & (ec > pk - 40)}
            a = acc.setdefault(c, {k: {"r": [], "w": []} for k in cats})
            for k, m in cats.items():
                a[k]["r"].extend(r[m].tolist())
                a[k]["w"].extend((ea[m] if k == "sil" else 10 ** (ec[m] / 10)).tolist())
        print(vi, vv, flush=True)
    out: dict = {}
    for c, a in acc.items():
        res: dict = {}
        for k, q in a.items():
            rr, ww = np.array(q["r"]), np.array(q["w"])
            if len(rr) == 0:
                continue
            res[k] = {"n": int(len(rr)), "q05_50_95": [round(float(np.percentile(rr, p)), 2) for p in (5, 50, 95)], "below": {str(t): {"frac": round(float((rr < t).mean()), 4), "wfrac": round(float(ww[rr < t].sum() / ww.sum()), 4)} for t in R0}}
        out[c] = res
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "c_r_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    main(int(opt.get("nv", "36")), opt.get("conds", "lead0,mus10,mus0").split(","))
