"""段 P132 step e(diag): 追跡器の読みで前段の包絡と周期性を読み直したとき、教師の読み(harvest の高さで同じ式)との食い違いの出来事が、製品の読みよりどれだけ減るか。
    cd training && SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 uv run --no-sync python snv_diag/p132_read.py results/snv_p132_t2/last.pt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import snv_f0v4 as V4
import snv_p0_front as P
import train_snv_p132 as TP

ROOT, SR, H = TP.ROOT, TP.SR, TP.H


def main() -> None:
    ck = sys.argv[1]
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    dev = "cuda"
    st = torch.load(ROOT / ck, map_location="cpu", weights_only=False)
    M = TP.make(st["cfg"]["ch"], tuple(st["cfg"]["dil"]), bool(st["cfg"].get("pin"))).to(dev).eval()
    M.load_state_dict(st["M"])
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    acc = {k: {"c0": 0, "env": 0, "per": 0, "vmis": 0, "vmis_loud": 0} for k in ("product", "net")}
    sec = 0.0
    for v in val:
        for t in (5, 6):
            x = librosa.load(str(ROOT / f"data/snv_e1/{v}/t{t:02d}.wav"), sr=SR, mono=True)[0].astype(np.float32)
            n = len(x) // H
            x = x[: n * H]
            A = np.load(TP.TEACH / f"e1/{v}/t{t:02d}.npz")
            B = np.load(ROOT / f"data/snv_p_feat_v4/e1/{v}/t{t:02d}.npz")
            with torch.no_grad():
                f = TP.decode(TP.run(M, torch.from_numpy(x)[None].to(dev)), thr)[0].cpu().numpy().astype(np.float64)
            xt = torch.from_numpy(x)
            en = P.envelope(x, f)
            pn = P.periodicity(xt, torch.from_numpy(f)).cpu().numpy()
            m = min(n, A["env"].shape[1], B["env"].shape[1], en.shape[1])
            act = A["env"][0, :m] > A["env"][0, :m].max() - 40.0
            vt = A["f0"][:m] > 0
            c = V4.short_c0(x, n, 20.0)[:m] * 10.0
            loud = vt & (c >= c.max() - 25.0)
            sec += m / 200.0
            for name, env, per, f0 in (("product", B["env"], B["per"], B["f0"]), ("net", en, pn, f)):
                vv = f0[:m] > 0
                a = acc[name]
                a["c0"] += int((act & (np.abs(env[0, :m] - A["env"][0, :m]) >= 3.0)).sum())
                a["env"] += int((act & (np.abs(env[1:25, :m] - A["env"][1:25, :m]).mean(0) >= 2.0)).sum())
                a["per"] += int((act & (np.abs(np.clip(per[:, :m], 0, 1.5) * vv - np.clip(A["per"][:, :m], 0, 1.5) * vt).mean(0) >= 0.3)).sum())
                a["vmis"] += int((act & (vv != vt)).sum())
                a["vmis_loud"] += int((loud & ~vv).sum())
    out = {k: {q: r[q] / sec for q in r} for k, r in acc.items()}
    out["ratio"] = {q: out["net"][q] / max(1e-9, out["product"][q]) for q in out["net"]}
    out["sec"] = sec
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / Path(ck).parent / "read.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
