"""学習した因果の高さの追跡器(前段 v5・paper_snv 段 P132 / P133・snv_f0v5.track = train_snv_p132.PitchNet)を Rust(crates/lightvc-core/src/p_f0v5.rs)へ移すための重みと一致検査の固定の入出力(製品の既定は変えない追加の部品)。
出力 <out>/(既定 = results/snv_p138_f0v5_export)= weights.bin・manifest.json(tensors = PitchNet の state_dict の名前のままの重み + 網の前段の窓と帯の行列の buffer front.*・
const = 低域通過の Butterworth の b・a と枠取りの定数・cfg = kind f0v5・級の定数 fmin / bpo / nbin・有声の閾 thr・網の形)。高さの級の遅れ lag は Rust が fmin・bpo から f64 で作る(書き出さない)。
fixture/<名>/(x.f32 = 48 kHz・f0.f32 [T] = track の高さ(無声 0)・pv.f32 [T] = 有声の確率 1 − b・logits.f32 [T][nbin + 1] = 網の出力)。入力の音は export_pfront.py の fixture と同じ出所。
    cd training && SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python export_snv_f0v5.py [--ckpt results/snv_p133_t5/last.pt] [--out ../results/snv_p138_f0v5_export]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter

import export_pfront as XF
import snv_f0v4 as V4
import snv_f0v5 as V5
import snv_p0_front as P
import snv_p_feat as F
import train_snv_p132 as TP
import train_snv_sep as SEP

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/snv_p138_f0v5_export"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/snv_p133_t5/last.pt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else OUT
    assert out.resolve() == OUT.resolve() or not (out / "manifest.json").exists(), f"{out} は既存の書き出し"
    assert os.environ.get("SNV_F0V5_DEV", "cpu") == "cpu", "fixture は CPU で作る"
    torch.set_num_threads(4)
    os.environ["SNV_F0V5"] = a.ckpt
    thr = float(os.environ.get("SNV_F0V5_THR", "0.8"))
    st = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
    M = V5.net("cpu")
    assert getattr(M, "kind", "") == "f0c", "周期性の曲線を入力に持つ形(--pin)だけを移植している"
    dil = [int(b.d) for b in M.blocks]
    assert (TP.FMIN, TP.BPO, TP.NBIN) == (st["cfg"]["fmin"], st["cfg"]["bpo"], st["cfg"]["nbin"]) and TP.V_ROW == 0, "級の定数が学習時と違う"
    assert M.inp.in_channels == SEP.D_IN + TP.NBIN and M.head.out_channels == TP.NBIN + 1
    sd = M.state_dict()
    ten = {k: v.detach().float() for k, v in M.named_parameters()} | {k: v.detach().float() for k, v in M.named_buffers() if k.startswith("front.")}
    assert set(sd) <= set(ten) and all(torch.equal(sd[k], ten[k]) for k in sd), "state_dict の名前と値"
    b, aa = butter(P.LP_ORDER, P.LP_HZ / (P.SR / 2))
    const = {"SR": P.SR, "H": P.H, "LP_HZ": P.LP_HZ, "LP_ORDER": P.LP_ORDER, "TMAX": P.TMAX, "NFFT_X": P.NFFT_X, "butter_b": b.tolist(), "butter_a": aa.tolist()}
    cfg = {"kind": "f0v5", "ckpt": a.ckpt, "step": st.get("step"), "tag": st.get("tag"), "thr": thr, "fmin": TP.FMIN, "bpo": TP.BPO, "nbin": TP.NBIN, "v_row": TP.V_ROW, "w_yin": V4.W_YIN_V4,
           "ch": int(M.inp.out_channels), "dil": dil, "nfft": SEP.NFFT, "nfft2": SEP.NFFT2, "d_in": SEP.D_IN, "ln_eps": float(M.ln.eps), "log_eps": 1e-6}
    man = {"tensors": {}, "const": const, "cfg": cfg}
    out.mkdir(parents=True, exist_ok=True)
    off = 0
    with open(out / "weights.bin", "wb") as f:
        for k in sorted(ten):
            v = ten[k].contiguous().numpy()
            f.write(v.astype("<f4").tobytes())
            man["tensors"][k] = [off, list(v.shape)]
            off += v.size
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    shapes = {}
    for name, src in XF.FIXTURES.items():
        x = F.load48(src)
        T = P.n_frames(len(x))
        x = x[: T * P.H]
        xt = torch.from_numpy(x)
        z = V5.logits(xt)
        f0, f0b, bb = V5.track(xt)
        assert torch.equal(f0, f0b) and z.shape == (TP.NBIN + 1, T) and f0.shape == (T,)
        pv = 1.0 - bb
        assert bool(((f0 > 0) == (torch.sigmoid(z[TP.V_ROW]) >= thr)).all())
        d = out / "fixture" / name
        d.mkdir(parents=True, exist_ok=True)
        x.astype("<f4").tofile(d / "x.f32")
        f0.numpy().astype("<f4").tofile(d / "f0.f32")
        pv.numpy().astype("<f4").tofile(d / "pv.f32")
        np.ascontiguousarray(z.T.numpy().astype("<f4")).tofile(d / "logits.f32")
        v = f0.numpy() > 0
        shapes[name] = {"T": int(T), "src": str(src.relative_to(ROOT)), "voiced": float(v.mean()), "f0_min": float(f0.numpy()[v].min()) if v.any() else 0.0, "f0_max": float(f0.numpy()[v].max()) if v.any() else 0.0,
                        "thr_margin": float((pv - thr).abs().min())}
        print(name, json.dumps(shapes[name], ensure_ascii=False), flush=True)
    (out / "fixture" / "shapes.json").write_text(json.dumps({"nz": TP.NBIN + 1, "thr": thr, "fixtures": shapes}, indent=1))
    print("exported", len(ten), "tensors", off, "floats ->", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
