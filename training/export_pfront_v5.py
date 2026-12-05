"""前段 v5(学習した因果の高さの追跡器・snv_f0v5.track)と v5 + 倍読みの拒否(snv_f0v5.veto・--veto)の前段の一致検査の固定の入出力(Rust = crates/lightvc-core/src/p_front.rs の process_block_v5 と p_f0v5.rs)。製品の既定は変えない。
出力 <out>/(既定 = results/pfront_export_p138_v5・--veto は results/pfront_export_p138_v5f)= export_pfront.py と同じ weights.bin・manifest.json(const = 前段 v4_dual の定数・cfg = 追跡器の書き出しの場所 f0v5・veto・gate_if0 = none)。
fixture/<名>/(x.f32・f0.f32 = f_net・f0_voc.f32・ap.f32 = 1 − 有声の確率・env.f32 [T][25]・per.f32 [T][4] = snv_p125_feat.analyze_v4 と同じ式)。名 = export_pfront.py の 2 本 + 低い本物の男声 namikawa_0(拒否の掛かるフレームを含む)。
fixture_gate/ = 門つき(製品の門の書き出しの fixture の入力 = 発話 + 音楽・SNV_GATE_IF0=none = 門が開いても高さを myin に替えない・重みは包絡と周期性にだけ掛かる): train_snv_mask.features の y [T][29]・lf・v・f0・門の開閉。
fixture/shapes.json に、拒否の掛かったフレーム数(veto)と門つきの重みの掛かったフレーム数を残す。
    cd training && SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python export_pfront_v5.py [--veto] [--f0v5 results/snv_p138_f0v5_export] [--gate-export results/snv_p126_gate_export] [--out ...]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
LOW = {"namikawa_0": ROOT / "data/snv_p_feat/real/namikawa_0.wav"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--f0v5", default="results/snv_p138_f0v5_export")
    ap.add_argument("--gate-export", default="results/snv_p126_gate_export")
    ap.add_argument("--veto", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / ("results/pfront_export_p138_v5f" if a.veto else "results/pfront_export_p138_v5")
    assert out.name.startswith("pfront_export_p138_v5"), f"{out} は既存の書き出しかもしれない"
    assert os.environ.get("SNV_F0V4") == "1" and os.environ.get("SNV_F0V5_DEV", "cpu") == "cpu"
    m5 = json.loads((ROOT / a.f0v5 / "manifest.json").read_text())["cfg"]
    os.environ["SNV_F0V5"] = m5["ckpt"]
    os.environ["SNV_F0V5_THR"] = repr(m5["thr"])
    os.environ["SNV_GATE_IF0"] = "none"
    if a.veto:
        os.environ["SNV_F0V5_VETO"] = "1"
    else:
        os.environ.pop("SNV_F0V5_VETO", None)
    import export_pfront as XF
    import export_snv_gate as XG
    import snv_f0v4 as V4
    import snv_f0v5 as V5
    import snv_p0_front as P
    import snv_p_feat as F
    import train_snv_mask as MK
    assert (P.W_YIN, P.WIN_CAP_MS, P.TAU_UV_HZ) == (600, 7.5, 500.0), "製品の前段 v4 の定数で回す"
    torch.set_num_threads(4)
    ten, const = XG.front_consts()
    cfg = {"f0v5": a.f0v5, "veto": bool(a.veto), "gate_if0": "none", "ckpt": m5["ckpt"], "thr": m5["thr"]}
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
    w = lambda d, name, v: np.ascontiguousarray(np.asarray(v, dtype="<f4")).tofile(d / f"{name}.f32")
    shapes: dict = {"veto": bool(a.veto), "fixtures": {}}
    for name, src in (XF.FIXTURES | LOW).items():
        x = F.load48(src)
        T = P.n_frames(len(x))
        x = x[: T * P.H]
        xt = torch.from_numpy(x)
        fn, fv, bn = V4.f0_dual_track(xt)
        raw = V5.track(xt)[0]
        n_veto = int((raw != fn).sum())
        assert a.veto or n_veto == 0
        f_ep = torch.where((fv <= 0) & (fn > 0), fn, fv)
        env = P.envelope(x, f_ep.numpy().astype(np.float64))
        per = P.periodicity(xt, f_ep).numpy()
        d = out / "fixture" / name
        d.mkdir(parents=True, exist_ok=True)
        w(d, "x", x), w(d, "f0", fn.numpy()), w(d, "f0_voc", fv.numpy()), w(d, "ap", bn.numpy()), w(d, "env", env.T), w(d, "per", per.T)
        shapes["fixtures"][name] = {"T": int(T), "src": str(src.relative_to(ROOT)), "voiced": float((fn.numpy() > 0).mean()), "veto_frames": n_veto}
        print(name, json.dumps(shapes["fixtures"][name], ensure_ascii=False), flush=True)
    assert not a.veto or max(v["veto_frames"] for v in shapes["fixtures"].values()) > 0, "拒否の掛かるフレームを含む入力が無い"
    gx = ROOT / a.gate_export
    gcfg = json.loads((gx / "manifest.json").read_text())["cfg"]
    x = np.fromfile(gx / "fixture/x.f32", "<f4")
    G = MK.load(ROOT / gcfg["gate"], "cpu").eval()
    assert (list(G.hyst), float(G.thr), bool(G.inst_mask), G.dec) == (gcfg["hyst"], gcfg["thr"], gcfg["inst_mask"], gcfg["dec"]), "門の書き出しと門の重みの設定が違う"
    u = MK.features(G, x, "cpu")
    xt = torch.from_numpy(x)
    raw = V5.track(xt)[0].numpy().astype(np.float32)
    p = u["gate_p"].astype(np.float64)
    mon = (u["gate"] > 0.5) | (p >= G.thr)
    d = out / "fixture_gate"
    d.mkdir(parents=True, exist_ok=True)
    w(d, "x", x), w(d, "y", u["y"].T), w(d, "lf", u["lf"]), w(d, "v", u["v"]), w(d, "f0", u["f0"]), w(d, "state", u["gate"])
    shapes["gate"] = {"T": int(len(u["v"])), "gate_export": a.gate_export, "gate_open": float(u["gate_open"]), "mask_frames": int(mon.sum()), "voiced_in_mask": int(((u["f0"] > 0) & mon).sum()),
                      "veto_frames": int((raw != u["f0"]).sum())}
    print("gate", json.dumps(shapes["gate"], ensure_ascii=False), flush=True)
    (out / "fixture" / "shapes.json").write_text(json.dumps(shapes, indent=1))
    print("exported ->", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
