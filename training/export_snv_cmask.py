"""段 P154 の製品の形(paper_snv 命題 6d・6e): 門の書き出し(export_snv_gate.py)に、録音の経路の升の選びの推定器(train_snv_p153_mask.CMask の条件なしの網)を 3 本目の網として足した前段の書き出しを作る(crates/lightvc-core/src/p_gate.rs の cfg.cmask・p_fixenv.rs の帯の通過の比)。
重み = 元の門の書き出しの全て + cmask.*(CMask.m = train_snv_mask.MaskNet の名前のまま・前段の窓と帯の buffer を含む)・cfg.cmask = {net, step, dil, nb, ch, cond}。fixture/・fixture_stream/ は元の門の書き出しから写す。
fixture_cmask/ = 版 x16 の検証の声の発話(鎖あり)の CPU の倍精度でない網のロジット zc [T, NB]・それを √sigmoid にした重みで固定の窓の包絡(40 ms・snv_cmask.fe)に帯の通過の比を掛けた yc [T, 25]・掛けない yc0。
    cd training && SNV_DEV=cpu uv run --no-sync python export_snv_cmask.py --net results/snv_p153_u/last.pt --gate-export results/snv_p126_gate_export --out results/snv_p154_gate_cm_export
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

import snv_cmask as CM
import snv_p0_front as P0
import train_snv_p153_mask as PM

ROOT = Path(__file__).resolve().parent.parent
KEEP = ("snv_p126_gate_export", "snv_p45_gate_t80_export", "snv_p45_gate_t80_export_v3")
SRC_WAV = ROOT / "data/snv_p_wav_x16/e1/ef000/t05.wav"
SEC = 6.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="results/snv_p153_u/last.pt")
    ap.add_argument("--gate-export", default="results/snv_p126_gate_export")
    ap.add_argument("--out", default="results/snv_p154_gate_cm_export")
    a = ap.parse_args()
    src, out = ROOT / a.gate_export, ROOT / a.out
    assert out.resolve() not in {(ROOT / "results" / n).resolve() for n in KEEP}, f"{out} は製品か既存の書き出し"
    torch.set_num_threads(1)
    man = json.loads((src / "manifest.json").read_text())
    assert man["cfg"]["kind"] == "gate" and "cmask" not in man["cfg"], "元は経路の推定器の無い門の書き出し"
    st = torch.load(ROOT / a.net, map_location="cpu", weights_only=False)
    M = PM.load_net(ROOT / a.net, "cpu")
    assert not M.use_cond, "製品の形は条件なしの網だけ"
    out.mkdir(parents=True, exist_ok=True)
    for d in ("fixture", "fixture_stream", "fixture_stream_music"):
        if (src / d).exists() and not (out / d).exists():
            shutil.copytree(src / d, out / d)
    wb = np.fromfile(src / "weights.bin", "<f4")
    ten = {k: wb[o:o + int(np.prod(sh))].reshape(sh) for k, (o, sh) in man["tensors"].items()}
    new = {f"cmask.{k}": v.detach().float().numpy() for k, v in list(M.m.named_parameters()) + list(M.m.named_buffers())}
    assert not set(new) & set(ten)
    for k in ("front.win", "front.win2", "front.fb", "front.fb2"):
        assert np.array_equal(new[f"cmask.{k}"], ten[f"gate.{k}"]), f"経路の推定器と門の前段の {k} が違う"
    ten |= new
    man["cfg"]["cmask"] = {"net": a.net, "step": st.get("step"), "dil": list(st["cfg"]["dil"]), "nb": int(M.m.head.out_channels), "ch": int(st["cfg"]["ch"]), "cond": False, "ln_eps": float(M.m.ln.eps)}
    assert man["cfg"]["cmask"]["ch"] == man["cfg"]["ch"] and man["cfg"]["cmask"]["ln_eps"] == man["cfg"]["ln_eps"] and man["cfg"]["cmask"]["nb"] == man["cfg"]["nb_mask"]
    man["tensors"] = {}
    off = 0
    with open(out / "weights.bin", "wb") as f:
        for k in sorted(ten):
            v = np.ascontiguousarray(ten[k], dtype="<f4")
            f.write(v.tobytes())
            man["tensors"][k] = [off, list(v.shape)]
            off += v.size
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    fx = out / "fixture_cmask"
    fx.mkdir(exist_ok=True)
    x = PM.read(SRC_WAV)[: int(SEC * P0.SR)].astype(np.float32)
    Tn = len(x) // P0.H
    with torch.no_grad():
        zc = M(torch.from_numpy(x[: Tn * P0.H])[None], torch.zeros(1, PM.NC))[0].transpose(0, 1).contiguous().numpy()
    mc = torch.sigmoid(torch.from_numpy(zc).double()).sqrt()
    CM.install()
    yc0 = P0.fixed_env(x, Tn)
    with CM.active(mc):
        yc = P0.fixed_env(x, Tn)
    w = lambda name, v: np.ascontiguousarray(np.asarray(v, dtype="<f4")).tofile(fx / f"{name}.f32")
    w("x", x), w("zc", zc), w("yc", yc.T), w("yc0", yc0.T)
    (fx / "shapes.json").write_text(json.dumps({"T": Tn, "nb": int(zc.shape[1]), "src": str(SRC_WAV.relative_to(ROOT)), "sec": SEC, "mask_mean_pow": float(mc.pow(2).mean()), "yc_shift": float(np.abs(yc - yc0).mean())}, indent=1))
    print("書き出し", out, "テンソル", len(man["tensors"]), "重みの平均(パワー)", round(float(mc.pow(2).mean()), 4), "yc の動き", round(float(np.abs(yc - yc0).mean()), 4), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
