"""段 P154(results/snv_p154/prereg.yaml・論文 命題 6e): 鎖の版 x16 の学習の特徴を、経路の推定器 U(results/snv_p153_u・条件なし)を前段の升の上で掛けた形で作り直す。
高さ・有声・ap = P125 / P133 の前段 v5(追跡器 t3)と同じ読み(snv_p125_feat.analyze_v4 と同じ式)。包絡 = CheapTrick の mel の帯の振幅 × 帯の通過の比 g = √((m_c² ⊙ P)·fb / P·fb)・周期性 = m_c² ⊙ P から(train_snv_mask.features_with_mask と同じ)。
固定の窓の包絡(40 ms・snv_p91_stenv)= snv_cmask の帯の通過の比を掛けた形。元 = data/snv_p_feat_x16_v5・data/snv_p_feat_st_x16_v5 → 出力 = data/snv_p_feat_x16_v5cm・data/snv_p_feat_st_x16_v5cm(同じ並び)。
    cd training && SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none uv run --no-sync python snv_p154_feat.py [workers=16] [limit=0] [test=1]
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import torch

import pae as PA
import snv_cmask as CM
import snv_f0v4 as V4
import snv_p0_front as P
import train_snv_p153_mask as PM

ROOT = Path(__file__).resolve().parent.parent
SRC, SRC_ST = ROOT / "data/snv_p_feat_x16_v5", ROOT / "data/snv_p_feat_st_x16_v5"
OUT, OUT_ST = ROOT / "data/snv_p_feat_x16_v5cm", ROOT / "data/snv_p_feat_st_x16_v5cm"
NET = ROOT / "results/snv_p153_u/last.pt"
_M: list = []


def net() -> PM.CMask:
    if not _M:
        torch.set_num_threads(1)
        _M.append(PM.load_net(NET, "cpu"))
    return _M[0]


def feats(x: np.ndarray, n_st: int, mc: torch.Tensor | None) -> dict:
    x = x[: P.n_frames(len(x)) * P.H].astype(np.float32)
    xt = torch.from_numpy(x)
    fn, fv, bn = V4.f0_dual_track(xt)
    f_ep = torch.where((fv <= 0) & (fn > 0), fn, fv)
    fen = f_ep.numpy().astype(np.float64)
    Tn = len(fen)
    m = torch.ones(Tn, PA.NFFT // 2 + 1, dtype=torch.float64) if mc is None else torch.cat([mc.double(), torch.ones(max(0, Tn - mc.shape[0]), mc.shape[1], dtype=torch.float64)], 0)[:Tn]
    pw = P.power_p(xt, Tn)
    pm = pw * m.pow(2)
    per = P.periodicity_from_power(pm, f_ep).numpy()
    fb, _ = PA._np_consts()
    num, den = pm.numpy() @ fb.T, pw.numpy() @ fb.T
    g = np.where(den > 0, np.sqrt(np.divide(num, den, out=np.ones_like(num), where=den > 0)), 1.0)
    env = P.envelope_from_amp(P.envelope_amp(x, fen) * g) if mc is not None else P.envelope(x, fen)
    if mc is None:
        st = P.fixed_env(x, n_st, 40.0)
    else:
        with CM.active(m):
            st = P.fixed_env(x, n_st, 40.0)
    return {"f0": fn.numpy().astype(np.float32), "ap": bn.numpy().astype(np.float32), "env": env.astype(np.float32), "per": per.astype(np.float32), "st": st.astype(np.float32)}


def save(dst: Path, d: dict) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: np.asarray(v, np.float32) for k, v in d.items()})
    tmp.rename(dst)


def work(rel: str) -> str:
    torch.set_num_threads(1)
    dst, dst_st = OUT / rel, OUT_ST / rel
    if dst.exists() and dst_st.exists():
        return ""
    d0, s0 = dict(np.load(SRC / rel)), dict(np.load(SRC_ST / rel))
    wav = ROOT / "data/snv_p_wav_x16" / Path(rel).with_suffix(".wav")
    x = librosa.load(str(wav), sr=P.SR, mono=True)[0].astype(np.float32)
    with torch.no_grad():
        mc = PM.predict(net(), x, np.zeros(PM.NC, np.float32), "cpu")
    f = feats(x, len(s0["f0"]), mc)
    if f["env"].shape[1] != d0["env"].shape[1] or not np.array_equal(f["f0"], d0["f0"]):
        return f"{rel}: 高さかフレーム数が保存の v5 と違う"
    save(dst, d0 | {"env": f["env"], "per": f["per"]})
    save(dst_st, s0 | {"env": f["st"], "per": f["per"]})
    return ""


def unit_test(rels: list[str]) -> None:
    CM.install()
    for rel in rels:
        d0, s0 = dict(np.load(SRC / rel)), dict(np.load(SRC_ST / rel))
        x = librosa.load(str(ROOT / "data/snv_p_wav_x16" / Path(rel).with_suffix(".wav")), sr=P.SR, mono=True)[0].astype(np.float32)
        a = feats(x, len(s0["f0"]), None)
        b = feats(x, len(s0["f0"]), torch.ones(P.n_frames(len(x)), PA.NFFT // 2 + 1, dtype=torch.float64))
        assert np.array_equal(a["f0"], d0["f0"]) and np.array_equal(a["ap"], d0["ap"]), (rel, "高さ")
        for k, ref in (("env", d0["env"]), ("per", d0["per"])):
            e0, e1 = float(np.abs(a[k] - ref).max()), float(np.abs(b[k] - ref).max())
            assert e0 < 1e-5 and e1 < 1e-4, (rel, k, e0, e1)
        e0, e1 = float(np.abs(a["st"] - s0["env"]).max()), float(np.abs(b["st"] - s0["env"]).max())
        assert e0 < 1e-5 and e1 < 1e-3, (rel, "st", e0, e1)
        assert np.array_equal(a["per"], s0["per"]) or float(np.abs(a["per"] - s0["per"]).max()) < 1e-5, (rel, "st per")
        print("unit ok", rel, flush=True)


def main() -> int:
    assert os.environ.get("SNV_F0V5", "").endswith("snv_p132_t3/last.pt") and not os.environ.get("SNV_F0V5_VETO"), "学習の特徴 v5 は追跡器 t3・拒否なし"
    assert json.loads((SRC / "front_v5.json").read_text())["const"]["F0V5"] == "results/snv_p132_t3/last.pt"
    CM.install()
    torch.set_num_threads(1)
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    nw, limit = int(opt.get("workers", 16)), int(opt.get("limit", 0))
    rels = [str(p.relative_to(SRC)) for p in sorted(SRC.glob("e1*/*/*.npz"))]
    unit_test([rels[0], rels[len(rels) // 2], rels[-1]])
    if opt.get("test") == "1":
        return 0
    rels = rels[:: max(1, len(rels) // limit)][:limit] if limit else rels
    print("作る", len(rels), flush=True)
    with ProcessPoolExecutor(nw) as ex:
        bad = [r for r in ex.map(work, rels, chunksize=4) if r]
    for q in bad[:20]:
        print(q)
    man = {"stage": "P154", "what": "x16_v5 の特徴に経路の推定器 U(results/snv_p153_u)を前段の升の上で掛けた形(training/snv_p154_feat.py)", "src": str(SRC.relative_to(ROOT)), "net": str(NET.relative_to(ROOT)), "files": len(rels) - len(bad), "bad": len(bad)}
    for root, src in ((OUT, SRC), (OUT_ST, SRC_ST)):
        (root / "front_v5.json").write_text((src / "front_v5.json").read_text())
        (root / "manifest_p154.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    if (SRC / "manifest.json").exists():
        (OUT / "manifest.json").write_text((SRC / "manifest.json").read_text())
    print("done", len(rels), "bad", len(bad), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
