"""段 P133 step a(diag): 伴奏・雑音・手拍子の下と、声の無い入力での、前段の高さと有声の読み(製品 v4 + 門の myin / v5 + 門の myin / v5 だけ)。
    cd training && SNV_DEV=cuda uv run --no-sync python snv_diag/p133_noise.py
"""
from __future__ import annotations

import json
import os

import librosa
import numpy as np
import torch

import p130_where as W
import snv_f0v4 as V4
import train_snv_mask as MK
import train_snv_sep as SEP
from i13_bgm_dev_probe import LEAD, TAIL, with_events, with_music

P, ROOT, DEV = W.P, W.ROOT, W.DEV
SR, H = P.SR, P.H
CK = "results/snv_p132_t3/last.pt"
FRONTS = {"v4": {}, "v5_myin": {"SNV_F0V5": CK}, "v5_none": {"SNV_F0V5": CK, "SNV_GATE_IF0": "none"}}
CONDS = (("clean", "", False, 0.0), ("mus10", "mus", False, 10.0), ("mus0", "mus", False, 0.0), ("noise10", "noise", False, 10.0), ("noise0", "noise", False, 0.0), ("lead0", "mus", True, 0.0), ("claplead15", "clap", True, 15.0))


def read(M: torch.nn.Module, x: np.ndarray, env: dict) -> dict:
    old = {k: os.environ.get(k) for k in ("SNV_F0V5", "SNV_GATE_IF0")}
    for k in old:
        os.environ.pop(k, None)
    os.environ.update(env)
    try:
        return MK.features(M, np.asarray(x, np.float32), DEV)
    finally:
        for k, q in old.items():
            os.environ.pop(k, None)
            if q is not None:
                os.environ[k] = q


def stats(f: np.ndarray, ft: np.ndarray, loud: np.ndarray, pad: np.ndarray) -> dict:
    n = min(len(f), len(ft))
    f, ft, loud, pad = f[:n].astype(np.float64), ft[:n].astype(np.float64), loud[:n], pad[:n]
    best = None
    for d in range(0, 4):
        fs = W.shift(f, -d)
        ce = np.abs(W.cents(fs, ft))
        hit = int((loud & (fs > 0) & (ce <= 100.0)).sum())
        if best is None or hit > best[0]:
            best = (hit, d, int((loud & (fs <= 0)).sum()), int((loud & (fs > 0) & (ce > 100.0)).sum()))
    sp = ~pad
    return {"lag": best[1], "n_loud": int(loud.sum()), "miss": best[2], "gross": best[3], "n_uv": int((sp & (ft <= 0)).sum()), "false_act": int((sp & (ft <= 0) & (f > 0)).sum()), "n_pad": int(pad.sum()), "false_pad": int((pad & (f > 0)).sum())}


@torch.no_grad()
def main() -> None:
    M = MK.load(ROOT / "results/snv_p126_gate_i80/last.pt", DEV)
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    fem = [v for v in val if v.startswith("ef")]
    voices = [v for v in val if v.startswith("em")] + fem[::5][:6]
    bg = SEP.bg_split()["dev"]
    clap = json.loads((ROOT / "data/snv_sep/fsd50k_eval_sources.json").read_text())["pools"]["clap"]
    acc: dict = {c[0]: {a: {} for a in FRONTS} for c in CONDS}
    gate: dict = {c[0]: [] for c in CONDS}
    for vi, v in enumerate(voices):
        x = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=SR, mono=True)[0].astype(np.float64)
        x = x[: (len(x) // H) * H]
        ft0 = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")["f0"].astype(np.float64)
        c = V4.short_c0(x.astype(np.float32), len(x) // H, 20.0) * 10.0
        loud0 = (ft0[: len(c)] > 0) & (c[: len(ft0)] >= c.max() - 25.0)
        for name, kind, lead, lvl in CONDS:
            if kind == "":
                noisy = x
            elif kind == "clap":
                _, noisy = with_events(x, clap, 1 + vi, lead, lvl, 3)
            else:
                _, noisy = with_music(x, bg["music" if kind == "mus" else "noise"][(7 * vi + 3) % len(bg["music" if kind == "mus" else "noise"])], 1 + vi, lead, lvl)
            a = int(LEAD * SR) // H if lead else 0
            n = len(noisy) // H
            ft, loud, pad = np.zeros(n), np.zeros(n, bool), np.ones(n, bool)
            m = min(len(ft0), n - a)
            ft[a:a + m], loud[a:a + m], pad[a:a + m] = ft0[:m], loud0[:m], False
            for arm, env in FRONTS.items():
                u = read(M, noisy, env)
                s = stats(u["f0"], ft, loud, pad)
                for k, q in s.items():
                    if k != "lag":
                        acc[name][arm][k] = acc[name][arm].get(k, 0) + q
                acc[name][arm].setdefault("lags", []).append(s["lag"])
                if arm == "v4":
                    gate[name].append(float(u["gate_open"]))
        print(v, "ok", flush=True)
    g = np.random.default_rng(0)
    only: dict = {a: {} for a in FRONTS}
    for kind, items in (("music_only", bg["music"][:8]), ("noise_only", bg["noise"][:8]), ("floor_-60dB", [None] * 2), ("silence", [None])):
        for src in items:
            if kind == "silence":
                z = np.zeros(5 * SR)
            elif kind.startswith("floor"):
                z = g.standard_normal(5 * SR) * 1e-3
            else:
                z = SEP.read_bg(src, 5 * SR, g)
                z = z * (0.03 / (np.sqrt((z ** 2).mean()) + 1e-9))
            for arm, env in FRONTS.items():
                u = read(M, np.clip(z, -1, 1), env)
                r = only[arm].setdefault(kind, [0, 0])
                r[0] += int((u["f0"] > 0).sum())
                r[1] += len(u["f0"])
    out: dict = {"voices": voices, "rows": {}, "only": {a: {k: r[0] / max(1, r[1]) for k, r in d.items()} for a, d in only.items()}, "gate_open_v4": {k: float(np.mean(q)) for k, q in gate.items()}}
    for name, d in acc.items():
        out["rows"][name] = {a: {"miss_loud": r["miss"] / max(1, r["n_loud"]), "gross_loud": r["gross"] / max(1, r["n_loud"]), "false_act": r["false_act"] / max(1, r["n_uv"]), "false_pad": r["false_pad"] / max(1, r["n_pad"]) if r["n_pad"] else None, "lag_median": float(np.median(r["lags"]))} for a, r in d.items()}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/snv_p133").mkdir(exist_ok=True)
    (ROOT / "results/snv_p133/noise.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
