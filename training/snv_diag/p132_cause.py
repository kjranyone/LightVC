"""段 P132 step f(diag): 追跡器の読みに残る c0 と包絡の食い違いの出来事を、そのフレームの原因(有声の食い違い・高さの外れ・小さな高さの差)で分ける。後から読む 2 つの読みの間の床と、有声の閾の振りも測る。
    cd training && SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V4=1 uv run --no-sync python snv_diag/p132_cause.py results/snv_p132_t3/last.pt
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import librosa
import numpy as np
import pyworld
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import snv_f0v4 as V4
import snv_p0_front as P
import train_snv_p132 as TP

ROOT, SR, H = TP.ROOT, TP.SR, TP.H
THRS = (0.5, 0.65, 0.8)
CAUSES = ("miss_loud", "miss_quiet", "false", "gross", "small", "both_uv")


def load(v: str, t: int) -> np.ndarray:
    x = librosa.load(str(ROOT / f"data/snv_e1/{v}/t{t:02d}.wav"), sr=SR, mono=True)[0].astype(np.float32)
    return x[: (len(x) // H) * H]


def floor_read(a: tuple[str, int]) -> dict:
    torch.set_num_threads(1)
    x = load(*a)
    n = len(x) // H
    xd = x.astype(np.float64)
    fh, th = pyworld.harvest(xd, SR, f0_floor=60.0, f0_ceil=1600.0, frame_period=5.0)
    fh = pyworld.stonemask(xd, fh, th, SR)[:n]
    fh = np.pad(fh, (0, max(0, n - len(fh))))
    x16 = resample_poly(xd, 1, 3)
    fd, td = pyworld.dio(x16, 16000, f0_floor=60.0, f0_ceil=1000.0, frame_period=5.0)
    fd = pyworld.stonemask(x16, fd, td, 16000)[:n]
    fd = np.pad(fd, (0, max(0, n - len(fd))))
    return {"h48": (fh, P.envelope(x, fh)), "dio": (fd, P.envelope(x, fd))}


def tally(acc: dict, f: np.ndarray, env: np.ndarray, A: dict, x: np.ndarray) -> None:
    n = len(x) // H
    m = min(n, A["env"].shape[1], env.shape[1], len(f))
    ft = A["f0"][:m].astype(np.float64)
    f = np.asarray(f[:m], np.float64)
    act = A["env"][0, :m] > A["env"][0, :m].max() - 40.0
    c = V4.short_c0(x, n, 20.0)[:m] * 10.0
    loud = c >= c.max() - 25.0
    vt, vn = ft > 0, f > 0
    ce = np.abs(1200.0 * np.log2(np.maximum(f, 1e-6) / np.maximum(ft, 1e-6)))
    cause = {
        "miss_loud": vt & ~vn & loud, "miss_quiet": vt & ~vn & ~loud, "false": ~vt & vn,
        "gross": vt & vn & (ce > 100.0), "small": vt & vn & (ce <= 100.0), "both_uv": ~vt & ~vn,
    }
    ev = {"c0": act & (np.abs(env[0, :m] - A["env"][0, :m]) >= 3.0), "env": act & (np.abs(env[1:25, :m] - A["env"][1:25, :m]).mean(0) >= 2.0)}
    acc["sec"] = acc.get("sec", 0.0) + m / 200.0
    for k, e in ev.items():
        acc[k] = acc.get(k, 0) + int(e.sum())
        acc[k + "_loud"] = acc.get(k + "_loud", 0) + int((e & loud).sum())
        for q, mk in cause.items():
            acc[f"{k}|{q}"] = acc.get(f"{k}|{q}", 0) + int((e & mk).sum())
    for q, mk in cause.items():
        acc[f"frames|{q}"] = acc.get(f"frames|{q}", 0) + int((act & mk).sum())
    d = np.abs(env[0, :m] - A["env"][0, :m])
    for q in ("miss_loud", "miss_quiet", "false", "gross", "small"):
        acc.setdefault(f"d|{q}", []).extend(d[act & cause[q]].tolist())


def main() -> None:
    ck = sys.argv[1]
    dev = "cuda"
    st = torch.load(ROOT / ck, map_location="cpu", weights_only=False)
    M = TP.make(st["cfg"]["ch"], tuple(st["cfg"]["dil"]), bool(st["cfg"].get("pin"))).to(dev).eval()
    M.load_state_dict(st["M"])
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    items = [(v, t) for v in val for t in (5, 6)]
    with Pool(12) as pool:
        fl = pool.map(floor_read, items)
    acc: dict = {f"net{q}": {} for q in THRS} | {"h48": {}, "dio": {}}
    for (v, t), fr in zip(items, fl):
        x = load(v, t)
        A = dict(np.load(TP.TEACH / f"e1/{v}/t{t:02d}.npz"))
        with torch.no_grad():
            z = TP.run(M, torch.from_numpy(x)[None].to(dev))
        for q in THRS:
            f = TP.decode(z, q)[0].cpu().numpy().astype(np.float64)
            tally(acc[f"net{q}"], f, P.envelope(x, f), A, x)
        for k in ("h48", "dio"):
            tally(acc[k], fr[k][0], fr[k][1], A, x)
    out: dict = {}
    for name, a in acc.items():
        s = a["sec"]
        r: dict = {"c0": a["c0"] / s, "env": a["env"] / s, "c0_loud": a["c0_loud"] / s, "env_loud": a["env_loud"] / s}
        r["c0_share"] = {q: a[f"c0|{q}"] / max(1, a["c0"]) for q in CAUSES}
        r["env_share"] = {q: a[f"env|{q}"] / max(1, a["env"]) for q in CAUSES}
        r["frames_per_s"] = {q: a[f"frames|{q}"] / s for q in CAUSES}
        r["p_event_given_cause"] = {q: a[f"c0|{q}"] / max(1, a[f"frames|{q}"]) for q in CAUSES}
        r["c0_diff_median_db"] = {q: float(np.median(a[f"d|{q}"])) if a.get(f"d|{q}") else None for q in ("miss_loud", "miss_quiet", "false", "gross", "small")}
        out[name] = r
    out["sec"] = acc["net0.8"]["sec"]
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / Path(ck).parent / "cause.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
