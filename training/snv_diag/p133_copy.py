"""段 P133 step a2(diag): 前段 → 描画器の写し(変換なし)を、教師の読み(T)・製品の前段 v4(C)・前段 v5(N)で比べる。合成の検証の 36 声と本物の男声 16 本。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p133_copy.py
"""
from __future__ import annotations

import json
import os

import librosa
import numpy as np
import torch

import p130_where as W
import snv_f0v4 as V4
import train_snv_p1 as T

EV, P, PE, DEV, ROOT = W.EV, W.P, W.PE, W.DEV, W.ROOT
CK = "results/snv_p132_t3/last.pt"
FRONTS = {"C": {}, "N": {"SNV_F0V5": os.environ.get("P133_COPY_CK", CK), "SNV_GATE_IF0": "none"} | ({"SNV_F0V5_VETO": "1"} if os.environ.get("P133_COPY_VETO") else {})}
KEYS = ("SNV_F0V5", "SNV_GATE_IF0", "SNV_F0V5_VETO")


class Env:
    def __init__(self, env: dict) -> None:
        self.env = env

    def __enter__(self) -> None:
        self.old = {k: os.environ.get(k) for k in KEYS}
        for k in KEYS:
            os.environ.pop(k, None)
        os.environ.update(self.env)

    def __exit__(self, *a: object) -> None:
        for k, q in self.old.items():
            os.environ.pop(k, None)
            if q is not None:
                os.environ[k] = q


def drawn_unvoiced(f: np.ndarray, loud: np.ndarray) -> int:
    n = min(len(f), len(loud))
    return min(int((loud[:n] & (W.shift(f[:n], -d) <= 0)).sum()) for d in range(0, 4))


@torch.no_grad()
def main() -> None:
    gen = EV.load_gen()
    E = EV.Ens(W.SYS, gen)
    part = E.parts[0]
    d480 = getattr(gen, "delay", 240) == 480

    def play(x: np.ndarray, env: np.ndarray, per: np.ndarray, f0: np.ndarray) -> np.ndarray:
        f0 = f0.astype(np.float32)
        if d480:
            f0, per = np.concatenate([f0[:1], f0[:-1]]), np.concatenate([per[:, :1], per[:, :-1]], 1)
        y = T.to_y(env, per, f0)[:29]
        ym = torch.from_numpy(np.ascontiguousarray(y))[None].to(DEV).float()
        vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(DEV)
        lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(DEV)
        cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
        return np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(DEV), x, f0), np.float32)

    def front_copy(x: np.ndarray, env: dict) -> tuple[np.ndarray, np.ndarray]:
        with Env(env):
            u = PE.raw_utt(x)
            f = part.prep(u)
            w = np.asarray(part.render(f, torch.from_numpy(f["y"])[None].to(DEV), 0, u["wav"]), np.float32)
        for p in E.parts:
            p.pcache.clear()
        return w, f["f0"]

    rows: dict = {"syn": {}, "real": {}}
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    for v in val:
        x = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=EV.SR, mono=True)[0].astype(np.float32)
        x = x[: P.n_frames(len(x)) * P.H]
        d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        n = min(len(d["f0"]), len(x) // P.H)
        c = V4.short_c0(x, len(x) // P.H, 20.0)[:n] * 10.0
        loud = (d["f0"][:n] > 0) & (c >= c.max() - 25.0)
        r: dict = {"sec": n / 200.0, "T": {"pesq": float(PE.wb_pesq_opt(x, play(x, d["env"], d["per"], d["f0"]))), "uv": 0}}
        for a, env in FRONTS.items():
            w, f0 = front_copy(x, env)
            r[a] = {"pesq": float(PE.wb_pesq_opt(x, w)), "uv": drawn_unvoiced(f0, loud)}
        rows["syn"][v] = r
        print(v, json.dumps(r), flush=True)
    for name, u, _ in W.sources():
        x = u["wav"]
        n = len(x) // P.H
        fh = W.harvest(x, 55.0, 500.0, n)
        c = V4.short_c0(x, n, 20.0)[:n] * 10.0
        loud = (fh > 0) & (c >= c.max() - 25.0)
        xt = torch.from_numpy(x)
        eh = P.envelope(x, fh.astype(np.float64))
        ph = P.periodicity(xt, torch.from_numpy(fh)).cpu().numpy()
        r = {"sec": n / 200.0, "T": {"pesq": float(PE.wb_pesq_opt(x, play(x, eh, ph, fh))), "uv": 0}}
        for a, env in FRONTS.items():
            w, f0 = front_copy(x, env)
            r[a] = {"pesq": float(PE.wb_pesq_opt(x, w)), "uv": drawn_unvoiced(f0, loud)}
        rows["real"][name] = r
        print(name, json.dumps(r), flush=True)
    summ: dict = {}
    for g, rs in rows.items():
        sec = sum(r["sec"] for r in rs.values())
        summ[g] = {a: {"pesq": float(np.mean([r[a]["pesq"] for r in rs.values()])), "uv_per_s": sum(r[a]["uv"] for r in rs.values()) / sec} for a in ("T", "C", "N")}
        dp = np.array([r["N"]["pesq"] - r["C"]["pesq"] for r in rs.values()])
        summ[g]["N_minus_C"] = {"mean": float(dp.mean()), "se": float(dp.std(ddof=1) / np.sqrt(len(dp))), "n_better": int((dp > 0).sum()), "n": len(dp)}
    print("SUMMARY", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    (ROOT / os.environ.get("P133_ODIR", "results/snv_p133") / "copy.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
