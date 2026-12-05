"""段 P133 step f(diag): 着地 M の較正。目標の 24 声の発話を教師の読みで高さだけ下げて描き、有声の穴の量(T0 / T15 / T30)と前段の読み(C = v4・N = v5)で、当たりの率がどう動くかを測る。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p133_ruler.py
"""
from __future__ import annotations

import json
import os

import librosa
import numpy as np
import torch

import p130_where as W
import train_snv_p1 as T
from p133_copy import FRONTS, Env
from snv_a0_measure import load, to16
from snv_a0b_measure import proj
from snv_n0_measure import trim

EV, P, PE, DEV, ROOT = W.EV, W.P, W.PE, W.DEV, W.ROOT
JS = tuple(range(3, 14))
SHIFTS = (0, -5, -12)
HOLES = {"T0": 0.0, "T15": 0.15, "T30": 0.30}
ARMS = ("T0", "T15", "T30", "C", "N")


def punch(f: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    f = f.copy()
    v = np.flatnonzero(f > 0)
    want = int(round(rate * len(v)))
    done = 0
    for _ in range(10000):
        if done >= want:
            break
        a = int(rng.choice(v))
        b = a + int(rng.integers(8, 25))
        done += int((f[a:b] > 0).sum())
        f[a:b] = 0.0
    return f


def boot(d: np.ndarray, grp: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    gs = np.unique(grp)
    m = np.array([d[grp == g].mean() for g in gs])
    bs = np.array([m[rng.integers(0, len(m), len(m))].mean() for _ in range(10000)])
    return {"diff": round(float(m.mean()), 4), "se": round(float(bs.std()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}


@torch.no_grad()
def main() -> None:
    from speechbrain.inference.speaker import EncoderClassifier

    gen = EV.load_gen()
    E = EV.Ens(W.SYS, gen)
    part = E.parts[0]
    d480 = getattr(gen, "delay", 240) == 480
    ec = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ROOT / "training/hf_models/spkrec-ecapa"), run_opts={"device": DEV})
    Tz = np.load(ROOT / "data/snv_e1_feat/ecapa_lda_T.npz")

    def emb(y16: np.ndarray) -> np.ndarray:
        e = ec.encode_batch(torch.from_numpy(y16).float()[None].to(DEV)).reshape(-1)
        return proj(torch.nn.functional.normalize(e, dim=0).cpu().numpy(), (Tz["mu"], Tz["scalings"]))

    all_t = json.loads((EV.A1 / "convert_meta.json").read_text())["targets"]
    Et = np.stack([emb(np.concatenate([to16(*load(EV.A0 / f"wav/{v}_{j}.wav")).astype(np.float32) for j in (0, 1, 2)])) for v in all_t])
    w16 = lambda w: to16(np.asarray(w, np.float64), EV.SR).astype(np.float32)

    def judge(w: np.ndarray, i: int) -> tuple[int, float]:
        s = Et @ emb(trim(w16(w)))
        return int(int(np.argmax(s)) == i), float(s[i] - np.max(np.delete(s, i)))

    def play(x: np.ndarray, f0: np.ndarray, k: int) -> np.ndarray:
        env = P.envelope(x, f0.astype(np.float64))
        per = P.periodicity(torch.from_numpy(x), torch.from_numpy(f0)).cpu().numpy()
        f0 = f0.astype(np.float32)
        if d480:
            f0, per = np.concatenate([f0[:1], f0[:-1]]), np.concatenate([per[:, :1], per[:, :-1]], 1)
        y = T.to_y(env, per, f0)[:29]
        ym = torch.from_numpy(np.ascontiguousarray(y))[None].to(DEV).float()
        vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(DEV)
        lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(DEV) + k * T.LN2_12 * vv
        cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
        return np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0 * 2 ** (k / 12)))[None].to(DEV), x, f0), np.float32)

    rows: list[dict] = []
    smoke = int(os.environ.get("P133_RULER_SMOKE", "0"))
    for i, v in enumerate(all_t[:smoke] if smoke else all_t):
        for j in JS[:1] if smoke else JS:
            x = librosa.load(str(EV.A0 / f"wav/{v}_{j}.wav"), sr=EV.SR, mono=True)[0].astype(np.float32)
            x = x[: P.n_frames(len(x)) * P.H]
            n = len(x) // P.H
            fh = W.harvest(x, 80.0, 800.0, n)
            rng = np.random.default_rng(1000 * i + j)
            reads = {a: punch(fh, h, rng) if h > 0 else fh for a, h in HOLES.items()}
            fr: dict = {}
            for a, env in (("C", FRONTS["C"]), ("N", FRONTS["N"])):
                with Env(env):
                    u = PE.raw_utt(x)
                    fr[a] = (u, part.prep(u))
                for p in E.parts:
                    p.pcache.clear()
            loud = fh > 0
            r: dict = {"tgt": v, "j": j, "vfrac": {a: float((f[:n][loud] > 0).mean()) for a, f in reads.items()} | {a: float((q[1]["f0"][:n][loud[: len(q[1]["f0"])]] > 0).mean()) for a, q in fr.items()}}
            for k in SHIFTS:
                for a in ARMS:
                    if a in reads:
                        w = play(x, reads[a], k)
                    else:
                        u, f = fr[a]
                        with Env(FRONTS[a]):
                            w = np.asarray(part.render(f, torch.from_numpy(f["y"])[None].to(DEV), k, u["wav"]), np.float32)
                    r[f"{a}_s{k}"] = judge(w, i)
            rows.append(r)
        print(v, json.dumps({q: round(float(np.mean([r[q][0] for r in rows[-len(JS):]])), 2) for q in rows[-1] if q not in ("tgt", "j", "vfrac")}), flush=True)
    grp = np.array([r["tgt"] for r in rows])
    out: dict = {"n": len(rows), "vfrac": {a: round(float(np.mean([r["vfrac"][a] for r in rows])), 4) for a in ARMS}, "M": {}, "margin": {}, "pairs": {}}
    for k in SHIFTS:
        out["M"][f"s{k}"] = {a: round(float(np.mean([r[f"{a}_s{k}"][0] for r in rows])), 4) for a in ARMS}
        out["margin"][f"s{k}"] = {a: round(float(np.mean([r[f"{a}_s{k}"][1] for r in rows])), 4) for a in ARMS}
        for a, b in (("T30", "T0"), ("T15", "T0"), ("C", "N"), ("N", "T0")):
            out["pairs"][f"{a}-{b}_s{k}"] = {"m": boot(np.array([r[f"{a}_s{k}"][0] - r[f"{b}_s{k}"][0] for r in rows], float), grp), "margin": boot(np.array([r[f"{a}_s{k}"][1] - r[f"{b}_s{k}"][1] for r in rows], float), grp)}
    print("SUMMARY", json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    if not smoke:
        (ROOT / "results/snv_p133/ruler.json").write_text(json.dumps({"summary": out, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
