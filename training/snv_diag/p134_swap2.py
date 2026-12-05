"""段 P134 step e(diag): 音量の行と包絡の低い次数を 平均 / 8 Hz 未満 / 8 Hz 以上 に分け、製品の変換 K と教師の読みの写し T の間で 1 片だけ差し替えて WavLM の対の隔たりを測る。K と教師の条件は results/snv_p134/feat/<声>.npz に保存する。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p134_swap2.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p134_swap as SW

EV, R, MK, PE, T, ROOT = SW.EV, SW.R, SW.MK, SW.PE, SW.T, SW.ROOT
FEAT = ROOT / "results/snv_p134/feat"
ROWS = {"c0": slice(0, 1), "lo": slice(1, 7)}
PIECES = ("mean", "slow", "fast")
SOS = butter(2, 8.0 / 100.0, output="sos")


def split(x: np.ndarray, act: np.ndarray) -> dict:
    m = x[:, act].mean(1, keepdims=True)
    lp = sosfiltfilt(SOS, x.astype(np.float64), axis=1).astype(np.float32)
    return {"mean": np.broadcast_to(m, x.shape).astype(np.float32), "slow": lp - m, "fast": x - lp}


def features(S: object, gen: object, v: str) -> dict:
    p = FEAT / f"{v}.npz"
    if p.exists():
        return dict(np.load(p))
    part = S.parts[0]
    refs = [PE.raw_utt(MK.lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
    st = S.structure("t" + v, refs)
    u = PE.raw_utt(MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav"))
    enr = [PE.raw_utt(MK.lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
    med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
    k_st = float(12.0 * np.log2(med(refs) / med([part.prep(q) for q in enr])))
    _, yo = S.convert(u, enr, st, k_st, with_y=True)
    src = part.prep(u)
    d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
    f0t, per_t = d["f0"].astype(np.float32), d["per"]
    if getattr(gen, "delay", 240) == 480:
        f0t, per_t = np.concatenate([f0t[:1], f0t[:-1]]), np.concatenate([per_t[:, :1], per_t[:, :-1]], 1)
    yt = T.to_y(d["env"], per_t, f0t)[:29].astype(np.float32)
    yk = yo[0, :29].float().cpu().numpy()
    f0k = (src["f0"] * 2 ** (k_st / 12)).astype(np.float32)
    n = min(yt.shape[1], yk.shape[1], len(f0t), len(f0k))
    act = yt[0, :n] > yt[0, :n].max() - 4.0
    lag = int(np.argmin([np.abs(SW.shift(yt[0, :n], dd) - yk[0, :n])[act].mean() for dd in range(0, 5)]))
    out = {"yk": yk[:, :n], "f0k": f0k[:n], "yt": SW.shift(yt[:, :n], lag), "f0t": SW.shift(f0t[:n], lag), "lag": np.int64(lag), "k_st": np.float32(k_st), "src_y": src["y"][:29, :n].astype(np.float32), "src_f0": src["f0"][:n].astype(np.float32)}
    for q in S.parts:
        q.pcache.clear()
    FEAT.mkdir(parents=True, exist_ok=True)
    np.savez(p, **out)
    return out


@torch.no_grad()
def main() -> None:
    gen = EV.load_gen()
    S = EV.Ens(MK.SYS["base"], gen)
    ssl = R.Ssl()
    voices = json.loads((R.W / "meta_base.json").read_text())["voices"]
    nv = int(os.environ.get("NV", "0"))
    voices = voices[:nv] if nv else voices
    rows: dict = {}
    for v in voices:
        xn = R.load("N", v)
        hn = ssl(xn)[12]
        f = features(S, gen, v)
        A = {"K": {"y": f["yk"], "f0": f["f0k"]}, "T": {"y": f["yt"], "f0": f["f0t"]}}
        act = f["yt"][0] > f["yt"][0].max() - 4.0
        P = {a: {r: split(A[a]["y"][sl], act) for r, sl in ROWS.items()} for a in A}

        def score(base: str, r: str | None, pc: str | None) -> float:
            oth = "T" if base == "K" else "K"
            y = A[base]["y"].copy()
            if r:
                y[ROWS[r]] = y[ROWS[r]] - P[base][r][pc] + P[oth][r][pc]
            f0 = A[base]["f0"]
            ym = torch.from_numpy(np.ascontiguousarray(y))[None].to(EV.DEV)
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(EV.DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(EV.DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            w = np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(EV.DEV), None, None), np.float32)
            h = ssl(R.lag_align(w, xn))[12]
            m = min(len(h), len(hn))
            return float(1.0 - ((h[:m] * hn[:m]).sum(1) / (np.linalg.norm(h[:m], axis=1) * np.linalg.norm(hn[:m], axis=1) + 1e-9)).mean())

        r: dict = {"K": score("K", None, None), "T": score("T", None, None)}
        for rn in ROWS:
            for pc in PIECES:
                r[f"K>{rn}_{pc}"] = score("K", rn, pc)
                r[f"T>{rn}_{pc}"] = score("T", rn, pc)
            d = A["K"]["y"][ROWS[rn]] - A["T"]["y"][ROWS[rn]]
            r[f"rms_{rn}"] = {pc: float(np.sqrt(((P["K"][rn][pc] - P["T"][rn][pc])[:, act] ** 2).mean())) for pc in PIECES} | {"all": float(np.sqrt((d[:, act] ** 2).mean()))}
        rows[v] = r
        print(v, json.dumps({a: round(q, 4) for a, q in r.items() if not a.startswith("rms")}), flush=True)
    col = lambda a: np.array([rows[v][a] for v in voices])
    den = col("K") - col("T")
    summ: dict = {"K": float(col("K").mean()), "T": float(col("T").mean())}
    for rn in ROWS:
        for pc in PIECES:
            cl, op = col("K") - col(f"K>{rn}_{pc}"), col(f"T>{rn}_{pc}") - col("T")
            summ[f"{rn}_{pc}"] = {"close": [round(float(cl.mean() / den.mean()), 3), [round(q / float(den.mean()), 3) for q in R.boot(cl)]], "open": [round(float(op.mean() / den.mean()), 3), [round(q / float(den.mean()), 3) for q in R.boot(op)]], "mean": round(float((cl.mean() + op.mean()) / 2 / den.mean()), 3)}
        summ[f"rms_{rn}"] = {pc: round(float(np.mean([rows[v][f"rms_{rn}"][pc] for v in voices])), 4) for pc in (*PIECES, "all")}
    print("SUMMARY", json.dumps(summ, indent=1), flush=True)
    (ROOT / "results/snv_p134/swap2.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
