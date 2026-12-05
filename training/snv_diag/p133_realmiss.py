"""段 P133 step a3(diag): 本物の男声 16 本と合成の検証の男声で、前段 v5 が音量の在る有声を無声と読むフレームを、基準の確かさ(harvest と pyin の一致)・有声の確率・高さの帯・有声の島の端か内側かで分ける。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_F0V5=results/snv_p132_t3/last.pt uv run --no-sync python snv_diag/p133_realmiss.py
"""
from __future__ import annotations

import json

import librosa
import numpy as np
import torch

import p130_where as W
import snv_f0v4 as V4
import snv_f0v5 as V5
import train_snv_p132 as TP

EV, P, ROOT = W.EV, W.P, W.ROOT
THR = 0.8
PB = ((0.0, 0.2), (0.2, 0.5), (0.5, 0.8))
FB = ((0.0, 80.0), (80.0, 120.0), (120.0, 200.0), (200.0, 1e9))
EDGE = 4


def edge_mask(v: np.ndarray, k: int) -> np.ndarray:
    e = np.zeros(len(v), bool)
    ch = np.flatnonzero(np.diff(v.astype(np.int8)) != 0) + 1
    for c in ch:
        e[max(0, c - k): c + k] = True
    return e & v


def tally(acc: dict, x: np.ndarray, h: np.ndarray, agree: np.ndarray) -> dict:
    n = len(h)
    z = V5.logits(torch.from_numpy(x))
    pv = torch.sigmoid(z[TP.V_ROW].double()).numpy()
    f = TP.decode(z[None], THR)[0].numpy()
    m = min(n, len(f))
    c = V4.short_c0(x, n, 20.0)[:m] * 10.0
    hv = h[:m] > 0
    loud = hv & (c >= c.max() - 25.0)
    best = None
    for d in range(0, 4):
        fs, ps = W.shift(f[:m], -d), W.shift(pv[:m], -d)
        k = int((loud & (fs <= 0)).sum())
        if best is None or k < best[0]:
            best = (k, d, fs, ps)
    _, d, fs, ps = best
    miss = loud & (fs <= 0)
    ag = agree[:m]
    ed = edge_mask(hv, EDGE)
    r = {"sec": m / 200.0, "loud": int(loud.sum()), "miss": int(miss.sum()), "lag": d, "agree_loud": int((loud & ag).sum()), "miss_agree": int((miss & ag).sum()), "miss_edge": int((miss & ed).sum()), "edge_loud": int((loud & ed).sum())}
    for lo, hi in PB:
        r[f"miss_p{lo}-{hi}"] = int((miss & (ps >= lo) & (ps < hi)).sum())
    for lo, hi in FB:
        b = (h[:m] >= lo) & (h[:m] < hi)
        r[f"loud_f{int(lo)}"] = int((loud & b).sum())
        r[f"miss_f{int(lo)}"] = int((miss & b).sum())
    for q in (0.5, 0.65):
        r[f"miss_thr{q}"] = int((loud & (ps < q)).sum())
    for k, q in r.items():
        if k != "lag":
            acc[k] = acc.get(k, 0) + q
    return r


def summ(a: dict) -> dict:
    s, ms = a["sec"], max(1, a["miss"])
    o = {"miss_per_s": a["miss"] / s, "miss_rate": a["miss"] / max(1, a["loud"]), "miss_rate_where_refs_agree": a["miss_agree"] / max(1, a["agree_loud"]), "miss_rate_where_refs_disagree": (a["miss"] - a["miss_agree"]) / max(1, a["loud"] - a["agree_loud"]), "share_refs_disagree": 1.0 - a["miss_agree"] / ms, "share_edge": a["miss_edge"] / ms, "edge_share_of_loud": a["edge_loud"] / max(1, a["loud"])}
    o["share_by_p"] = {f"{lo}-{hi}": a[f"miss_p{lo}-{hi}"] / ms for lo, hi in PB}
    o["miss_rate_by_f0"] = {f"{int(lo)}+": a[f"miss_f{int(lo)}"] / max(1, a[f"loud_f{int(lo)}"]) for lo, _ in FB}
    o["loud_share_by_f0"] = {f"{int(lo)}+": a[f"loud_f{int(lo)}"] / max(1, a["loud"]) for lo, _ in FB}
    o["miss_per_s_at_thr"] = {"0.5": a["miss_thr0.5"] / s, "0.65": a["miss_thr0.65"] / s, "0.8": a["miss"] / s}
    return o


@torch.no_grad()
def main() -> None:
    out: dict = {"rows": {}}
    acc: dict = {"real": {}, "syn_m": {}}
    for name, u, _ in W.sources():
        x = u["wav"]
        n = len(x) // P.H
        h, ag, _ = W.reference(x, n)
        out["rows"][name] = tally(acc["real"], x, h, ag)
        print(name, json.dumps(out["rows"][name]), flush=True)
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    for v in [q for q in val if q.startswith("em")]:
        x = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=EV.SR, mono=True)[0].astype(np.float32)
        x = x[: P.n_frames(len(x)) * P.H]
        n = len(x) // P.H
        h, ag, _ = W.reference(x, n)
        out["rows"]["syn_" + v] = tally(acc["syn_m"], x, h, ag)
        print(v, json.dumps(out["rows"]["syn_" + v]), flush=True)
    out["summary"] = {g: summ(a) for g, a in acc.items()}
    print("SUMMARY", json.dumps(out["summary"], ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p133/realmiss.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
