"""段 P133 step i(diag): 聴き比べの本物の男声 4 人で、前段の読み(v4 / v5)と出力(製品 / cand)の高さを harvest の読みと比べ、cand だけが高さを外す区間を並べる。
    cd training && SNV_DEV=cpu SNV_FEAT=data/snv_p_feat_v4 SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 uv run --no-sync python snv_diag/p133_item8.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import soundfile as sf
import torch

import p130_where as W
import snv_f0v4 as V4
import snv_f0v5 as V5
import train_snv_p132 as TP
from p97_probe import IN, SPS

EV, P, ROOT = W.EV, W.P, W.ROOT
CK = os.environ.get("P133_CK", "results/snv_p132_t3/last.pt")
CAND = os.environ.get("P133_CAND", "cand")
EAR = ROOT / "results/snv_p133/ear"


def kinds(f: np.ndarray, ref: np.ndarray, loud: np.ndarray) -> dict:
    sc = W.cents(f, ref)
    ce = np.abs(sc)
    v = f > 0
    return {"uv": loud & ~v, "gross": loud & v & (ce > 100.0), "oct": loud & v & (np.abs(ce - 1200.0) < 150.0), "up": loud & v & (np.abs(sc - 1200.0) < 150.0), "down": loud & v & (np.abs(sc + 1200.0) < 150.0)}


def best_shift(f: np.ndarray, ref: np.ndarray, loud: np.ndarray, rng: range) -> tuple[int, np.ndarray]:
    best = None
    for d in rng:
        fs = W.shift(f, -d)
        k = kinds(fs, ref, loud)
        bad = int((k["uv"] | k["gross"]).sum())
        if best is None or bad < best[0]:
            best = (bad, d, fs)
    return best[1], best[2]


def runs(m: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out, a = [], None
    for i, q in enumerate(np.r_[m, False]):
        if q and a is None:
            a = i
        elif not q and a is not None:
            if i - a >= min_len:
                out.append((a, i))
            a = None
    return out


@torch.no_grad()
def main() -> None:
    out: dict = {}
    for idx, sp in enumerate(SPS, 1):
        x = np.fromfile(IN / sp / "in.f32", np.float32)
        x = x[: P.n_frames(len(x)) * P.H]
        n = len(x) // P.H
        h = W.harvest(x, 55.0, 500.0, n)
        c = V4.short_c0(x, n, 20.0)[:n] * 10.0
        loud = (h > 0) & (c >= c.max() - 25.0)
        os.environ.pop("SNV_F0V5", None)
        fn4, fv4, _ = V4.f0_dual_track(torch.from_numpy(x))
        os.environ["SNV_F0V5"] = CK
        z = V5.logits(torch.from_numpy(x))
        f5 = TP.decode(z[None], 0.8)[0].numpy()
        f5free = TP.decode(z[None], 0.0)[0].numpy()
        pv = torch.sigmoid(z[TP.V_ROW].double()).numpy()
        os.environ.pop("SNV_F0V5", None)
        r: dict = {"sec": n / 200.0, "loud": int(loud.sum()), "front": {}, "out": {}}
        fr: dict = {}
        for name, f in (("v4_net", fn4.numpy()), ("v4_voc", fv4.numpy()), ("v5", f5)):
            d, fs = best_shift(f[:n].astype(np.float64), h, loud, range(0, 4))
            k = kinds(fs, h, loud)
            fr[name] = (fs, k)
            r["front"][name] = {"lag": d, **{q: float(m.sum() / max(1, loud.sum())) for q, m in k.items()}}
        for ks in (0, 12):
            ref = h * 2.0 ** (ks / 12)
            oo: dict = {}
            for arm in ("product", CAND):
                w, sr = sf.read(EAR / f"raw_{arm}" / f"real{idx}_k{ks}.wav")
                assert sr == EV.SR
                g = 2.0 ** (ks / 12)
                o = W.harvest(np.asarray(w, np.float32), 55.0 * g, min(1000.0, 500.0 * g), n)
                d, fs = best_shift(o, ref, loud, range(-4, 9))
                k = kinds(fs, ref, loud)
                oo[arm] = (fs, k, d)
                r["out"][f"{'cand' if arm == CAND else arm}_k{ks}"] = {"lag": d, **{q: float(m.sum() / max(1, loud.sum())) for q, m in k.items()}}
            badc = oo[CAND][1]["uv"] | oo[CAND][1]["gross"]
            badp = oo["product"][1]["uv"] | oo["product"][1]["gross"]
            only = badc & ~badp
            onlyp = badp & ~badc
            f5s, k5 = fr["v5"]
            fb = k5["uv"] | k5["gross"]
            f4b = fr["v4_voc"][1]["uv"] | fr["v4_voc"][1]["gross"]
            r["out"][f"only_k{ks}"] = {"cand_only": float(only.sum() / max(1, loud.sum())), "product_only": float(onlyp.sum() / max(1, loud.sum())), "cand_only_front_v5_bad": float((only & fb).sum() / max(1, only.sum())), "cand_only_v5_uv": float((only & k5["uv"]).sum() / max(1, only.sum())), "cand_only_v5_gross": float((only & k5["gross"]).sum() / max(1, only.sum())), "cand_only_v4voc_bad": float((only & f4b).sum() / max(1, only.sum())), "cand_only_out_uv": float((only & oo[CAND][1]["uv"]).sum() / max(1, only.sum())), "cand_only_out_oct": float((only & oo[CAND][1]["oct"]).sum() / max(1, only.sum()))}
            if idx == 3 and ks == 12:
                segs = []
                for a, b in sorted(runs(only, 4), key=lambda q: q[0] - q[1])[:14]:
                    s = slice(a, b)
                    segs.append({"t": [round(a / 200.0, 2), round(b / 200.0, 2)], "ref_hz": round(float(np.median(h[s])), 1), "v5_hz": round(float(np.median(f5s[s])), 1), "v5_free_hz": round(float(np.median(f5free[s])), 1), "v5_pv": round(float(np.median(pv[s])), 2), "v4voc_hz": round(float(np.median(fr["v4_voc"][0][s])), 1), "v4net_hz": round(float(np.median(fr["v4_net"][0][s])), 1), "out_cand_hz": round(float(np.median(oo[CAND][0][s])), 1), "out_prod_hz": round(float(np.median(oo["product"][0][s])), 1)})
                r["item8_segments"] = sorted(segs, key=lambda q: q["t"][0])
        out[f"real{idx}"] = r
        print(f"real{idx}", json.dumps({k: q for k, q in r.items() if k != "item8_segments"}), flush=True)
    print(json.dumps(out["real3"]["item8_segments"], indent=0), flush=True)
    (ROOT / ("results/snv_p133/item8.json" if CAND == "cand" else f"results/snv_p133/item8_{CAND}.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
