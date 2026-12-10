"""段 P149 step e(results/snv_p149/prereg.yaml の step_e・診断・学習なし): 閉じて p < 閾のフレームで回路の c0 を源の c0 + X で抑える形が、手拍子の漏れを下げ、伴奏なしの声を動かさないか。
    cd training && [製品の環境変数] uv run --no-sync python snv_diag/p149_e.py [nv=12]
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p149"
P147 = ROOT / "results/snv_p147/bgm3.json"
XS = (0.0, 0.5, 1.0, 2.0)


def tag(fb: str) -> str:
    return "ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80+fb:{fb}" for q in "abe")


def main(nv: int) -> None:
    import librosa
    import torch
    import i13_bgm_dev_probe as B
    import snv_p1_eval as EV
    import train_snv_sep as SEP

    d = json.loads(P147.read_text())
    voices = d["voices"][:nv]
    pool = SEP.bg_split()["dev"]["music"]
    evp = json.loads((ROOT / "data/snv_sep/fsd50k_eval_sources.json").read_text())["pools"]
    load = lambda p: librosa.load(str(p), sr=B.SR, mono=True)[0].astype(np.float64)
    gen = EV.load_gen()
    s = EV.System(tag("anchmu"), gen)
    p0 = s.parts[0]
    thr = float(getattr(p0.sep, "inst_thr", None) or p0.sep.thr)
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    tgt = meta["targets"][0]
    tref = [EV.utt(f"a0/{tgt}_{j}") for j in (0, 1, 2)]
    H, a = B.P.H, int(B.LEAD * B.SR)
    name, kind, lead, lvl = B.parse("claplead15")
    rows = []
    for vi, vv in enumerate(voices):
        wavs = sorted((ROOT / "data/snv_e1" / vv).glob("t*.wav"))
        xs, xr = load(wavs[0]), [load(p) for p in wavs[1:4]]
        clean, z = B.with_events(xs, evp["clap"], 1 + vi, lead, lvl, 3)
        st_n = [B.utt_of(B.with_events(x, evp["clap"], 7 + j, False, lvl, 4)[1]) for j, x in enumerate(xr)]
        st_c = [B.utt_of(x) for x in xr]
        res: dict = {"voice": vv}
        for cn, sig, st in (("clap", z, st_n), ("clean", clean, st_c)):
            u = B.utt_of(sig)
            S = s.structure(f"t|{tgt}", tref)
            with torch.no_grad():
                w0, yo = s.convert(u, st, S, 0, with_y=True)
            w0 = np.asarray(w0, np.float64)
            f = p0.prep(u)
            Tn = min(len(f["gate"]), yo.shape[-1], len(w0) // H)
            t = np.arange(Tn)
            sp = (t >= a // H) & (t < (a + len(xs)) // H)
            low = (f["gate"][:Tn] <= 0.5) & (f["gate_p"][:Tn] < thr)
            cs = np.asarray(f["y"][0][:Tn], np.float64)
            co = yo[0, 0, :Tn].double().cpu().numpy()
            e0 = (w0[: Tn * H].reshape(Tn, H) ** 2).mean(1)
            wav = EV.src_wav(u) if (getattr(gen, "fast", 0) or getattr(gen, "msub", 0)) else None
            r: dict = {"base": B.pad_stats(w0, len(xs)), "frac_low_pad": float(low[~sp].mean()), "frac_low_sp": float(low[sp].mean())}
            gap = co - cs
            for X in XS:
                m = low & (gap > X)
                y2 = yo.clone()
                y2[0, 0, :Tn] = torch.from_numpy(np.where(m, cs + X, co)).to(y2)
                w = np.asarray(p0.render(f, y2, 0, wav), np.float64)
                n = min(len(w), len(w0))
                dsp = ((w[a:a + len(xs)] - w0[a:a + len(xs)]) ** 2).sum() / max((w0[a:a + len(xs)] ** 2).sum(), 1e-30)
                ps = B.pad_stats(w, len(xs))
                r[str(X)] = {"pad_abs_db": ps["pad_abs_db"], "sp_abs_db": ps["sp_abs_db"], "frac_sp": float(m[sp].mean()), "pow_sp": float(e0[m & sp].sum() / max(e0[sp].sum(), 1e-30)), "frac_pad": float(m[~sp].mean()), "pow_pad_leak": float(e0[m & ~sp].sum() / max(e0[~sp].sum(), 1e-30)), "diff_sp_db": float(10 * np.log10(dsp + 1e-30)), "n": n}
            res[cn] = r
            for q in s.parts:
                q.pcache.clear()
        rows.append(res)
        print(json.dumps({"voice": vv, "clap_base": res["clap"]["base"]["pad_abs_db"]} | {X: (round(res["clap"][str(X)]["pad_abs_db"] - res["clap"]["base"]["pad_abs_db"], 2), round(res["clean"][str(X)]["frac_sp"], 4), round(res["clean"][str(X)]["pow_sp"], 4), round(res["clean"][str(X)]["diff_sp_db"], 1)) for X in XS}, ensure_ascii=False), flush=True)
    summ: dict = {}
    for X in XS:
        k = str(X)
        dpad = np.array([r["clap"][k]["pad_abs_db"] - r["clap"]["base"]["pad_abs_db"] for r in rows])
        summ[k] = {"clap_pad_abs_change_mean": round(float(dpad.mean()), 2), "clap_pad_abs_change_median": round(float(np.median(dpad)), 2), "clap_pow_pad_leak_mean": round(float(np.mean([r["clap"][k]["pow_pad_leak"] for r in rows])), 3),
                   "clean_frac_sp_mean": round(float(np.mean([r["clean"][k]["frac_sp"] for r in rows])), 4), "clean_frac_sp_max": round(float(np.max([r["clean"][k]["frac_sp"] for r in rows])), 4), "clean_pow_sp_mean": round(float(np.mean([r["clean"][k]["pow_sp"] for r in rows])), 4),
                   "clean_diff_sp_db_mean": round(float(np.mean([r["clean"][k]["diff_sp_db"] for r in rows])), 1), "clean_diff_sp_db_max": round(float(np.max([r["clean"][k]["diff_sp_db"] for r in rows])), 1), "clap_sp_abs_change_mean": round(float(np.mean([r["clap"][k]["sp_abs_db"] - r["clap"]["base"]["sp_abs_db"] for r in rows])), 3)}
        summ[k]["ok"] = bool(summ[k]["clap_pad_abs_change_mean"] <= -2.0 and summ[k]["clean_frac_sp_mean"] <= 0.02 and summ[k]["clean_pow_sp_mean"] <= 0.01)
    summ["branch"] = "E_clamp" if any(summ[str(X)]["ok"] for X in XS) else "E_none"
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    (O / "e_design.json").write_text(json.dumps({"rows": rows, "summary": summ}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    main(int(opt.get("nv", "12")))
