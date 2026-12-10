"""段 P149 step g(results/snv_p149/prereg.yaml の step_g・腕 2 の検査 I・学習なし): 合成の演奏 対 本物の伴奏 を分ける CPC の文脈の線形の探りが、本物の音素の無い発声(JNV)と本物の男声(devB)を伴奏の側に置く率。
    cd training && [製品の環境変数] uv run --no-sync python snv_diag/p149_g.py [chain=none|v2]   (v2 = step g2・合成の演奏に段 D5 の録音の鎖)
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
NV = ("cry", "laugh", "mixed", "moan", "pant", "scream", "sigh")
CAP = 40000


def main(chain: str) -> None:
    import librosa
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import i13_bgm_dev_probe as B
    import snv_p1_eval as EV
    import train_snv_p1 as T
    import train_snv_sep as SEP
    import snv_d5_chain as D5

    DEV = EV.DEV
    gen = EV.load_gen()
    s = EV.System("ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80+fb:anchmu" for q in "abe"), gen)
    p = s.parts[0]
    thr = float(getattr(p.sep, "inst_thr", None) or p.sep.thr)
    H = B.P.H
    g = np.random.default_rng(0)
    load = lambda q: librosa.load(str(q), sr=B.SR, mono=True)[0].astype(np.float64)

    def frames(x: np.ndarray, room: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if room is not None:
            x = D5.apply(x, room, g).astype(np.float64)
        x = x / (np.sqrt((x ** 2).mean()) + 1e-12) * 0.05 * 10 ** (g.uniform(-20, 10) / 20)
        x = np.clip(x, -1.0, 1.0)
        u = B.utt_of(x)
        f = p.prep(u)
        y = torch.from_numpy(f["y"])[None].to(DEV)
        v = torch.from_numpy(f["v"])[None].to(DEV)
        yy = torch.from_numpy(p.warp(p.cy(f))["y"])[None].to(DEV) if p.aw or p.cs or p.envc else y
        with torch.no_grad():
            c = p.Pl.ctx(yy, v)[0].T.float().cpu().numpy()
        Tn = min(len(c), len(f["gate"]), len(x) // H)
        ec = 10 * np.log10((x[: Tn * H].reshape(Tn, H) ** 2).mean(1) + 1e-12)
        act = (ec > np.percentile(ec, 99) - 40) & (ec > -70)
        low = (f["gate"][:Tn] <= 0.5) & (f["gate_p"][:Tn] < thr)
        m = act & low
        p.pcache.clear()
        return c[:Tn][m], 10 ** (ec[m] / 10), f["v"][:Tn][m] > 0.5

    def collect(name: str, paths: list, dur: float | None = None, syn: bool = False) -> tuple[np.ndarray, np.ndarray, list, np.ndarray]:
        cs, ws, idx, vs = [], [], [], []
        for i, q in enumerate(paths):
            x = SEP.read_bg(str(q), int(dur * B.SR), g) if dur else load(q)
            room = D5.room(Path(q).parent.name, int(g.integers(0, 4))) if syn and chain == "v2" else None
            c, w, vv = frames(x, room)
            cs.append(c)
            ws.append(w)
            vs.append(vv)
            idx += [i] * len(c)
        print(name, len(paths), sum(len(c) for c in cs), flush=True)
        return np.concatenate(cs), np.concatenate(ws), idx, np.concatenate(vs)

    split = json.loads((ROOT / "results/snv_p144a_c/split.json").read_text())
    tr_v = [split["train"][i] for i in g.choice(len(split["train"]), 48, replace=False)]
    perf = lambda vs: [ROOT / "data/snv_e1nv" / v / f"{k}_0.wav" for v in vs for k in NV] + [sorted((ROOT / "data/snv_e1" / v).glob("t*.wav"))[0] for v in vs]
    bs = SEP.bg_split()
    fd = json.loads(SEP.FSD_DEV.read_text())["files"]
    fsd_tr = [f["path"] for f in fd if zlib.crc32(f"fsd|{f.get('uploader')}".encode()) % 5 != 0]
    ev = json.loads((ROOT / "data/snv_sep/fsd50k_eval_sources.json").read_text())["pools"]
    pick = lambda xs, n: [xs[i] for i in g.choice(len(xs), min(n, len(xs)), replace=False)]
    man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
    devb = [T.FEAT / f"cv/{q['speaker']}_s0.wav" for q in man["speakers"] if q["split"] == "devB"]
    jnv = sorted((ROOT / "data/jnv/JNV").glob("*/*.wav"))
    sets = {
        "tr_perf": collect("tr_perf", perf(tr_v), syn=True),
        "tr_acc": collect("tr_acc", pick(bs["train"]["music"], 150) + pick(bs["train"]["noise"], 150) + pick(fsd_tr, 150), 3.0),
        "te_perf_syn": collect("te_perf_syn", perf(split["val"][:12]), syn=True),
        "te_acc": collect("te_acc", pick(bs["dev"]["music"], 50) + pick(bs["dev"]["noise"], 50) + list(ev["clap"]) + pick(ev["op"], 50), 3.0),
        "te_jnv": collect("te_jnv", jnv),
        "te_devb": collect("te_devb", [q for q in devb if q.exists()]),
    }
    sub = lambda c: c[g.choice(len(c), min(CAP, len(c)), replace=False)]
    xa, xb = sub(sets["tr_perf"][0]), sub(sets["tr_acc"][0])
    sc = StandardScaler().fit(np.concatenate([xa, xb]))
    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(sc.transform(np.concatenate([xa, xb])), np.r_[np.zeros(len(xa)), np.ones(len(xb))])
    out: dict = {}
    for k, (c, w, idx, vv) in sets.items():
        pa = clf.predict_proba(sc.transform(c))[:, 1] > 0.5
        out[k] = {"frames": int(len(c)), "acc_side_frac": round(float(pa.mean()), 4), "acc_side_pow": round(float((w * pa).sum() / w.sum()), 4)}
        for vk, vm in (("voiced", vv), ("unvoiced", ~vv)):
            out[k][f"acc_side_pow_{vk}"] = round(float((w * pa)[vm].sum() / max(w[vm].sum(), 1e-30)), 4) if vm.any() else None
    jn = [q.parent.name for q in jnv]
    jc, jw, ji, _ = sets["te_jnv"]
    jp = clf.predict_proba(sc.transform(jc))[:, 1] > 0.5
    ji = np.array(ji)
    out["te_jnv_by_speaker"] = {sp: round(float((jw * jp)[np.isin(ji, [i for i, n in enumerate(jn) if n == sp])].sum() / max(jw[np.isin(ji, [i for i, n in enumerate(jn) if n == sp])].sum(), 1e-30)), 4) for sp in sorted(set(jn))}
    ctl = out["te_perf_syn"]["acc_side_pow"] <= 0.05 and out["te_acc"]["acc_side_pow"] >= 0.80
    rj, rd, rs = out["te_jnv"]["acc_side_pow"], out["te_devb"]["acc_side_pow"], out["te_perf_syn"]["acc_side_pow"]
    out["branch"] = "I_inconclusive" if not ctl else "I_fail" if max(rj, rd) >= 0.30 else "I_pass" if rj <= 0.10 and rd <= 0.10 and rj <= rs + 0.05 and rd <= rs + 0.05 else "I_weak"
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / ("g_audit.json" if chain == "none" else f"g2_audit_{chain}.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    main(opt.get("chain", "none"))
