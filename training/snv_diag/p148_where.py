"""段 P148 step a(学習なし・results/snv_p148/prereg.yaml): 伴奏だけの時間の漏れを門の開閉で分ける。段 P147 の 108 試行 × lead0・claplead15 を i13_bgm_dev_probe.py と同じ手順で作り直し(ASR なし)、
声の無い時間のフレームの出力の power を門の開いた / 閉じたフレームに分ける。変種 orc = 声の無い時間の全てのフレームで門を開いた扱い(診断専用)。
    cd training && bash snv_diag/p148_a.sh                       (arm=run・環境は p147_run.sh と同じ)
    cd training && uv run --no-sync python snv_diag/p148_where.py arm=judge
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
O = ROOT / "results/snv_p148"
P147 = ROOT / "results/snv_p147/bgm3.json"
SYSN = {"133": "C5F", "144": "K64", "145": "K128"}


def short(tag: str) -> str:
    return SYSN[tag.split("snv_p")[1][:3]]


def split_pad(w: np.ndarray, gate: np.ndarray, a: int, n_speech: int, H: int) -> dict:
    Tn = min(len(gate), len(w) // H)
    e = (w[: Tn * H].astype(np.float64).reshape(Tn, H) ** 2).mean(1)
    t = np.arange(Tn)
    pad = (t < a // H) | (t >= (a + n_speech) // H)
    op = gate[:Tn] > 0.5
    n = max(int(pad.sum()), 1)
    return {"E_open": float(e[pad & op].sum() / n), "E_closed": float(e[pad & ~op].sum() / n), "n_pad": int(pad.sum()), "n_closed": int((pad & ~op).sum())}


def run() -> None:
    import librosa
    import torch
    import i13_bgm_dev_probe as B
    import snv_p1_eval as EV
    import train_snv_sep as SEP

    d = json.loads(P147.read_text())
    voices, tags = d["voices"], d["tags"]
    ref = {(r["cond"], r["voice"], r["tgt"], short(r["sys"])): r["pad_db"] for r in d["rows"] if "pad_db" in r}
    pool = SEP.bg_split()["dev"]["music"]
    evp = json.loads((ROOT / "data/snv_sep/fsd50k_eval_sources.json").read_text())["pools"]
    load = lambda p: librosa.load(str(p), sr=B.SR, mono=True)[0].astype(np.float64)
    gen = EV.load_gen()
    systems = [EV.System(t, gen) for t in tags]
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    tgts = meta["targets"][:2]
    trefs = {t: [EV.utt(f"a0/{t}_{j}") for j in (0, 1, 2)] for t in tgts}
    conds = [B.parse(c) for c in d["conds"]]
    H, a = B.P.H, int(B.LEAD * B.SR)

    def degrade(x: np.ndarray, kind: str, lead: bool, lvl: float, src: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        if kind in ("mus", "lead"):
            return B.with_music(x, src, seed, lead, lvl)
        return B.with_events(x, evp["clap" if kind.startswith("clap") else "op"], seed, lead, lvl, 3 if lead else 4)

    rows: list = []
    fo = open(O / "a_rows.jsonl", "w")
    for vi, vv in enumerate(voices):
        wavs = sorted((ROOT / "data/snv_e1" / vv).glob("t*.wav"))
        xs, xr = load(wavs[0]), [load(p) for p in wavs[1:4]]
        src = pool[zlib.crc32(vv.encode()) % len(pool)]
        for name, kind, lead, lvl in conds:
            kst = kind if kind in ("mus", "lead") else kind.replace("lead", "")
            st = [B.utt_of(degrade(x, kst, False, lvl, src, 7 + j)[1]) for j, x in enumerate(xr)]
            _, z = degrade(xs, kind, lead, lvl, src, 1 + vi)
            u = B.utt_of(z)
            u2 = dict(u)
            for s in systems:
                parts = getattr(s, "parts", [s])
                f = parts[0].prep(u)
                Tn = len(f["gate"])
                t = np.arange(Tn)
                padm = (t < a // H) | (t >= (a + len(xs)) // H)
                g2 = np.where(padm, 1.0, f["gate"]).astype(np.float32)
                for p in parts:
                    p.pcache[id(u2)] = (u2, p.prep(u) | {"gate": g2})
                op = f["gate"][:Tn] > 0.5
                vfl = f["v"][:Tn] > 0.5
                gp = f["gate_p"][:Tn]
                info = {"closed_frac": round(float((padm & ~op).sum() / max(padm.sum(), 1)), 4), "v_in_closed": round(float((padm & ~op & vfl).sum() / max((padm & ~op).sum(), 1)), 4),
                        "gp_closed_q": [round(float(q), 3) for q in np.quantile(gp[padm & ~op], [0.1, 0.5, 0.9])] if (padm & ~op).any() else None}
                for tgt in [None] + tgts:
                    S = s.structure(f"self|{name}|{vv}", st) if tgt is None else s.structure(f"t|{tgt}", trefs[tgt])
                    for var, uu in (("act", u), ("orc", u2)):
                        with torch.no_grad():
                            w = np.asarray(s.convert(uu, st, S, 0), np.float64)
                        ps = B.pad_stats(w, len(xs))
                        r = {"cond": name, "voice": vv, "tgt": tgt, "sys": short(s.tag), "var": var, "pad_db": ps["pad_db"], "pad_abs_db": ps["pad_abs_db"], "sp_abs_db": ps["sp_abs_db"]} | split_pad(w, f["gate"], a, len(xs), H) | info
                        if var == "act":
                            r["pad_db_p147"] = ref[(name, vv, tgt, short(s.tag))]
                        rows.append(r)
                        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                        fo.flush()
            for s in systems:
                for p in getattr(s, "parts", [s]):
                    p.pcache.clear()
        print(vi, vv, flush=True)
    (O / "a_rows.json").write_text(json.dumps(rows, ensure_ascii=False))


def run2() -> None:
    import librosa
    import torch
    import i13_bgm_dev_probe as B
    import snv_p1_eval as EV
    import train_snv_sep as SEP

    d = json.loads(P147.read_text())
    voices, tags = d["voices"], d["tags"]
    pool = SEP.bg_split()["dev"]["music"]
    evp = json.loads((ROOT / "data/snv_sep/fsd50k_eval_sources.json").read_text())["pools"]
    load = lambda p: librosa.load(str(p), sr=B.SR, mono=True)[0].astype(np.float64)
    gen = EV.load_gen()
    systems = [EV.System(t, gen) for t in tags]
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    tgts = meta["targets"][:2]
    trefs = {t: [EV.utt(f"a0/{t}_{j}") for j in (0, 1, 2)] for t in tgts}
    conds = [B.parse(c) for c in d["conds"]]
    H, a = B.P.H, int(B.LEAD * B.SR)

    def degrade(x: np.ndarray, kind: str, lead: bool, lvl: float, src: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        if kind in ("mus", "lead"):
            return B.with_music(x, src, seed, lead, lvl)
        return B.with_events(x, evp["clap" if kind.startswith("clap") else "op"], seed, lead, lvl, 3 if lead else 4)

    rows: list = []
    fo = open(O / "a2_rows.jsonl", "w")
    for vi, vv in enumerate(voices):
        wavs = sorted((ROOT / "data/snv_e1" / vv).glob("t*.wav"))
        xs, xr = load(wavs[0]), [load(p) for p in wavs[1:4]]
        src = pool[zlib.crc32(vv.encode()) % len(pool)]
        for name, kind, lead, lvl in conds:
            kst = kind if kind in ("mus", "lead") else kind.replace("lead", "")
            st = [B.utt_of(degrade(x, kst, False, lvl, src, 7 + j)[1]) for j, x in enumerate(xr)]
            _, z = degrade(xs, kind, lead, lvl, src, 1 + vi)
            u = B.utt_of(z)
            u2 = dict(u)
            for s in systems:
                parts = getattr(s, "parts", [s])
                f = parts[0].prep(u)
                thr = float(getattr(parts[0].sep, "inst_thr", None) or getattr(parts[0].sep, "thr", 0.8))
                Tn = len(f["gate"])
                t = np.arange(Tn)
                padm = (t < a // H) | (t >= (a + len(xs)) // H)
                op = f["gate"][:Tn] > 0.5
                ins = f["gate_p"][:Tn] >= thr
                g2 = (op | ins).astype(np.float32)
                for p in parts:
                    p.pcache[id(u2)] = (u2, p.prep(u) | {"gate": g2})
                info = {"thr": thr, "sw_pad_frac": round(float((padm & ins & ~op).sum() / max(padm.sum(), 1)), 4), "sw_speech_frac": round(float((~padm & ins & ~op).sum() / max((~padm).sum(), 1)), 4)}
                for tgt in [None] + tgts:
                    S = s.structure(f"self|{name}|{vv}", st) if tgt is None else s.structure(f"t|{tgt}", trefs[tgt])
                    with torch.no_grad():
                        w = np.asarray(s.convert(u2, st, S, 0), np.float64)
                    ps = B.pad_stats(w, len(xs))
                    r = {"cond": name, "voice": vv, "tgt": tgt, "sys": short(s.tag), "var": "ian", "pad_db": ps["pad_db"], "pad_abs_db": ps["pad_abs_db"], "sp_abs_db": ps["sp_abs_db"]} | split_pad(w, g2, a, len(xs), H) | info
                    rows.append(r)
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fo.flush()
            for s in systems:
                for p in getattr(s, "parts", [s]):
                    p.pcache.clear()
        print(vi, vv, flush=True)
    (O / "a2_rows.json").write_text(json.dumps(rows, ensure_ascii=False))


def judge2() -> dict:
    act = {(r["cond"], r["voice"], r["tgt"], r["sys"]): r for r in json.loads((O / "a_rows.json").read_text()) if r["var"] == "act"}
    ian = {(r["cond"], r["voice"], r["tgt"], r["sys"]): r for r in json.loads((O / "a2_rows.json").read_text())}
    g = np.random.default_rng(0)
    out: dict = {"ian_minus_act": {}, "gap_under_ian": {}, "switch": {}}
    for cond in dict.fromkeys(k[0] for k in ian):
        ks = sorted({k[:3] for k in ian if k[0] == cond}, key=str)
        vs = sorted({k[1] for k in ks})
        grp = np.array([vs.index(k[1]) for k in ks])
        for s in ("C5F", "K64", "K128"):
            res = {}
            for q in ("pad_abs_db", "sp_abs_db", "pad_db"):
                dv = np.array([ian[k + (s,)][q] - act[k + (s,)][q] for k in ks])
                res[q] = {"mean": round(float(dv.mean()), 3), "ci95": boot(dv, grp, len(vs), g)}
            out["ian_minus_act"][f"{cond}|{s}"] = res
        for a_, b_ in (("K64", "C5F"), ("K128", "C5F"), ("K128", "K64")):
            dv = np.array([ian[k + (a_,)]["pad_abs_db"] - ian[k + (b_,)]["pad_abs_db"] for k in ks])
            dv0 = np.array([act[k + (a_,)]["pad_abs_db"] - act[k + (b_,)]["pad_abs_db"] for k in ks])
            out["gap_under_ian"][f"{cond}|{a_}-{b_}"] = {"ian": round(float(dv.mean()), 3), "ian_ci95": boot(dv, grp, len(vs), g), "act": round(float(dv0.mean()), 3)}
        out["switch"][cond] = {"sw_pad_frac_mean": round(float(np.mean([ian[k + ("K64",)]["sw_pad_frac"] for k in ks])), 4), "sw_speech_frac_mean": round(float(np.mean([ian[k + ("K64",)]["sw_speech_frac"] for k in ks])), 4)}
    ok = [c for c in out["switch"] if out["ian_minus_act"][f"{c}|K64"]["pad_abs_db"]["mean"] <= -1.0 and out["ian_minus_act"][f"{c}|K64"]["pad_abs_db"]["ci95"][1] < 0]
    out["branch"] = "I_pass" if ok else "I_none"
    out["pass_conds"] = ok
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "a2_judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def boot(dv: np.ndarray, grp: np.ndarray, nv: int, g: np.random.Generator) -> list[float]:
    bs = [np.concatenate([dv[grp == i] for i in g.integers(0, nv, nv)]).mean() for _ in range(4000)]
    return [round(float(np.quantile(bs, q)), 3) for q in (0.025, 0.975)]


def judge() -> dict:
    rows = json.loads((O / "a_rows.json").read_text())
    act = [r for r in rows if r["var"] == "act"]
    rep = max(abs(r["pad_db"] - r["pad_db_p147"]) for r in act)
    by: dict = {}
    for r in rows:
        by.setdefault((r["cond"], r["voice"], r["tgt"], r["var"]), {})[r["sys"]] = r
    g = np.random.default_rng(0)
    out: dict = {"repro_max_abs_db": round(rep, 3), "pairs": {}, "orc": {}, "frames": {}}
    db = lambda x: 10 * np.log10(max(x, 1e-12))
    for cond in dict.fromkeys(r["cond"] for r in rows):
        ks = [k for k in by if k[0] == cond and k[3] == "act" and len(by[k]) == 3]
        vs = sorted({k[1] for k in ks})
        grp = np.array([vs.index(k[1]) for k in ks])
        for a_, b_ in (("K128", "C5F"), ("K64", "C5F"), ("K128", "K64")):
            res: dict = {}
            for cls in ("open", "closed"):
                dv = np.array([db(by[k][a_][f"E_{cls}"]) - db(by[k][b_][f"E_{cls}"]) for k in ks])
                res[f"D_{cls}"] = {"mean": round(float(dv.mean()), 3), "ci95": boot(dv, grp, len(vs), g)}
            lin = np.array([by[k][a_]["E_closed"] - by[k][b_]["E_closed"] for k in ks]).sum() / np.array([(by[k][a_]["E_open"] + by[k][a_]["E_closed"]) - (by[k][b_]["E_open"] + by[k][b_]["E_closed"]) for k in ks]).sum()
            res["closed_share_of_extra_power"] = round(float(lin), 3)
            ko = [(c, v, t, "orc") for c, v, t, _ in ks]
            dv = np.array([by[k][a_]["pad_abs_db"] - by[k][b_]["pad_abs_db"] for k in ko])
            res["orc_pad_abs_diff"] = {"mean": round(float(dv.mean()), 3), "ci95": boot(dv, grp, len(vs), g)}
            out["pairs"][f"{cond}|{a_}-{b_}"] = res
        for s in ("C5F", "K64", "K128"):
            dv = np.array([by[(c, v, t, "orc")][s]["pad_abs_db"] - by[(c, v, t, "act")][s]["pad_abs_db"] for c, v, t, _ in ks])
            out["orc"][f"{cond}|{s}"] = {"orc_minus_act_pad_abs": round(float(dv.mean()), 3), "ci95": boot(dv, grp, len(vs), g), "act_pad_abs_median": round(float(np.median([by[k][s]["pad_abs_db"] for k in ks])), 2)}
        out["frames"][cond] = {"closed_frac_median": round(float(np.median([by[k]["K64"]["closed_frac"] for k in ks])), 3), "closed_frac_mean": round(float(np.mean([by[k]["K64"]["closed_frac"] for k in ks])), 3), "v_in_closed_median": round(float(np.median([by[k]["K64"]["v_in_closed"] for k in ks])), 3)}
    j = out["pairs"]["lead0|K128-C5F"]
    dc, do = j["D_closed"], j["D_open"]
    if dc["ci95"][0] > 0 and do["ci95"][1] < dc["mean"] / 2:
        br = "G_closed"
    elif do["ci95"][0] > 0 and dc["ci95"][1] < do["mean"] / 2:
        br = "G_open"
    elif dc["ci95"][0] > 0 and do["ci95"][0] > 0:
        br = "G_both"
    elif dc["ci95"][0] <= 0 and do["ci95"][0] <= 0:
        br = "G_none"
    else:
        br = "G_part"
    out["branch"] = br
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (O / "a_judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    O.mkdir(parents=True, exist_ok=True)
    {"judge": judge, "run2": run2, "judge2": judge2}.get(opt.get("arm", ""), run)()
