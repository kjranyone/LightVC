"""段 P133 step b の関門(new): 製品(前段 v4 + snv_p125{a,b,e}_c)と候補(前段 v5 + snv_p133{a,b,e}_c)で、(1) 変換の出力で源の音量の在る有声が無声として描かれる率、(2) 合成の正解つきの対での出力の包絡の誤差(段 P130 step g の道具)を測る。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p133_new.py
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

EV, P, PE, ROOT = W.EV, W.P, W.PE, W.ROOT
CK = "results/snv_p132_t3/last.pt"
KEYS = ("SNV_F0V5", "SNV_GATE_IF0", "SNV_F0V5_VETO")
ODIR = os.environ.get("P133_ODIR", "results/snv_p133")
ARMS = {
    "product": ({}, W.SYS),
    "cand": ({"SNV_F0V5": CK, "SNV_GATE_IF0": "none"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p133a_c", "snv_p133b_c", "snv_p133e_c"))),
    "xfront": ({"SNV_F0V5": CK, "SNV_GATE_IF0": "none"}, W.SYS),
    "cand5": ({"SNV_F0V5": os.environ.get("P133_CK5", "results/snv_p133_t5/last.pt"), "SNV_GATE_IF0": "none"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p133a_c", "snv_p133b_c", "snv_p133e_c"))),
    "cand5f": ({"SNV_F0V5": os.environ.get("P133_CK5", "results/snv_p133_t5/last.pt"), "SNV_GATE_IF0": "none", "SNV_F0V5_VETO": "1"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p133a_c", "snv_p133b_c", "snv_p133e_c"))),
    "r5f": ({"SNV_F0V5": os.environ.get("P133_CK5", "results/snv_p133_t5/last.pt"), "SNV_GATE_IF0": "none", "SNV_F0V5_VETO": "1"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p138a_c", "snv_p138b_c", "snv_p138e_c"))),
    "c5fab": ({"SNV_F0V5": os.environ.get("P133_CK5", "results/snv_p133_t5/last.pt"), "SNV_GATE_IF0": "none", "SNV_F0V5_VETO": "1"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p133a_c", "snv_p133b_c"))),
    "c5fk64": ({"SNV_F0V5": os.environ.get("P133_CK5", "results/snv_p133_t5/last.pt"), "SNV_GATE_IF0": "none", "SNV_F0V5_VETO": "1"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p144a_c", "snv_p144b_c", "snv_p144e_c"))),
    "c5fk128": ({"SNV_F0V5": os.environ.get("P133_CK5", "results/snv_p133_t5/last.pt"), "SNV_GATE_IF0": "none", "SNV_F0V5_VETO": "1"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p145a_c", "snv_p145b_c", "snv_p145e_c"))),
    "c5fk64b2": ({"SNV_F0V5": os.environ.get("P133_CK5", "results/snv_p133_t5/last.pt"), "SNV_GATE_IF0": "none", "SNV_F0V5_VETO": "1"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ('snv_p144a_c', 'snv_p150b_c', 'snv_p144e_c'))),
    "c5fk128b2": ({"SNV_F0V5": os.environ.get("P133_CK5", "results/snv_p133_t5/last.pt"), "SNV_GATE_IF0": "none", "SNV_F0V5_VETO": "1"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ('snv_p145a_c', 'snv_p150b128_c', 'snv_p145e_c'))),
    "candf": ({"SNV_F0V5": CK, "SNV_GATE_IF0": "none", "SNV_F0V5_VETO": "1"}, "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p133a_c", "snv_p133b_c", "snv_p133e_c"))),
}
KD = ("ef032", "ef100", "ef096", "em594", "ef048", "em596")
TG = "ef032"


def set_env(env: dict) -> None:
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)


def lw(p: object) -> np.ndarray:
    return librosa.load(str(p), sr=EV.SR, mono=True)[0].astype(np.float32)


def out_unvoiced(w: np.ndarray, loud: np.ndarray, k: float) -> tuple[int, int]:
    n = len(loud)
    r = 2.0 ** (k / 12)
    o = W.harvest(np.asarray(w, np.float32), 55.0 * r, min(1000.0, 500.0 * r), n)
    return min(int((loud & (W.shift(o, -d) <= 0)).sum()) for d in range(-4, 9)), int(loud.sum())


@torch.no_grad()
def main() -> None:
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    males = [v for v in val if v.startswith("em")]
    fems = [v for v in val if v.startswith("ef") and v != TG][::5][:6]
    real = [(n, u["wav"], [e["wav"] for e in enr]) for n, u, enr in W.sources()]
    out: dict = {}
    for arm, (env, sys_tag) in ARMS.items():
        if arm not in os.environ.get("P133_ARMS", "product,cand").split(","):
            continue
        set_env(env)
        S = EV.Ens(sys_tag, EV.load_gen())
        res: dict = {"kdom": {}, "conv": {}}
        for v in KD:
            refs = [PE.raw_utt(lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
            st = S.structure(arm + "t" + v, refs)
            dh = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
            yt = T.to_y(dh["env"], dh["per"], dh["f0"])
            u = PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav"))
            enr = [PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
            med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
            k_st = float(12.0 * np.log2(med(refs) / med([S.parts[0].prep(q) for q in enr])))
            _, yo = S.convert(u, enr, st, k_st, with_y=True)
            fs = S.parts[0].prep(u)["f0"]
            n = min(yo.shape[-1], yt.shape[1], len(fs))
            K, Tm = yo[0, :29, :n].float().cpu().numpy() * 10.0, yt[:29, :n] * 10.0
            vt, vs = dh["f0"][:n] > 0, fs[:n] > 0
            act = Tm[0] > Tm[0].max() - 40.0
            res["kdom"][v] = {"env_K_T": float(np.abs(K[1:25] - Tm[1:25])[:, act & vt].mean()), "c0_K_T": float(np.abs(K[0] - Tm[0])[act].mean()), "c0_events_per_s": float((act & (np.abs(K[0] - Tm[0]) >= 3.0)).sum() / (n / 200.0)), "teacher_voiced_drawn_unvoiced": float((vt & ~vs).sum() / max(1, vt.sum()))}
            print(arm, "kdom", v, json.dumps(res["kdom"][v]), flush=True)
            for p in S.parts:
                p.pcache.clear()
        tg = [PE.raw_utt(lw(ROOT / f"data/snv_e1/{TG}/t0{j}.wav")) for j in range(5)]
        st = S.structure(arm + "tg", tg)
        jobs = [("syn_m_" + v, lw(ROOT / f"data/snv_e1/{v}/t05.wav"), [lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav") for j in range(3)], 12, np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")["f0"]) for v in males]
        jobs += [("syn_f_" + v, lw(ROOT / f"data/snv_e1/{v}/t05.wav"), [lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav") for j in range(3)], 0, np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")["f0"]) for v in fems]
        jobs += [("real_" + n, x, enr, 12, None) for n, x, enr in real]
        for name, x, enr, k, ft in jobs:
            u = PE.raw_utt(x)
            n = len(u["wav"]) // P.H
            ft = W.harvest(u["wav"], 55.0, 500.0, n) if ft is None else np.pad(ft, (0, max(0, n - len(ft))))[:n]
            c = V4.short_c0(u["wav"], n, 20.0)[:n] * 10.0
            loud = (ft > 0) & (c >= c.max() - 25.0)
            w = S.convert(u, [PE.raw_utt(e) for e in enr], st, k)
            a, b = out_unvoiced(w, loud, k)
            res["conv"][name] = {"unvoiced": a, "loud": b, "sec": n / 200.0}
            print(arm, "conv", name, a, b, flush=True)
            for p in S.parts:
                p.pcache.clear()
        g = lambda pre: {"rate": sum(r["unvoiced"] for q, r in res["conv"].items() if q.startswith(pre)) / max(1, sum(r["loud"] for q, r in res["conv"].items() if q.startswith(pre))), "per_s": sum(r["unvoiced"] for q, r in res["conv"].items() if q.startswith(pre)) / sum(r["sec"] for q, r in res["conv"].items() if q.startswith(pre))}
        res["summary"] = {"kdom": {q: float(np.mean([r[q] for r in res["kdom"].values()])) for q in ("env_K_T", "c0_K_T", "c0_events_per_s", "teacher_voiced_drawn_unvoiced")}, "conv_unvoiced": {"syn_m": g("syn_m_"), "syn_f": g("syn_f_"), "real": g("real_")}}
        print(arm, "SUMMARY", json.dumps(res["summary"], ensure_ascii=False), flush=True)
        out[arm] = res
        (ROOT / ODIR / f"new_{arm}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        del S
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
