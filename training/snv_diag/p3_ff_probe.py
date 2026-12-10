"""P3 の切り分け(synth_nam_vc §8.4・学習なし): 演奏が性別の中で対応するとき(女声 → 別の女声)、C は目標の声に着地するか。
A0F の声 u の j 3 の演奏 → 別の声 v の参照(j 0〜2)・k = 0・ECAPA + LDA の 24 声中の 1 位(登録 = j 0〜2 の元の音)。
M_FF = 1 位が v の率・src_FF = 1 位が u の率(演奏の残りの声の写し)・他 = それ以外(どちらでもない声に着地)。v ごとに u を 3 声(24 × 3 = 72 本)。
試行ごとに LDA の空間の内積 sv(目標 v の登録)・su(源 u の登録)・so(他の 22 声の平均)も残す(段 P169 の連続の物差し・1 位の判定は替えない)。
環境変数が無いときの既定は製品の描画器 snv_p123_s と前段 v4 の定数(PRODUCT_ENV・段 P169 で旧描画器 rvoc3hi の既定が段 P159〜P169 の ff を外した)。使った値は出力の env に残す。
mode = 演奏の入力(u の源と登録)だけを登録の定数で v の側へずらす: per = 周期性 4 帯の有声の平均・env = 包絡 c1..24 の有声の平均・both = 両方(高さ・有声・C の出力の経路は元のまま)。
warpα = 演奏の入力(源と登録)の包絡を一律の伸縮 α で(乱しの族が性別の中の写しに届くか)。
cp = C の高さの入力だけを目標の声域へ(ln(目標の参照の高さの中央値 / 源の登録の高さの中央値) だけずらす・描画の高さは源のまま・段 P26 補足 2)。
js=3,4,5 = 源の発話を j 3 だけでなく j 3・4・5 に(同じ声の組 72 × 3 = 216 本・段 P24 step d)。出力に試行ごとの値(trials)を残す。
学習なしの系(段 P26 補足 1・物差しの床と天井): ceil = 目標 v の同じ番号の発話の包絡を、高さの中央値だけ源 u の発話に合わせて描く / ceil_tp = 目標 v の発話をそのまま描く / copy = 源 u の発話をそのまま描く。
    cd training && uv run --no-sync python snv_diag/p3_ff_probe.py snv_p1_n snv_p3_x [mode=none,per,env,both] [out=results/...json]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PRODUCT_ENV = {"SNV_RCK": "results/snv_p123_s/snap/ema_20k.pt", "SNV_ESM": "1", "SNV_WIN_CAP_MS": "7.5", "SNV_W_YIN": "600", "SNV_TAU_UV": "500", "SNV_F0V4": "1"}
for _k, _v in PRODUCT_ENV.items():
    os.environ.setdefault(_k, _v)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nvoc as N
import snv_p1_eval as EV
import train_rvoc as TR

ROOT = EV.ROOT
DEV = EV.DEV


def vmean(us: list[dict], lo: int, hi: int) -> np.ndarray:
    return np.concatenate([u["y"][lo:hi, u["v"] > 0] for u in us], 1).mean(1)


def shifted(u: dict, d: dict) -> dict:
    y = u["y"].copy()
    vm = u["v"] > 0
    for (lo, hi), dv in d.items():
        y[lo:hi, vm] += dv[:, None]
    y[25:29] = np.clip(y[25:29], 0.0, 1.5) * vm[None]
    return u | {"y": y}


def main() -> int:
    tags = [x for x in sys.argv[1:] if "=" not in x]
    opt = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    modes = opt.get("mode", "none").split(",")
    from snv_a0_measure import load, to16
    from snv_a0b_measure import proj
    from snv_a4_eval import cluster_ci
    from snv_n0_measure import trim
    from speechbrain.inference.speaker import EncoderClassifier
    gen = EV.load_gen()
    ec = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ROOT / "training/hf_models/spkrec-ecapa"), run_opts={"device": DEV})
    Tz = np.load(ROOT / "data/snv_e1_feat/ecapa_lda_T.npz")
    Tt = (Tz["mu"], Tz["scalings"])

    def emb(w16: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            e = ec.encode_batch(torch.from_numpy(w16).float()[None].to(DEV)).reshape(-1)
        return proj(torch.nn.functional.normalize(e, dim=0).cpu().numpy(), Tt)

    w16 = lambda w: to16(w.astype(np.float64), EV.SR).astype(np.float32)
    lw = lambda p: to16(*load(p)).astype(np.float32)
    tgts = json.loads((EV.A1 / "convert_meta.json").read_text())["targets"]
    Et = {v: emb(np.concatenate([lw(EV.A0 / f"wav/{v}_{j}.wav") for j in (0, 1, 2)])) for v in tgts}
    top = lambda e: max(tgts, key=lambda u: float(e @ Et[u]))

    def score3(e: np.ndarray, u: str, v: str) -> dict:
        sc = {t: float(e @ Et[t]) for t in tgts}
        return {"sv": round(sc[v], 5), "su": round(sc[u], 5), "so": round(float(np.mean([x for t, x in sc.items() if t not in (u, v)])), 5)}
    trefs = {v: [EV.utt(f"a0/{v}_{j}") for j in (0, 1, 2)] for v in tgts}
    js = [int(x) for x in opt.get("js", "3").split(",")]
    play = {(v, j): EV.utt(f"a0/{v}_{j}") for v in tgts for j in js}
    pairs = [(tgts[(i + d) % len(tgts)], v, j) for i, v in enumerate(tgts) for d in (1, 8, 15) for j in js]
    res: dict = {"probe": "P3 の切り分け: 女声 → 別の女声(results/snv_p3/verdict.yaml の次)", "pairs": len(pairs), "js": js, "env": {k: os.environ.get(k) for k in list(PRODUCT_ENV) + ["SNV_FEAT", "SNV_F0V5", "SNV_F0V5_VETO", "SNV_GATE_IF0"]}, "systems": {}, "trials": {}}
    vec = {}
    span = {"per": [(25, 29)], "env": [(1, 25)], "both": [(1, 25), (25, 29)], "none": [], "cp": []}
    rmed = {v: float(np.median(np.concatenate([r["f0"][r["f0"] > 0] for r in trefs[v]]))) for v in tgts}
    @torch.no_grad()
    def render(y: np.ndarray, f0: np.ndarray) -> np.ndarray:
        v = (f0 > 0).astype(np.float32)
        lf = np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32)
        cond = torch.from_numpy(np.concatenate([y[:25], lf[None], v[None], np.clip(y[25:29], 0, 1.5) * v[None]], 0))[None].to(DEV)
        ex = TR.excitation(torch.from_numpy(f0.astype(np.float32))[None].to(DEV), cond.shape[-1] * N.HOP, torch.Generator().manual_seed(0))
        return gen(cond, ex)[0].cpu().numpy()[N.DELAY:].astype(np.float32)

    med = lambda x: float(np.median(x["f0"][x["f0"] > 0]))
    for tag in [t for t in tags if t in ("ceil", "ceil_tp", "copy")]:
        hit, src, scs = [], [], []
        for u, v, j in pairs:
            pu, pv = play[(u, j)], play[(v, j)]
            w = render(pu["y"], pu["f0"]) if tag == "copy" else render(pv["y"], pv["f0"] * (med(pu) / med(pv) if tag == "ceil" else 1.0))
            e = emb(trim(w16(w)))
            t1 = top(e)
            hit.append(t1 == v), src.append(t1 == u), scs.append(score3(e, u, v))
        row = {"M_FF": round(float(np.mean(hit)), 4), "src_FF": round(float(np.mean(src)), 4), "other": round(1 - float(np.mean(hit)) - float(np.mean(src)), 4)}
        res["systems"][tag] = row
        res["trials"][tag] = [{"u": u, "v": v, "j": j, "hit": int(h), "src": int(c)} | q for (u, v, j), h, c, q in zip(pairs, hit, src, scs)]
        print(tag, json.dumps(row), flush=True)
    tags = [t for t in tags if t not in ("ceil", "ceil_tp", "copy")]
    for tag in tags:
        s = EV.System(tag, gen)
        for mode in modes:
            hit, src, grp, scs = [], [], [], []
            for u, v, j in pairs:
                if mode.startswith("warp"):
                    al = float(mode[4:])
                    pu, ru = EV.warp_utt(play[(u, j)], al), [EV.warp_utt(r, al) for r in trefs[u]]
                else:
                    d = {sp: vmean(trefs[v], *sp) - vmean(trefs[u], *sp) for sp in span[mode]}
                    pu, ru = (shifted(play[(u, j)], d), [shifted(r, d) for r in trefs[u]]) if d else (play[(u, j)], trefs[u])
                w = s.convert(pu, ru, s.structure(f"t|{v}", trefs[v]), 0, dlf_c=float(np.log(rmed[v] / rmed[u])) if mode == "cp" else None)
                e = emb(trim(w16(w)))
                t1 = top(e)
                hit.append(t1 == v), src.append(t1 == u), grp.append(v), scs.append(score3(e, u, v))
            key = tag if mode == "none" else f"{tag}|{mode}"
            vec[key] = (np.array(hit, float), np.array(grp))
            row = {"M_FF": round(float(np.mean(hit)), 4), "src_FF": round(float(np.mean(src)), 4), "other": round(1 - float(np.mean(hit)) - float(np.mean(src)), 4)}
            res["systems"][key] = row
            res["trials"][key] = [{"u": u, "v": v, "j": j, "hit": int(h), "src": int(c)} | q for (u, v, j), h, c, q in zip(pairs, hit, src, scs)]
            print(key, json.dumps(row), flush=True)
        del s
        torch.cuda.empty_cache()
    if len(tags) > 1 and modes == ["none"]:
        a_, g_ = vec[tags[1]]
        b_, _ = vec[tags[0]]
        res["diff"] = {"mean": round(float((a_ - b_).mean()), 4), "ci95_target_cluster": cluster_ci(a_ - b_, g_)}
        print("diff", json.dumps(res["diff"]), flush=True)
    out = ROOT / opt.get("out", "results/snv_p3/ff_probe.json" if modes == ["none"] else f"results/snv_p3/ff_probe_{'_'.join(tags)}_{'_'.join(modes)}.json")
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
