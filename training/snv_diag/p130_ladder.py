"""段 P130 step c(diag): 乱れが最初に聞こえる段を耳に訊く梯子(目標の声の元の音 → 写し → 同じ声の変換 → 別の合成の女声 → 合成の男声 → 本物の男声・全て門なし)。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p130_ladder.py
"""
from __future__ import annotations

import json
import shutil

import librosa
import numpy as np
import soundfile as sf
import torch

import p130_where as W

EV, P, PE, OG, DEV, ROOT = W.EV, W.P, W.PE, W.OG, W.DEV, W.ROOT
OUT = ROOT / "results/snv_p130/ear_c"
FR = EV.SR / P.H
TG = "ef032"


def syn(v: str, t: int) -> dict:
    return PE.raw_utt(librosa.load(str(ROOT / f"data/snv_e1/{v}/t{t:02d}.wav"), sr=EV.SR, mono=True)[0].astype(np.float32))


def rough(w: np.ndarray, lo: float, hi: float) -> dict:
    n = len(w) // P.H
    f = W.harvest(np.asarray(w, np.float32), lo, hi, n)
    v = f > 0
    pair = v[1:] & v[:-1]
    db = 10 * np.log10((np.asarray(w[: n * P.H], np.float64).reshape(n, P.H) ** 2).mean(1) + 1e-10)
    d2 = db[2:] - 2 * db[1:-1] + db[:-2]
    vv = v[2:] & v[1:-1] & v[:-2]
    return {"edges_per_s": float((np.diff(v.astype(int)) != 0).sum() / (n / FR)), "jump50": float((np.abs(W.cents(f[1:][pair], f[:-1][pair])) > 50.0).mean()) if pair.any() else 0.0,
            "d2_db": float(np.sqrt((d2[vv] ** 2).mean())) if vv.any() else 0.0, "voiced": float(v.mean())}


@torch.no_grad()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    E = EV.Ens(W.SYS0, EV.load_gen())
    tg = [syn(TG, t) for t in range(5)]
    S = E.structure("tg", tg)
    p_out = OG.speech_level([q["wav"] for q in tg])
    real = {n: (u, enr) for n, u, enr in W.sources() if n in ("ear1", "ear4")}
    wr = lambda fn, w: sf.write(OUT / fn, np.clip(w, -0.99, 0.99), EV.SR, subtype="PCM_16")
    lvl = lambda w, ref: w * float(np.sqrt((ref.astype(np.float64) ** 2).mean()) / (np.sqrt((np.asarray(w, np.float64) ** 2).mean()) + 1e-9))
    res: dict = {}
    u5 = syn(TG, 5)
    nat = u5["wav"]
    wr("r0_natural.wav", nat)
    res["r0"] = rough(nat, 80.0, 800.0)
    f = E.parts[0].prep(u5)
    cp = np.asarray(E.parts[0].render(f, torch.from_numpy(f["y"])[None].to(DEV), 0, nat), np.float32)
    wr("r1_copy.wav", lvl(cp, nat))
    res["r1"] = rough(cp, 80.0, 800.0) | {"pesq": float(PE.wb_pesq_opt(nat, cp))}
    jobs = [("r2_self", u5, tg, 0), ("r3_female", syn("ef096", 5), [syn("ef096", t) for t in range(5)], 0), ("r4_male", syn("em594", 5), [syn("em594", t) for t in range(5)], 12),
            ("r5_real1", real["ear1"][0], real["ear1"][1], 12), ("r5_real4", real["ear4"][0], real["ear4"][1], 12)]
    for name, u, enr, k in jobs:
        w = OG.apply(u["wav"], np.asarray(E.convert(u, enr, S, k), np.float32), OG.speech_level([e["wav"] for e in enr]), p_out)
        wr(f"{name}.wav", lvl(w, nat))
        wr(f"{name}_src.wav", lvl(u["wav"], nat))
        res[name] = rough(w, 80.0, 800.0) | ({"pesq": float(PE.wb_pesq_opt(nat, w))} if name == "r2_self" else {}) | {"src": rough(u["wav"], 55.0, 500.0 if k else 800.0)}
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    print(json.dumps({k: res[k] for k in ("r0", "r1")}, ensure_ascii=False), flush=True)
    (OUT / "ladder.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    row = lambda fn, label, note: f'<div class=r><span>{label}</span><audio controls preload=none src="{fn}"></audio><i>{note}</i></div>'
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 P130 梯子</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:14px 0}.r{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:6px 0}.r span{min-width:11em;font-weight:600}.r i{color:#666;font-size:.85rem}audio{height:34px}</style>",
        "<h1>段 P130 梯子 — 乱れが最初に聞こえるのはどの段か</h1>",
        "<p>問い: 上から順に聴いて、乱れが<b>最初に</b>聞こえる番号を教えてください(0 は基準の元の音)。全て同じ目標の声・門なしです。1〜2 は 0 と同じ発話です。</p>",
        "<section>" + row("r0_natural.wav", "0 目標の声の元の音", "基準") + row("r1_copy.wav", "1 写し", "0 を前段で読んで描き直しただけ(変換なし)") + row("r2_self.wav", "2 同じ声の変換", "0 を入力にして同じ声へ変換") + "</section>",
        "<section>" + row("r3_female.wav", "3 別の合成の女声 → 目標", "+0 半音") + row("r3_female_src.wav", "(3 の入力)", "") + "</section>",
        "<section>" + row("r4_male.wav", "4 合成の男声 → 目標", "+12 半音") + row("r4_male_src.wav", "(4 の入力)", "") + "</section>",
        "<section>" + row("r5_real1.wav", "5 本物の男声 → 目標", "+12 半音・話者 1") + row("r5_real1_src.wav", "(入力)", "") + row("r5_real4.wav", "5' 本物の男声 → 目標", "+12 半音・話者 4") + row("r5_real4_src.wav", "(入力)", "") + "</section>",
        "</html>",
    ]
    html = "\n".join(parts)
    (OUT / "index.html").write_text(html)
    site = ROOT / "results/snv_p104/ear_site" / (ROOT / "results/snv_p104/ear_site.token").read_text().strip() / "p130c"
    site.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob("*.wav"):
        shutil.copy2(p, site / p.name)
    (site / "index.html").write_text(html)
    print("ok", len(list(site.glob("*.wav"))))


if __name__ == "__main__":
    main()
