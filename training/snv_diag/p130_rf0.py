"""段 P130 step e(diag): 描画器にだけ寛容な側の高さを渡した写しと変換(変換網の入力は製品のまま)。聴き比べのページ(step d の差し替えと合わせる)も作る。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p130_rf0.py
"""
from __future__ import annotations

import json
import shutil

import librosa
import numpy as np
import soundfile as sf
import torch

import p130_where as W
import train_snv_p1 as T

EV, P, PE, OG, DEV, ROOT = W.EV, W.P, W.PE, W.OG, W.DEV, W.ROOT
OUT = ROOT / "results/snv_p130/ear_d"
VOICES = ("ef032", "ef100", "ef096", "em594")
TG = "ef032"
K = 12


def with_f0(f: dict, f0: np.ndarray) -> dict:
    f0 = np.asarray(f0[: len(f["f0"])], np.float32)
    return dict(f) | {"f0": f0, "v": (f0 > 0).astype(np.float32), "lf": np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32)}


def syn(v: str, t: int) -> dict:
    return PE.raw_utt(librosa.load(str(ROOT / f"data/snv_e1/{v}/t{t:02d}.wav"), sr=EV.SR, mono=True)[0].astype(np.float32))


@torch.no_grad()
def main() -> None:
    E = EV.Ens(W.SYS, EV.load_gen())
    part = E.parts[0]
    res: dict = {"copy": {}, "conv": {}}
    for v in VOICES:
        u = syn(v, 5)
        f = part.prep(u)
        y = torch.from_numpy(f["y"])[None].to(DEV)
        ws = {a: np.asarray(part.render(g, y, 0, u["wav"]), np.float32) for a, g in (("C", f), ("C_f0voc", with_f0(f, f["f0_voc"])))}
        res["copy"][v] = {a: float(PE.wb_pesq_opt(u["wav"], w)) for a, w in ws.items()}
        if v in ("ef032", "em594"):
            g = float(np.sqrt((u["wav"].astype(np.float64) ** 2).mean()) / (np.sqrt((ws["C_f0voc"].astype(np.float64) ** 2).mean()) + 1e-9))
            sf.write(OUT / f"{v}_C_f0voc.wav", np.clip(ws["C_f0voc"] * g, -0.99, 0.99), EV.SR, subtype="PCM_16")
        print(v, res["copy"][v], flush=True)
    res["copy_mean"] = {a: float(np.mean([res["copy"][v][a] for v in VOICES])) for a in ("C", "C_f0voc")}
    print("copy_mean", res["copy_mean"], flush=True)
    tg = [syn(TG, t) for t in range(5)]
    S = E.structure("tg", tg)
    p_out = OG.speech_level([q["wav"] for q in tg])
    nat = syn(TG, 5)["wav"]
    real = {n: (u, enr) for n, u, enr in W.sources() if n in ("ear1", "ear4")}
    jobs = [("syn_male", syn("em594", 5), [syn("em594", t) for t in range(5)]), ("real1", *real["ear1"]), ("real4", *real["ear4"])]
    for name, u, enr in jobs:
        w0, yo = E.convert(u, enr, S, K, with_y=True)
        f = part.prep(u)
        n = len(f["f0"])
        arms = {"strict": f, "voc": with_f0(f, f["f0_voc"]), "harvest": with_f0(f, W.harvest(u["wav"], 55.0, 500.0, n))}
        p_in = OG.speech_level([e["wav"] for e in enr])
        r = {}
        for a, g in arms.items():
            w = np.asarray(part.render(g, yo, K, u["wav"]), np.float32)
            if a == "strict":
                r["rerender_err_db"] = float(10 * np.log10(((w - np.asarray(w0, np.float32)[: len(w)]) ** 2).mean() / ((w ** 2).mean() + 1e-12) + 1e-12))
            w = OG.apply(u["wav"], w, p_in, p_out)
            r[a] = {"voiced_cmd": float((g["f0"] > 0).mean())}
            sf.write(OUT / f"conv_{name}_{a}.wav", np.clip(w * float(np.sqrt((nat.astype(np.float64) ** 2).mean()) / (np.sqrt((w.astype(np.float64) ** 2).mean()) + 1e-9)), -0.99, 0.99), EV.SR, subtype="PCM_16")
        sf.write(OUT / f"conv_{name}_src.wav", np.clip(u["wav"] * float(np.sqrt((nat.astype(np.float64) ** 2).mean()) / (np.sqrt((u["wav"].astype(np.float64) ** 2).mean()) + 1e-9)), -0.99, 0.99), EV.SR, subtype="PCM_16")
        res["conv"][name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
        for p in E.parts:
            p.pcache.clear()
    (ROOT / "results/snv_p130/rf0.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    cs = json.loads((ROOT / "results/snv_p130/copyswap.json").read_text())["rows"]
    row = lambda fn, label, note: f'<div class=r><span>{label}</span><audio controls preload=none src="{fn}"></audio><i>{note}</i></div>'
    lab = (("T", "A 教師の読みの写し", "描画器が学んだ条件そのまま"), ("C", "B 製品の写し", "前の梯子の 1 番と同じ作り"), ("C_f0voc", "C B の高さだけ寛容な側", "学習なしで今すぐ替えられる形"), ("C_f0T", "D B の高さだけ教師", "高さが正しければの上限"), ("T_envC", "E A の包絡だけ製品の前段", ""))
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 P130 高さの差し替え</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}h2{font-size:1.05rem;margin:0 0 6px}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:14px 0}.r{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:6px 0}.r span{min-width:14em;font-weight:600}.r i{color:#666;font-size:.85rem}audio{height:34px}</style>",
        "<h1>段 P130 — 描画器に渡す高さを替えると乱れは減るか</h1>",
        "<p>問い 1(写し): A は澄んでいるか。B の乱れは C・D で減るか。<br>問い 2(変換): 「製品の高さ」の乱れは「寛容な側」「正しい高さ」で減るか。新しく出る害(無声の所がブザーのように鳴る等)は無いか。</p>",
    ]
    for v, title in (("ef032", "写し: 合成の女声"), ("em594", "写し: 合成の男声")):
        ps = {a: (res["copy"][v][a] if a == "C_f0voc" else cs[v][a]["pesq"]) for a, _l, _n in lab}
        parts.append(f"<section><h2>{title}</h2>" + row(f"{v}_natural.wav", "基準: 元の音", "") + "".join(row(f"{v}_{a}.wav", l, (nt + "・" if nt else "") + f"PESQ {ps[a]:.2f}") for a, l, nt in lab) + "</section>")
    parts.append("<section>" + row("../p130c/r0_natural.wav", "基準: 目標の声", "以下の変換の目標(内容は別)") + "</section>")
    for name, title in (("syn_male", "変換: 合成の男声 → 目標(+12)"), ("real1", "変換: 本物の男声 1 → 目標(+12)"), ("real4", "変換: 本物の男声 4 → 目標(+12)")):
        r = res["conv"][name]
        parts.append(f"<section><h2>{title}</h2>" + row(f"conv_{name}_src.wav", "(入力)", "") + row(f"conv_{name}_strict.wav", "製品の高さ", f"有声と読むフレーム {100 * r['strict']['voiced_cmd']:.0f} %") + row(f"conv_{name}_voc.wav", "寛容な側", f"{100 * r['voc']['voiced_cmd']:.0f} %・描画器だけ替えた") + row(f"conv_{name}_harvest.wav", "正しい高さ", f"{100 * r['harvest']['voiced_cmd']:.0f} %・後から読んだ高さ(上限の対照)") + "</section>")
    parts.append("</html>")
    html = "\n".join(parts)
    (OUT / "index.html").write_text(html)
    site = ROOT / "results/snv_p104/ear_site" / (ROOT / "results/snv_p104/ear_site.token").read_text().strip() / "p130d"
    site.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob("*.wav"):
        shutil.copy2(p, site / p.name)
    (site / "index.html").write_text(html)
    print("ok", len(list(site.glob("*.wav"))))


if __name__ == "__main__":
    main()
