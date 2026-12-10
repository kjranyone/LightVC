"""段 P176 の耳(オーナー 2026-12-10「10 ms 版を耳で聴き比べる」): 製品(描画器 snv_p123_s + 包絡の平滑・アルゴリズム遅延 15.0 ms)対 10 ms 版(描画器 snv_p176_r240y・平滑なし・10.0 ms)の答えつきの聴き比べ。
変換網・前段・門は製品のまま(C5F-K64)。第 1 部 = devB の本物の男声 6 人の普通の発話・第 2 部 = JNV の男声 2 人の音素の無い発声 4 本(登録 = 同じ人の別の感情の 3 本)。全て +12 半音・出力の番を通し、A と B の音量を揃える。
    cd training && [製品の環境変数] uv run --no-sync python snv_diag/p176_ear.py            (make)
    cd training && uv run --no-sync python snv_diag/p176_ear.py arm=page
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p176"
EAR = O / "ear"
RAW = EAR / "raw"
PROD = "ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80+fb:anch" for q in "abe")
RCK = {"prod": "results/snv_p123_s/snap/ema_20k.pt", "cand": "results/snv_p176_r240y/snap/ema_20k.pt"}
K_REAL = 12
JNV = ROOT / "data/jnv/JNV"
NV_ITEMS = (("M1", "fear_00_F"), ("M1", "happy_00_F"), ("M2", "sad_00_F"), ("M2", "surprise_00_F"))
NV_REG = ("angry_01_R", "disgust_01_R", "sad_01_R")


def make() -> None:
    import librosa
    import soundfile as sf
    import torch
    import p125_eval as PE
    import snv_dev_eval as DE
    import snv_out_guard as OG
    import snv_p1_eval as EV

    RAW.mkdir(parents=True, exist_ok=True)
    sy = {}
    for nm, ck in RCK.items():
        os.environ["SNV_RCK"] = ck
        g = EV.load_gen()
        sy[nm] = EV.System(PROD, g)
        print(nm, ck, "delay", g.delay, "env_smooth", g.env_smooth, flush=True)
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    tgts = meta["targets"][:4]
    trefs = {t: [EV.utt(f"a0/{t}_{j}") for j in (0, 1, 2)] for t in tgts}
    wav48 = lambda p: librosa.load(str(p), sr=EV.SR, mono=True)[0].astype(np.float32)
    out: dict = {"real": [], "nv": []}

    def render(tag: str, n: int, u: dict, enr: list, v: str, xin: np.ndarray, enr_w: list) -> dict:
        lo, lt = OG.speech_level(enr_w), OG.speech_level([wav48(EV.A0 / f"wav/{v}_{j}.wav") for j in (0, 1, 2)])
        ws = {}
        for nm, s in sy.items():
            S = s.structure(f"t|{v}", trefs[v])
            with torch.no_grad():
                w = np.asarray(s.convert(u, enr, S, K_REAL), np.float32)
            ws[nm] = OG.apply(xin, w, lo, lt)
        g = min(float(np.sqrt((w.astype(np.float64) ** 2).mean())) for w in ws.values())
        for nm, w in ws.items():
            sf.write(RAW / f"{tag}{n:02d}_{nm}.wav", np.clip(w * g / float(np.sqrt((w.astype(np.float64) ** 2).mean())), -0.99, 0.99), EV.SR, subtype="PCM_16")
        sf.write(RAW / f"{tag}{n:02d}_in.wav", np.clip(xin, -0.99, 0.99), EV.SR, subtype="PCM_16")
        return {"tgt": v, "k": K_REAL, "max_abs_diff": float(np.abs(ws["prod"][: len(ws["cand"])] - ws["cand"][: len(ws["prod"])]).max())}

    items = {}
    for it in DE.cv_items("devB", 81, 0):
        items.setdefault(it["spk"], it)
    spk = sorted(items)
    chosen = [spk[i] for i in (0, 13, 26, 39, 52, 65) if i < len(spk)]
    for n, s in enumerate(chosen, 1):
        it = items[s]
        v = tgts[it["idx"] % 4]
        rec = {"n": n, "spk": s, "src": it["src"]} | render("r", n, it["u"], it["enr"], v, wav48(it["u"]["wav_path"]), [wav48(q["wav_path"]) for q in it["enr"]])
        out["real"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    for n, (who, clip) in enumerate(NV_ITEMS, 1):
        x = wav48(JNV / who / f"{who}_{clip}.wav")
        u = PE.raw_utt(x) | {"wav_path": str(JNV / who / f"{who}_{clip}.wav")}
        regw = [wav48(JNV / who / f"{who}_{r}.wav") for r in NV_REG]
        enr = [PE.raw_utt(w) | {"wav_path": str(JNV / who / f"{who}_{r}.wav")} for w, r in zip(regw, NV_REG)]
        v = tgts[n % 4]
        rec = {"n": n, "who": who, "clip": clip} | render("v", n, u, enr, v, u["wav"], regw)
        out["nv"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    for t in tgts:
        sf.write(RAW / f"ref_{t}.wav", wav48(EV.A0 / f"wav/{t}_0.wav"), EV.SR, subtype="PCM_16")
    (RAW / "items.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def row(fn: str, label: str, note: str = "") -> str:
    return f'<div class=r><span>{label}</span><audio controls preload=none src="{fn}"></audio><i>{note}</i></div>'


def page() -> None:
    rng = np.random.default_rng(176)
    it = json.loads((RAW / "items.json").read_text())
    label = {"prod": "今の製品(15 ms・平滑あり)", "cand": "10 ms 版(平滑なし・描画器を学び直し)"}
    key: dict = {"items": {}}
    copies: list[Path] = []
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 P176 聴き比べ</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}h2{font-size:1.05rem;margin:0 0 6px}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:12px 0}.r{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:4px 0}.r span{min-width:9em}audio{max-width:100%}i{color:#555;font-style:normal}</style>",
        "<h1>段 P176 聴き比べ{ANS} — 今の製品(15 ms)対 10 ms 版</h1>",
        "<p>10 ms 版は、描画器に渡す包絡の平滑(5 ms 遅れる)を外し、描画器を学び直した形です。変換網・前段・門は同じです。各番号に A と B が在り、片方が製品、片方が 10 ms 版です(並びは番号ごとに入れ替え)。全て +12 半音です。数値の測りでは、10 ms 版は自然さ(UTMOS)が少し下がり、目標の声への近さは少し上がりました。問い: <b>どちらの方が良いか</b>(コポコポ・ザラつき・声の近さなど、気づいた事を一言)。</p>",
        "<h2>第 1 部(1〜6): 本物の男声の普通の発話</h2>",
    ]
    n = 0
    for part, tag, recs in (("real", "r", it["real"]), ("nv", "v", it["nv"])):
        if part == "nv":
            parts.append("<h2>第 2 部(7〜10): 本物の男声の音素の無い発声(驚き・恐れ・喜び・悲しみ)</h2>")
        for r in recs:
            n += 1
            order = ["prod", "cand"] if rng.random() < 0.5 else ["cand", "prod"]
            key["items"][str(n)] = {"part": part, "tgt": r["tgt"], "A": order[0], "B": order[1]} | {k: r[k] for k in ("spk", "src", "who", "clip") if k in r}
            parts.append(f"<section><h2>{n}. {'本物の男声' if part == 'real' else '音素の無い発声'} → 目標の声 {r['tgt']}</h2>" + row(f"{tag}{r['n']:02d}_in.wav", "入力") + row(f"ref_{r['tgt']}.wav", "基準: 目標の声(内容は別)"))
            copies += [RAW / f"{tag}{r['n']:02d}_in.wav", RAW / f"ref_{r['tgt']}.wav"]
            for lab, a in zip("AB", order):
                fn = f"i{n:02d}_{lab}.wav"
                shutil.copy2(RAW / f"{tag}{r['n']:02d}_{a}.wav", EAR / fn)
                parts.append(row(fn, lab, f"<!--{a}-->"))
            parts.append("</section>")
    parts.append("</html>")
    html = "\n".join(parts)
    lab = html.replace("{ANS}", "(答えつき)")
    blind = html.replace("{ANS}", "")
    for k, v in label.items():
        lab = lab.replace(f"<!--{k}-->", "= " + v)
        blind = blind.replace(f"<!--{k}-->", "")
    (EAR / "index.html").write_text(blind)
    (EAR / "answers.html").write_text(lab)
    (EAR / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    tok = (ROOT / "results/snv_p104/ear_site.token").read_text().strip()
    site = ROOT / "results/snv_p104/ear_site" / tok / "p176"
    site.mkdir(parents=True, exist_ok=True)
    for q in set(copies) | set(EAR.glob("i*.wav")):
        shutil.copy2(q, site / q.name)
    (site / "index.html").write_text(blind)
    (site / "answers.html").write_text(lab)
    print("wrote page ->", EAR, site, flush=True)


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    EAR.mkdir(parents=True, exist_ok=True)
    page() if opt.get("arm") == "page" else make()
